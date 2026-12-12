"""V5 Autonomous Optimization Engine: Data Upgrades, Multi-View Causal Embeddings,
Monotonic GBDT/CatBoost, Embedding kNN Analog Retrieval, Deep Residual MLP,
and Strictly Causal Online Regime-Prior Adaptation.

Strictly Fixed-10 isolated (all scalers, GMMs, Kernel-PCA, Trajectory SVD,
models, online-prior gates, and BIN weights fitted ONLY on TRAINING_TICKERS).
Passes full causal prefix invariance and external-stock perturbation audits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, ndtr, stdtr
from sklearn.decomposition import KernelPCA, TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor

from .features import _timestamps, point_in_time_join
from .horizon_next.validation import SEED, fixed_rows, mature_before, uniqueness
from .horizon_structural import (
    EVENING_MARKET_COLS,
    FIXED_FIN,
    FIXED_TECH,
    MARKET_BASE_COLS,
    STOCK_CROSS_SECTIONAL_COLS,
    StructuralConfig,
    _Scaler,
    _eligible_cols,
    _fixed_ten_groups,
    _sample_weights,
    _student_t_up_prob,
    apply_log_odds_pool,
    bin_log_odds_pool,
    horizon_vol_scale,
)
from .horizon_structural_combo import (
    DOWNSIDE_MARKET_COLS,
    FUTURES_STRUCT_COLS,
    HETERO_SCALE_EXTRA_COLS,
    HETERO_STOCK_COLS,
    MICRO_PLUS_COLS,
    SLOW_MARKET_COLS,
    SLOW_STOCK_COLS,
    _fit_huber_or_ridge,
    _mild_group_dro_fit,
)
from .horizon_v4_lab import (
    GENAI_STOCK_COLS,
    REGIME_EXTRA_MARKET_COLS,
    TF_FUTURES_COLS,
    _SplineGAM,
    add_v4_features,
)
from .horizon_v5_sources import (
    REV_MARKET_COLS,
    REV_STOCK_COLS,
    SBL_MARKET_COLS,
    SBL_STOCK_COLS,
    TXO_MARKET_COLS,
)
from .opening_horizons import DECISION, HORIZONS
from .universe import TRAINING_TICKERS


# ---------------------------------------------------------------------------
# New V5 Feature Groups (All Strictly Causal)
# ---------------------------------------------------------------------------

V5_FUTURES_TERM_COLS = (
    'f_tx_term_spread',
    'f_tx_term_spread_chg5',
    'f_te_term_spread',
    'f_tx_vol_z20',
    'f_tx_oi_chg5',
)

V5_ASIA_NVDA_MACRO_COLS = (
    'f_asia_n225_ret1',
    'f_asia_n225_ret5',
    'f_asia_n225_intraday',
    'f_us_nvda_ret1',
    'f_us_nvda_ret5',
    'f_us_nvda_vs_spy',
    'f_macro_fedfunds_chg60',
    'f_macro_unrate_chg60',
    'f_macro_m2_yoy',
)

V5_FLOW_MICRO_COLS = (
    'f_flow_agree_5d',
    'f_flow_both_sell_5d',
    'f_dealer_hedge_5d',
    'f_margin_knife_5d',
    'f_f10_dealer_hedge_5d',
)

# 8-dim zero-shot continuous stock-to-factor affinity embedding (computed causally per stock)
V5_AFFINITY_EMB_COLS = (
    'f_emb_aff_mkt',
    'f_emb_aff_techfin',
    'f_emb_aff_nvda',
    'f_emb_aff_smh',
    'f_emb_aff_xlf',
    'f_emb_aff_xlp',
    'f_emb_aff_xlb',
    'f_emb_aff_vix',
)

# Monotonicity sign hints for bear-market trend protection on T+5/10/30:
# +1 = higher value should NOT decrease predicted return; -1 = higher value should NOT increase return
MONOTONE_SIGNS_MARKET = {
    'f_mkt_ma20_dist': 1,
    'f_mkt_ma60_dist': 1,
    'f_mkt_breadth_ma5': 1,
    'f_mkt_breadth_ma20': 1,
    'f_f10_foreign_flow_5d': 1,
    'f_mkt_stress_index': -1,
    'f_mkt_down_streak': -1,
    'f_macro_vix_z20': -1,
    'f_mkt_vol_ratio_20_60': -1,
    # X1 TXO Options Skew & IV term structure
    'f_txo_skew_25d': -1,
    'f_txo_skew_10d': -1,
    'f_txo_skew_z20': -1,
    'f_txo_pc_oi_chg5': -1,
    'f_txo_iv_term_slope': 1,
    # X2 SBL Fixed-10 aggregate shorting pressure
    'f_f10_sbl_chg5': -1,
    'f_f10_sbl_chg20': -1,
    'f_f10_sbl_net_flow_5d': -1,
    # X3 Monthly Revenue Fixed-10 cycle
    'f_f10_rev_yoy_mean': 1,
    'f_f10_rev_accel_mean': 1,
}

MONOTONE_SIGNS_STOCK = {
    'f_inst_foreign_5d': 1,
    'f_inst_trust_5d': 1,
    'f_flow_agree_5d': 1,
    'f_flow_both_sell_5d': -1,
    'f_chip_fragility': -1,
    'f_margin_knife_5d': -1,
    # X2 SBL stock-level shorting pressure
    'f_sbl_chg5': -1,
    'f_sbl_chg20': -1,
    'f_sbl_net_flow_5d': -1,
    # X3 Monthly Revenue stock-level fundamentals
    'f_rev_yoy': 1,
    'f_rev_mom_surprise': 1,
    'f_rev_yoy_accel': 1,
    'f_rev_fresh_surprise': 1,
}


# ---------------------------------------------------------------------------
# Strictly Causal Data Upgrade Builders
# ---------------------------------------------------------------------------

def build_v5_futures_term_features(fut_raw_df: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Build strictly causal TAIFEX term structure (far - front calendar spread), volume Z, and OI change."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    out = pd.DataFrame({'date': cal})

    df = fut_raw_df.copy()
    # Normalize raw TAIFEX CSV columns if Chinese headers present
    if '交易日期' in df.columns:
        df = df.rename(columns={
            '交易日期': 'trade_date',
            '契約': 'contract',
            '到期月份(週別)': 'expiry',
            '收盤價': 'close',
            '成交量': 'volume',
            '未沖銷契約數': 'oi',
            '交易時段': 'session_raw',
        })
        df['trade_date'] = pd.to_datetime(df['trade_date'], errors='coerce')
        df['session'] = np.where(df['session_raw'].astype(str).str.strip().eq('一般'), 'regular', 'night')
    else:
        df['trade_date'] = pd.to_datetime(df['trade_date'], errors='coerce')
        if 'oi' not in df.columns:
            df['oi'] = np.nan

    df['contract'] = df['contract'].astype(str).str.strip()
    df['expiry'] = df['expiry'].astype(str).str.strip()
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
    df['oi'] = pd.to_numeric(df['oi'], errors='coerce')

    reg = df.loc[
        df['session'].eq('regular')
        & df['close'].gt(0)
        & df['expiry'].str.fullmatch(r'[0-9]{6}', na=False)
        & df['expiry'].ge(df['trade_date'].dt.strftime('%Y%m'))
    ].drop_duplicates(['trade_date', 'contract', 'expiry'], keep='last')

    for code in ('TX', 'TE'):
        lc = code.lower()
        sub = reg.loc[reg['contract'].eq(code)].sort_values(['trade_date', 'expiry'])
        if sub.empty:
            continue
        # Rank expiries per trade_date: 0 = front month, 1 = next month
        sub = sub.copy()
        sub['rank'] = sub.groupby('trade_date').cumcount()
        front = sub.loc[sub['rank'].eq(0)].set_index('trade_date').reindex(cal)
        nxt = sub.loc[sub['rank'].eq(1)].set_index('trade_date').reindex(cal)
        spread = ((nxt['close'] - front['close']) / front['close']).clip(-0.06, 0.06)
        out[f'f_{lc}_term_spread'] = spread.to_numpy(dtype=float)
        if code == 'TX':
            out['f_tx_term_spread_chg5'] = spread.diff(5).clip(-0.04, 0.04).to_numpy(dtype=float)
            vol_log = np.log1p(front['volume'].clip(lower=0.0))
            v_mu = vol_log.rolling(20, min_periods=10).mean()
            v_sd = vol_log.rolling(20, min_periods=10).std().clip(lower=0.05)
            out['f_tx_vol_z20'] = ((vol_log - v_mu) / v_sd).clip(-4.0, 4.0).to_numpy(dtype=float)
            oi_tot = sub.groupby('trade_date')['oi'].sum(min_count=1).reindex(cal)
            oi_prev5 = oi_tot.shift(5)
            out['f_tx_oi_chg5'] = ((oi_tot - oi_prev5) / (oi_prev5.abs() + 1000.0)).clip(-0.5, 0.5).to_numpy(dtype=float)

    return out.replace([np.inf, -np.inf], np.nan)


def build_v5_asia_nvda_macro_features(
    events_path: Path,
    nikkei_path: Path | None,
    calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build strictly PIT-aligned Nikkei 225 (14:30 TST close), NVDA, and FRED liquidity features."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    decision_ts = cal.tz_localize('Asia/Taipei').tz_convert('UTC') + DECISION
    daily_grid = pd.DataFrame(dict(ticker='*', date=cal, decision_ts=decision_ts))
    out = pd.DataFrame({'date': cal})

    # 1. PIT NVDA + FRED liquidity/cycle from events.csv
    ev = pd.read_csv(events_path, dtype={'ticker': str}, low_memory=False)
    want = ['fmp_nvda_close', 'fmp_nvda_return1', 'fmp_spy_return1', 'fred_FEDFUNDS', 'fred_UNRATE', 'fred_M2SL']
    ev_sub = ev.loc[ev['feature'].isin(want)].copy()
    if not ev_sub.empty:
        ev_sub['ticker'] = '*'
        joined = point_in_time_join(daily_grid, ev_sub).sort_values('date').set_index('date')
        if 'f_ext_fmp_nvda_return1' in joined.columns:
            r1 = joined['f_ext_fmp_nvda_return1'].clip(-0.20, 0.20)
            out['f_us_nvda_ret1'] = r1.to_numpy(dtype=float)
            if 'f_ext_fmp_nvda_close' in joined.columns:
                out['f_us_nvda_ret5'] = joined['f_ext_fmp_nvda_close'].pct_change(5, fill_method=None).clip(-0.40, 0.40).to_numpy(dtype=float)
            if 'f_ext_fmp_spy_return1' in joined.columns:
                out['f_us_nvda_vs_spy'] = (r1 - joined['f_ext_fmp_spy_return1'].clip(-0.10, 0.10)).clip(-0.20, 0.20).to_numpy(dtype=float)
        if 'f_ext_fred_FEDFUNDS' in joined.columns:
            out['f_macro_fedfunds_chg60'] = joined['f_ext_fred_FEDFUNDS'].diff(60).clip(-3.0, 3.0).to_numpy(dtype=float)
        if 'f_ext_fred_UNRATE' in joined.columns:
            out['f_macro_unrate_chg60'] = joined['f_ext_fred_UNRATE'].diff(60).clip(-2.0, 2.0).to_numpy(dtype=float)
        if 'f_ext_fred_M2SL' in joined.columns:
            out['f_macro_m2_yoy'] = joined['f_ext_fred_M2SL'].pct_change(250, fill_method=None).clip(-0.15, 0.30).to_numpy(dtype=float)

    # 2. Nikkei 225 same-day close (closes ~14:30 Taiwan time, strictly < 20:00 Taiwan cutoff!)
    if nikkei_path is not None and nikkei_path.exists():
        nk = pd.read_csv(nikkei_path, encoding='cp932')
        nk['date'] = pd.to_datetime(nk.iloc[:, 0], errors='coerce')
        nk = nk.loc[nk['date'].notna()].copy()
        for col in ('Close', 'Open'):
            nk[col] = pd.to_numeric(nk[col].astype(str).str.replace(',', '', regex=False), errors='coerce')
        nk = nk.loc[nk['Close'].gt(0)].drop_duplicates('date', keep='last').sort_values('date').set_index('date')
        all_idx = nk.index.union(cal).sort_values()
        nk_al = nk[['Close', 'Open']].reindex(all_idx).ffill(limit=5).reindex(cal)
        out['f_asia_n225_ret1'] = nk_al['Close'].pct_change(1, fill_method=None).clip(-0.12, 0.12).to_numpy(dtype=float)
        out['f_asia_n225_ret5'] = nk_al['Close'].pct_change(5, fill_method=None).clip(-0.25, 0.25).to_numpy(dtype=float)
        out['f_asia_n225_intraday'] = (nk_al['Close'] / nk_al['Open'] - 1.0).clip(-0.10, 0.10).to_numpy(dtype=float)

    return out.replace([np.inf, -np.inf], np.nan)


def build_v5_dealer_hedge_features(
    inst_path: Path,
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    extra_t86: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly T-1 lagged Dealer_Hedging (retail warrant/CB proxy) features."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    tickers = sorted(prices['ticker'].unique())
    p_vol = prices[['date', 'ticker', 'volume']].copy()
    p_vol['date'] = pd.to_datetime(p_vol['date']).astype('datetime64[ns]')
    p_vol = p_vol.drop_duplicates(['date', 'ticker'], keep='last')
    vol_m = p_vol.pivot(index='date', columns='ticker', values='volume').reindex(index=cal, columns=tickers)
    denom = vol_m.rolling(20, min_periods=10).mean().shift(1)
    denom = denom.where(denom > 1e3)

    ins = pd.read_csv(inst_path, dtype={'stock_id': str})
    ins = ins.loc[ins['stock_id'].isin(tickers) & ins['name'].eq('Dealer_Hedging')].copy()
    ins['date'] = pd.to_datetime(ins['date'])
    ins['net'] = pd.to_numeric(ins['buy'], errors='coerce').fillna(0.0) - pd.to_numeric(ins['sell'], errors='coerce').fillna(0.0)
    dh = ins.groupby(['date', 'stock_id'])['net'].sum().unstack().reindex(index=cal, columns=tickers)
    if extra_t86 is not None and not extra_t86.empty and 'dealer_net' in extra_t86.columns:
        ex_d = extra_t86.pivot_table(index='date', columns='ticker', values='dealer_net', aggfunc='last').reindex(index=cal, columns=tickers)
        dh = dh.combine_first(ex_d)
    # Strictly shift(1) -> T-1 lagged!
    dh_l1 = dh.shift(1)
    dh_5d = (dh_l1.rolling(5, min_periods=3).sum() / (5.0 * denom)).clip(-2.0, 2.0)

    parts = [pd.DataFrame(dict(date=cal, ticker=tk, f_dealer_hedge_5d=dh_5d[tk].to_numpy(dtype=float))) for tk in tickers]
    return pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan)


def add_v5_features(
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    evening=None,
    futures_struct=None,
    tf_futures=None,
    slow_market=None,
    slow_stock=None,
    us_sectors=None,
    v5_fut_term=None,
    v5_asia_macro=None,
    v5_dealer_hedge=None,
    txo_market=None,
    sbl_market=None,
    sbl_stock=None,
    rev_market=None,
    rev_stock=None,
) -> pd.DataFrame:
    """Build strictly causal V5 feature panel extending V4 with new data, X1-X3 PIT sources & embeddings."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    frame = add_v4_features(
        prices,
        cal,
        evening=evening,
        futures_struct=futures_struct,
        tf_futures=tf_futures,
        slow_market=slow_market,
        slow_stock=slow_stock,
        us_sectors=us_sectors,
    )

    for tbl in (v5_fut_term, v5_asia_macro, txo_market, sbl_market, rev_market):
        if tbl is not None and not tbl.empty:
            t = tbl.copy()
            t['date'] = pd.to_datetime(t['date']).astype('datetime64[ns]')
            cols = [c for c in t.columns if c.startswith('f_') and c not in frame.columns]
            if cols:
                frame = frame.merge(t[['date', *cols]].drop_duplicates('date'), on='date', how='left', validate='many_to_one')

    for stbl in (sbl_stock, rev_stock):
        if stbl is not None and not stbl.empty:
            t = stbl.copy()
            t['date'] = pd.to_datetime(t['date']).astype('datetime64[ns]')
            cols = [c for c in t.columns if c.startswith('f_') and c not in frame.columns]
            if cols:
                frame = frame.merge(t[['date', 'ticker', *cols]].drop_duplicates(['date', 'ticker']), on=['date', 'ticker'], how='left', validate='one_to_one')

    if v5_dealer_hedge is not None and not v5_dealer_hedge.empty:
        dh = v5_dealer_hedge.copy()
        dh['date'] = pd.to_datetime(dh['date']).astype('datetime64[ns]')
        if 'f_dealer_hedge_5d' not in frame.columns:
            frame = frame.merge(dh[['date', 'ticker', 'f_dealer_hedge_5d']].drop_duplicates(['date', 'ticker']), on=['date', 'ticker'], how='left', validate='one_to_one')
        core_dh = frame.loc[frame['ticker'].isin(TRAINING_TICKERS)].groupby('date')['f_dealer_hedge_5d'].mean().reindex(cal)
        frame['f_f10_dealer_hedge_5d'] = frame['date'].map(core_dh)

    # Enhanced T-1 Institutional Flow Microstructure
    if 'f_inst_foreign_5d' in frame.columns and 'f_inst_trust_5d' in frame.columns:
        f_for = frame['f_inst_foreign_5d'].fillna(0.0)
        f_tru = frame['f_inst_trust_5d'].fillna(0.0)
        has_fl = frame['f_inst_foreign_5d'].notna() | frame['f_inst_trust_5d'].notna()
        frame['f_flow_agree_5d'] = (np.sign(f_for) * np.sign(f_tru) * np.sqrt(np.abs(f_for * f_tru))).clip(-2.0, 2.0).where(has_fl)
        frame['f_flow_both_sell_5d'] = (np.maximum(0.0, -f_for) * np.maximum(0.0, -f_tru)).clip(0.0, 3.0).where(has_fl)

    if 'f_margin_chg5' in frame.columns and 'f_return_5' in frame.columns:
        # Retail catching falling knives: margin rising while stock drops
        frame['f_margin_knife_5d'] = (
            frame['f_margin_chg5'].clip(lower=0.0, upper=0.5).fillna(0.0)
            * (-frame['f_return_5']).clip(lower=0.0, upper=0.25).fillna(0.0)
            * 20.0
        ).where(frame['f_margin_chg5'].notna() & frame['f_return_5'].notna())

    # Embedding View 4: 8-dim Continuous Stock-to-Factor Affinity Embedding (strictly per-stock causal!)
    daily_factors = frame.drop_duplicates('date').set_index('date').reindex(cal)
    fac_map = {
        'f_emb_aff_mkt': daily_factors['f_market_return_1'] if 'f_market_return_1' in daily_factors else pd.Series(np.nan, index=cal),
        'f_emb_aff_techfin': daily_factors['f_sector_tf_return_1'] if 'f_sector_tf_return_1' in daily_factors else pd.Series(np.nan, index=cal),
        'f_emb_aff_nvda': daily_factors['f_us_nvda_ret1'] if 'f_us_nvda_ret1' in daily_factors else pd.Series(np.nan, index=cal),
        'f_emb_aff_smh': daily_factors['f_us_smh_ret1'] if 'f_us_smh_ret1' in daily_factors else pd.Series(np.nan, index=cal),
        'f_emb_aff_xlf': daily_factors['f_us_xlf_ret5'] if 'f_us_xlf_ret5' in daily_factors else pd.Series(np.nan, index=cal),
        'f_emb_aff_xlp': daily_factors['f_us_xlp_ret5'] if 'f_us_xlp_ret5' in daily_factors else pd.Series(np.nan, index=cal),
        'f_emb_aff_xlb': daily_factors['f_us_xlb_ret5'] if 'f_us_xlb_ret5' in daily_factors else pd.Series(np.nan, index=cal),
        'f_emb_aff_vix': daily_factors['f_macro_vix_chg5'] if 'f_macro_vix_chg5' in daily_factors else pd.Series(np.nan, index=cal),
    }

    # Build 15-day trajectory summary channels & affinity correlations per stock strictly causally
    aff_parts = []
    for ticker, sub in frame.sort_values('date').groupby('ticker', sort=True):
        s = sub.set_index('date').reindex(cal)
        r1 = s['f_return_1']
        r5 = s['f_return_5']
        d_out = {'date': cal, 'ticker': ticker}
        for cname, f_ser in fac_map.items():
            ref_r = r5 if cname.endswith(('xlf', 'xlp', 'xlb', 'vix')) else r1
            d_out[cname] = ref_r.rolling(60, min_periods=25).corr(f_ser).clip(-0.9, 0.9).to_numpy(dtype=float)

        # Store causal lag-0..14 normalized channels needed for 15-day Trajectory SVD Embedding
        # (5 channels x 6 multi-scale causal lags = 30-dim trajectory representation!)
        vol_s = s['f_volatility_20'].clip(lower=0.005).fillna(0.015)
        ch_ret = (s['f_return_1'] / vol_s).clip(-4.0, 4.0)
        ch_gap = (s['f_gap'] / vol_s).clip(-4.0, 4.0)
        ch_int = (s['f_intraday'] / vol_s).clip(-4.0, 4.0)
        ch_loc = s['f_close_location'].clip(-1.0, 1.0)
        ch_vol = np.log1p(s['f_rvol_20'].clip(lower=0.0, upper=10.0))
        for lag in (0, 1, 2, 4, 7, 12):
            d_out[f'_seq_r_{lag}'] = ch_ret.shift(lag).to_numpy(dtype=float)
            d_out[f'_seq_g_{lag}'] = ch_gap.shift(lag).to_numpy(dtype=float)
            d_out[f'_seq_i_{lag}'] = ch_int.shift(lag).to_numpy(dtype=float)
            d_out[f'_seq_c_{lag}'] = ch_loc.shift(lag).to_numpy(dtype=float)
            d_out[f'_seq_v_{lag}'] = ch_vol.shift(lag).to_numpy(dtype=float)
        aff_parts.append(pd.DataFrame(d_out))

    aff_df = pd.concat(aff_parts, ignore_index=True)
    frame = frame.merge(aff_df, on=['date', 'ticker'], how='left', validate='one_to_one')
    return frame.replace([np.inf, -np.inf], np.nan)


def prefix_audit_v5(
    prices,
    calendar,
    *,
    evening=None,
    futures_struct=None,
    tf_futures=None,
    slow_market=None,
    slow_stock=None,
    us_sectors=None,
    v5_fut_term=None,
    v5_asia_macro=None,
    v5_dealer_hedge=None,
    txo_market=None,
    sbl_market=None,
    sbl_stock=None,
    rev_market=None,
    rev_stock=None,
    cutoffs=(),
) -> dict:
    """Verify strict causal prefix invariance across ALL V5 features & sequence channels."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    full = add_v5_features(
        prices, cal, evening=evening, futures_struct=futures_struct, tf_futures=tf_futures,
        slow_market=slow_market, slow_stock=slow_stock, us_sectors=us_sectors,
        v5_fut_term=v5_fut_term, v5_asia_macro=v5_asia_macro, v5_dealer_hedge=v5_dealer_hedge,
        txo_market=txo_market, sbl_market=sbl_market, sbl_stock=sbl_stock,
        rev_market=rev_market, rev_stock=rev_stock,
    ).set_index(['date', 'ticker']).sort_index()
    fcols = [c for c in full.columns if c.startswith(('f_', '_seq_'))]
    total_cells = 0

    def _cut(df, stop_ts):
        if df is None:
            return None
        return df.loc[pd.to_datetime(df['date']) <= stop_ts].copy()

    for stop in cutoffs:
        stop_ts = pd.Timestamp(stop)
        pref = add_v5_features(
            _cut(prices, stop_ts), cal[cal <= stop_ts],
            evening=_cut(evening, stop_ts), futures_struct=_cut(futures_struct, stop_ts),
            tf_futures=_cut(tf_futures, stop_ts), slow_market=_cut(slow_market, stop_ts),
            slow_stock=_cut(slow_stock, stop_ts), us_sectors=_cut(us_sectors, stop_ts),
            v5_fut_term=_cut(v5_fut_term, stop_ts), v5_asia_macro=_cut(v5_asia_macro, stop_ts),
            v5_dealer_hedge=_cut(v5_dealer_hedge, stop_ts),
            txo_market=_cut(txo_market, stop_ts), sbl_market=_cut(sbl_market, stop_ts),
            sbl_stock=_cut(sbl_stock, stop_ts), rev_market=_cut(rev_market, stop_ts),
            rev_stock=_cut(rev_stock, stop_ts),
        ).set_index(['date', 'ticker']).sort_index()
        ref = full.loc[full.index.get_level_values('date') <= stop_ts]
        if not ref.index.equals(pref.index):
            return dict(passed=False, reason='index_mismatch', cutoff=str(stop_ts.date()))
        a = ref[fcols].to_numpy(dtype=float)
        b = pref[fcols].to_numpy(dtype=float)
        ok = np.isclose(a, b, atol=1e-12, rtol=1e-10, equal_nan=True)
        total_cells += int(ok.size)
        if not bool(ok.all()):
            bad = [fcols[j] for j in range(len(fcols)) if not bool(ok[:, j].all())]
            return dict(passed=False, reason='value_mismatch', bad_cols=bad[:10], cutoff=str(stop_ts.date()))
    return dict(passed=True, compared_cells=total_cells, feature_count=len(fcols), cutoffs=[str(pd.Timestamp(c).date()) for c in cutoffs])


# ---------------------------------------------------------------------------
# Multi-View Causal Embedding Engine (Strictly Fitted on Fixed-10 Training Data)
# ---------------------------------------------------------------------------

SEQ_CHANNEL_COLS = tuple(
    f'_seq_{ch}_{lag}' for lag in (0, 1, 2, 4, 7, 12) for ch in ('r', 'g', 'i', 'c', 'v')
)

REGIME_STATE_INPUTS = (
    'f_mkt_ma20_dist',
    'f_mkt_ma60_dist',
    'f_mkt_drawdown_60',
    'f_mkt_breadth_ma5',
    'f_mkt_breadth_ma20',
    'f_mkt_vol_ratio_20_60',
    'f_mkt_down_vol_ratio',
    'f_mkt_down_streak',
    'f_mkt_stress_index',
    'f_macro_vix_z20',
    'f_tx_term_spread',
    'f_f10_foreign_flow_5d',
    'f_txo_skew_25d',
    'f_txo_pc_oi_z20',
    'f_txo_iv_term_slope',
    'f_f10_sbl_chg5',
    'f_f10_rev_accel_mean',
)


@dataclass
class V5CausalEmbedder:
    """Strictly Fixed-10-fitted multi-view representation & embedding extractor."""

    reg_scaler: _Scaler | None = None
    gmm: GaussianMixture | None = None
    gmm_order: np.ndarray | None = None  # sorted Bear -> Bull
    kpca: KernelPCA | None = None
    seq_scaler: _Scaler | None = None
    seq_svd: TruncatedSVD | None = None

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        min_feature_days: int = 63,
        *,
        use_txo: bool = True,
        use_sbl: bool = True,
        use_rev: bool = True,
    ) -> V5CausalEmbedder:
        emb = cls()
        day_df = train_df.drop_duplicates('date').sort_values('date').copy()
        allowed_reg = [
            c for c in REGIME_STATE_INPUTS
            if (use_txo or not c.startswith('f_txo_'))
            and (use_sbl or 'sbl' not in c)
            and (use_rev or 'rev_' not in c)
        ]
        reg_cols = _eligible_cols(day_df, tuple(allowed_reg), min_feature_days)
        if len(reg_cols) >= 4 and len(day_df) >= 80:
            r_sc = _Scaler.fit(day_df, reg_cols)
            xr = r_sc.transform(day_df)
            gmm = GaussianMixture(n_components=4, covariance_type='diag', reg_covar=0.05, n_init=3, max_iter=300, random_state=SEED)
            gmm.fit(xr)
            # Order clusters canonically from Bear Stress (lowest ma60_dist / highest stress) to Strong Bull
            probs = gmm.predict_proba(xr)
            ma60 = day_df.get('f_mkt_ma60_dist', pd.Series(0.0, index=day_df.index)).fillna(0.0).to_numpy(dtype=float)
            cluster_trend = np.array([float(np.average(ma60, weights=np.maximum(probs[:, k], 1e-4))) for k in range(4)])
            order = np.argsort(cluster_trend)  # index 0 = most bearish, index 3 = most bullish
            kpca = KernelPCA(n_components=6, kernel='rbf', gamma=0.08, random_state=SEED)
            kpca.fit(xr)
            emb.reg_scaler = r_sc
            emb.gmm = gmm
            emb.gmm_order = order
            emb.kpca = kpca

        seq_cols = [c for c in SEQ_CHANNEL_COLS if c in train_df.columns]
        if len(seq_cols) >= 10:
            s_sc = _Scaler.fit(train_df, tuple(seq_cols))
            xs = s_sc.transform(train_df)
            svd = TruncatedSVD(n_components=6, random_state=SEED)
            svd.fit(xs)
            emb.seq_scaler = s_sc
            emb.seq_svd = svd
        return emb

    def transform_market(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (gmm_posteriors[N, 5], kpca_emb[N, 6]) where col 0 is Bear posterior, col 4 is entropy."""
        n = len(rows)
        if self.reg_scaler is None or self.gmm is None or self.kpca is None or self.gmm_order is None:
            return np.zeros((n, 5), dtype=float), np.zeros((n, 6), dtype=float)
        xr = self.reg_scaler.transform(rows)
        p_raw = self.gmm.predict_proba(xr)[:, self.gmm_order]
        ent = -np.sum(p_raw * np.log(np.clip(p_raw, 1e-6, 1.0)), axis=1, keepdims=True) / math.log(4.0)
        kp = np.clip(self.kpca.transform(xr), -3.0, 3.0)
        return np.hstack([p_raw, ent]), kp

    def transform_sequence(self, rows: pd.DataFrame) -> np.ndarray:
        """Return 6-dim causal 15-day trajectory SVD embedding."""
        n = len(rows)
        if self.seq_scaler is None or self.seq_svd is None:
            return np.zeros((n, 6), dtype=float)
        xs = self.seq_scaler.transform(rows)
        return np.clip(self.seq_svd.transform(xs), -5.0, 5.0)


# ---------------------------------------------------------------------------
# Strictly Causal Online Matured-Label Prior Tracker (Zero Future Leakage!)
# ---------------------------------------------------------------------------

def build_causal_online_prior_series(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    horizon: int,
    halflife_days: float = 20.0,
) -> pd.DataFrame:
    """Compute strictly causal Fixed-10 matured trailing up-rate & mean return for every date T.

    At anchor date T (20:00), ONLY Fixed-10 observations whose target date <= T
    (i.e. already settled by T's 09:00 open, strictly before T 20:00!) are included!
    """
    cal = pd.DatetimeIndex(calendar).sort_values()
    core = frame.loc[frame['ticker'].isin(TRAINING_TICKERS)].copy()
    ret_col = f'return_{horizon}'
    td_col = f'target_date_{horizon}'
    sub = core[['date', td_col, ret_col]].dropna().copy()
    sub['up'] = (sub[ret_col] > 0.0).astype(float)
    # Group by target_date (the exact date the outcome became observable at 09:00!)
    by_mat = sub.groupby(td_col).agg(mat_up=('up', 'mean'), mat_ret=(ret_col, 'mean')).reindex(cal)
    # EWMA over matured dates <= T (strictly causal: target_date <= T opened at 09:00 <= T 20:00!)
    ewm_up = by_mat['mat_up'].ewm(halflife=halflife_days, min_periods=5, ignore_na=True).mean()
    ewm_ret = by_mat['mat_ret'].ewm(halflife=halflife_days, min_periods=5, ignore_na=True).mean()
    return pd.DataFrame(
        dict(
            date=cal,
            f_online_mat_up=ewm_up.to_numpy(dtype=float),
            f_online_mat_ret=ewm_ret.to_numpy(dtype=float),
        )
    )


# ---------------------------------------------------------------------------
# Next-Gen V5 Strategy Architectures (A1 - A5)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class V5StrategyConfig:
    name: str
    family: str  # mono_lgbm | mono_catboost | emb_knn | deep_resnet_mlp | online_regime_cure | spline_gam
    use_embeddings: bool = True
    use_monotone: bool = True
    use_online_prior: bool = False
    lean_t1: bool = False
    use_txo: bool = False
    use_sbl: bool = False
    use_rev: bool = False
    use_group_dro: bool = False
    regime_drift_cure: bool = False
    gamma_floor: float = 0.35
    training_days: int = 1008
    calibration_days: int = 126
    min_feature_days: int = 63


def build_v5_strategy_catalog() -> dict[str, V5StrategyConfig]:
    return {
        'A1_Monotonic_LightGBM_Emb': V5StrategyConfig(
            name='A1_Monotonic_LightGBM_Emb',
            family='mono_lgbm',
            use_embeddings=True,
            use_monotone=True,
            use_online_prior=True,
            training_days=1008,
        ),
        'A2_Monotonic_CatBoost_Emb': V5StrategyConfig(
            name='A2_Monotonic_CatBoost_Emb',
            family='mono_catboost',
            use_embeddings=True,
            use_monotone=True,
            use_online_prior=True,
            training_days=1008,
        ),
        'A3_Embedding_kNN_Analog': V5StrategyConfig(
            name='A3_Embedding_kNN_Analog',
            family='emb_knn',
            use_embeddings=True,
            use_monotone=False,
            use_online_prior=False,
            training_days=1260,
        ),
        'A4_Deep_SkipMLP_Emb': V5StrategyConfig(
            name='A4_Deep_SkipMLP_Emb',
            family='deep_resnet_mlp',
            use_embeddings=True,
            use_monotone=False,
            use_online_prior=True,
            training_days=1008,
        ),
        'A5_Online_Regime_Cure': V5StrategyConfig(
            name='A5_Online_Regime_Cure',
            family='online_regime_cure',
            use_embeddings=True,
            use_monotone=True,
            use_online_prior=True,
            training_days=1260,
        ),
    }


@dataclass
class _V5HorizonFit:
    horizon: int
    config: V5StrategyConfig
    prior: float
    long_clim_mu: float
    embedder: V5CausalEmbedder
    # Layer 1
    mkt_scaler: _Scaler | None = None
    mkt_cols: tuple[str, ...] = ()
    mkt_model: object = None
    sec_model: object = None
    mkt_target_scale: float = 1.0
    sec_target_scale: float = 1.0
    mkt_sigma: float = 0.01
    sec_sigma: float = 0.005
    mkt_vol_med: float = 0.01
    # Layer 2
    stock_scaler: _Scaler | None = None
    stock_cols: tuple[str, ...] = ()
    stock_model: object = None
    scale_scaler: _Scaler | None = None
    stock_scale_model: object = None
    stock_sigma: float = 1.0
    # kNN Analog Memory (strictly Fixed-10 training matrix)
    knn_vectors: np.ndarray | None = None
    knn_returns: np.ndarray | None = None
    knn_sigma0: np.ndarray | None = None
    knn_temp: float = 0.15
    # Hurdle, shape & causal online/regime adaptation
    gamma_up: float = 0.5
    gamma_dn: float = 0.5
    scale_mult: float = 1.0
    nu: float = 8.0
    downside_kappa: float = 0.0
    online_prior_w: float = 0.0
    bear_regime_shift: float = 0.0
    temperature: float = 1.0
    climatology_w: float = 0.0
    threshold: float = 0.5
    cal_brier: float = np.nan


@dataclass
class V5Suite:
    config: V5StrategyConfig
    horizons: dict[int, _V5HorizonFit]
    calendar: pd.DatetimeIndex


def _v5_mkt_cols(cfg: V5StrategyConfig, horizon: int) -> tuple[str, ...]:
    if cfg.lean_t1 and horizon == 1:
        cols = list(MARKET_BASE_COLS) + list(EVENING_MARKET_COLS) + list(FUTURES_STRUCT_COLS) + ['f_tx_term_spread', 'f_us_nvda_ret1', 'f_asia_n225_ret1']
        if cfg.use_txo:
            cols.extend(('f_txo_skew_25d', 'f_txo_skew_z20', 'f_txo_pc_oi_chg5', 'f_txo_vrp'))
        if cfg.use_sbl:
            cols.append('f_f10_sbl_chg5')
        if cfg.use_rev:
            cols.append('f_f10_rev_accel_mean')
    else:
        cols = (
            list(MARKET_BASE_COLS) + list(EVENING_MARKET_COLS) + list(FUTURES_STRUCT_COLS)
            + list(TF_FUTURES_COLS) + list(V5_FUTURES_TERM_COLS) + list(V5_ASIA_NVDA_MACRO_COLS)
            + list(SLOW_MARKET_COLS) + list(DOWNSIDE_MARKET_COLS) + list(REGIME_EXTRA_MARKET_COLS)
            + ['f_f10_dealer_hedge_5d']
        )
        if cfg.use_txo:
            cols.extend(TXO_MARKET_COLS)
        if cfg.use_sbl:
            cols.extend(SBL_MARKET_COLS)
        if cfg.use_rev:
            cols.extend(REV_MARKET_COLS)
    return tuple(dict.fromkeys(cols))


def _v5_stk_cols(cfg: V5StrategyConfig, horizon: int) -> tuple[str, ...]:
    if cfg.lean_t1 and horizon == 1:
        cols = list(STOCK_CROSS_SECTIONAL_COLS) + ['f_us_sector_align_1d', 'f_overhead_supply_20'] + list(V5_AFFINITY_EMB_COLS)
        if cfg.use_sbl:
            cols.extend(('f_sbl_chg5', 'f_sbl_net_flow_5d'))
        if cfg.use_rev:
            cols.extend(('f_rev_fresh_surprise', 'f_rev_yoy_accel'))
    else:
        cols = (
            list(STOCK_CROSS_SECTIONAL_COLS) + list(MICRO_PLUS_COLS) + list(HETERO_STOCK_COLS)
            + list(SLOW_STOCK_COLS) + list(GENAI_STOCK_COLS) + list(V5_FLOW_MICRO_COLS[:4])
            + list(V5_AFFINITY_EMB_COLS)
        )
        if cfg.use_sbl:
            cols.extend(SBL_STOCK_COLS)
        if cfg.use_rev:
            cols.extend(REV_STOCK_COLS)
    return tuple(dict.fromkeys(cols))


def _assemble_market_x(fit: _V5HorizonFit, rows: pd.DataFrame) -> np.ndarray:
    xm_base = fit.mkt_scaler.transform(rows)
    if fit.config.use_embeddings:
        gmm_p, kpca = fit.embedder.transform_market(rows)
        return np.hstack([xm_base, gmm_p, kpca])
    return xm_base


def _assemble_stock_x(fit: _V5HorizonFit, rows: pd.DataFrame) -> np.ndarray:
    xs_base = fit.stock_scaler.transform(rows)
    if fit.config.use_embeddings:
        seq_e = fit.embedder.transform_sequence(rows)
        gmm_p, _ = fit.embedder.transform_market(rows)
        return np.hstack([xs_base, seq_e, gmm_p[:, :2]])  # attach Bear/Stress regime posteriors
    return xs_base


def _assemble_knn_vec(embedder: V5CausalEmbedder, rows: pd.DataFrame) -> np.ndarray:
    gmm_p, kpca = embedder.transform_market(rows)
    seq_e = embedder.transform_sequence(rows)
    aff_cols = [c for c in V5_AFFINITY_EMB_COLS if c in rows.columns]
    aff = rows[aff_cols].fillna(0.0).to_numpy(dtype=float) if aff_cols else np.zeros((len(rows), 1))
    ev = rows.get('f_evening_tx_z', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-4.0, 4.0).to_numpy(dtype=float)[:, None]
    mat = np.hstack([1.4 * gmm_p[:, :4], 0.7 * kpca, 0.8 * seq_e, 0.7 * aff, 1.2 * ev])
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-6)


class _DeepSkipMLP:
    """5-seed bagged 3-layer Residual MLP with linear skip connection."""

    def __init__(self, base_lin, mlps: list, scale: float = 0.55):
        self.base_lin = base_lin
        self.mlps = mlps
        self.scale = scale

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, sw: np.ndarray, alpha_lin: float, seeds=(11, 29, 42, 73, 101)):
        base = _fit_huber_or_ridge(x, y, sw, alpha_lin)
        resid = np.clip(y - base.predict(x), -4.0, 4.0)
        mlps = []
        for s in seeds:
            m = MLPRegressor(
                hidden_layer_sizes=(64, 32, 16),
                activation='tanh',
                alpha=12.0,
                batch_size=min(128, max(32, len(x) // 12)),
                learning_rate_init=0.004,
                max_iter=120,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=12,
                random_state=s,
            )
            m.fit(x, resid)
            mlps.append(m)
        return cls(base, mlps, scale=0.55)

    def predict(self, x: np.ndarray) -> np.ndarray:
        nl = np.mean([m.predict(x) for m in self.mlps], axis=0)
        return self.base_lin.predict(x) + self.scale * np.clip(nl, -2.5, 2.5)


class _MonoLGBM:
    """Monotonicity-constrained LightGBM preventing bear-market buy-the-dip hallucination."""

    def __init__(self, model):
        self.model = model

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, sw: np.ndarray, mono: list[int], *, max_depth: int = 3, n_est: int = 120):
        import lightgbm as lgb

        m = lgb.LGBMRegressor(
            objective='huber',
            alpha=1.5,
            n_estimators=n_est,
            learning_rate=0.03,
            max_depth=max_depth,
            num_leaves=min(7, 2 ** max_depth - 1),
            min_child_samples=max(30, len(x) // 90),
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_alpha=3.0,
            reg_lambda=18.0,
            monotone_constraints=mono,
            random_state=SEED,
            n_jobs=1,
            verbose=-1,
        )
        m.fit(x, y, sample_weight=sw)
        return cls(m)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)


class _MonoCatBoost:
    """Monotonicity-constrained Oblivious-Tree CatBoostRegressor."""

    def __init__(self, model):
        self.model = model

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, sw: np.ndarray, mono: list[int], *, depth: int = 4, iters: int = 160):
        from catboost import CatBoostRegressor

        m = CatBoostRegressor(
            loss_function='RMSE',
            iterations=iters,
            learning_rate=0.035,
            depth=depth,
            l2_leaf_reg=20.0,
            random_strength=1.5,
            monotone_constraints=mono,
            random_seed=SEED,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
        )
        m.fit(x, y, sample_weight=sw)
        return cls(m)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)


def _v5_raw_moments(fit: _V5HorizonFit, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    h = fit.horizon
    sigma0 = horizon_vol_scale(rows, h)
    beta_col = 'f_beta_overnight_stab' if h == 1 else 'f_beta_shrunk'
    beta_m = rows.get(beta_col, pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    beta_s = rows.get('f_beta_sector', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)

    gmm_p, _ = fit.embedder.transform_market(rows)
    p_bear = gmm_p[:, 0]  # Canonical Bear-Stress posterior!
    stress = rows.get('f_mkt_stress_index', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 4.0).to_numpy(dtype=float)

    if fit.mkt_scaler is not None and fit.mkt_model is not None:
        xm = _assemble_market_x(fit, rows)
        mu_m = fit.mkt_model.predict(xm) * fit.mkt_target_scale
        mu_s = (fit.sec_model.predict(xm) * fit.sec_target_scale) if fit.sec_model is not None else np.zeros(len(rows))
    else:
        mu_m = np.zeros(len(rows))
        mu_s = np.zeros(len(rows))

    mkt_vol_now = rows.get('f_market_vol_20', pd.Series(fit.mkt_vol_med, index=rows.index)).fillna(fit.mkt_vol_med).to_numpy(dtype=float)
    vol_ratio = np.clip(mkt_vol_now / max(fit.mkt_vol_med, 1e-4), 0.55, 2.2)
    sig_m = fit.mkt_sigma * vol_ratio
    sig_s = fit.sec_sigma * vol_ratio

    # Bear-regime & stress drift attenuation
    if fit.downside_kappa > 0.0:
        mu_m = mu_m - fit.downside_kappa * stress * (0.40 * fit.mkt_sigma)
    if fit.bear_regime_shift > 0.0:
        if fit.config.regime_drift_cure and h >= 5:
            ma60_neg = (-rows.get('f_mkt_ma60_dist', pd.Series(0.0, index=rows.index)).fillna(0.0)).clip(0.0, 0.25).to_numpy(dtype=float) / 0.05
            skew_z = rows.get('f_txo_skew_z20', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 3.0).to_numpy(dtype=float) * 0.25 if fit.config.use_txo else 0.0
            sbl_p = rows.get('f_f10_sbl_chg20', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 2.0).to_numpy(dtype=float) * 0.35 if fit.config.use_sbl else 0.0
            bear_sig = p_bear + 0.45 * ma60_neg + 0.25 * skew_z + 0.25 * sbl_p
            mu_m = mu_m - fit.bear_regime_shift * bear_sig * (0.85 * fit.mkt_sigma)
        else:
            mu_m = mu_m - fit.bear_regime_shift * p_bear * (0.85 * fit.mkt_sigma)

    if fit.stock_scaler is not None and fit.stock_model is not None:
        xs = _assemble_stock_x(fit, rows)
        mu_z = fit.stock_model.predict(xs)
        if fit.stock_scale_model is not None and fit.scale_scaler is not None:
            xscale = fit.scale_scaler.transform(rows)
            log_v = np.clip(fit.stock_scale_model.predict(xscale), -1.4, 1.4)
            sig_z = fit.stock_sigma * np.exp(0.5 * log_v)
        else:
            sig_z = np.full(len(rows), fit.stock_sigma)
    else:
        mu_z = np.zeros(len(rows))
        sig_z = np.full(len(rows), fit.stock_sigma)

    mu = beta_m * mu_m + beta_s * mu_s + sigma0 * mu_z
    sig_e = sigma0 * sig_z
    sig = np.sqrt((beta_m * sig_m) ** 2 + (beta_s * sig_s) ** 2 + sig_e ** 2)
    return mu, np.maximum(sig, 1e-4)


def _v5_calibrated_prob(fit: _V5HorizonFit, rows: pd.DataFrame, hurdle_extra: np.ndarray) -> np.ndarray:
    tick = rows.get('f_tick_pct', pd.Series(0.002, index=rows.index)).fillna(0.002).to_numpy(dtype=float)
    hurdle = hurdle_extra + fit.gamma_up * tick

    if fit.config.family == 'emb_knn' and fit.knn_vectors is not None and fit.knn_returns is not None:
        q_vecs = _assemble_knn_vec(fit.embedder, rows)  # (M, D)
        sigma0 = horizon_vol_scale(rows, fit.horizon)
        # Chunked cosine similarity retrieval over Fixed-10 training embeddings
        k_top = min(60, len(fit.knn_vectors))
        p_raw = np.empty(len(rows), dtype=float)
        mem_v = fit.knn_vectors.T  # (D, N_mem)
        mem_z = fit.knn_returns / np.maximum(fit.knn_sigma0, 1e-4)
        chunk = 512
        for start in range(0, len(rows), chunk):
            end = min(len(rows), start + chunk)
            sims = q_vecs[start:end] @ mem_v  # (B, N_mem)
            top_idx = np.argpartition(sims, -k_top, axis=1)[:, -k_top:]
            top_sim = np.take_along_axis(sims, top_idx, axis=1)
            w = np.exp((top_sim - np.max(top_sim, axis=1, keepdims=True)) / max(fit.knn_temp, 0.04))
            w = w / np.sum(w, axis=1, keepdims=True)
            nbr_ret = mem_z[top_idx] * sigma0[start:end, None]
            hits = (nbr_ret > hurdle[start:end, None]).astype(float)
            p_raw[start:end] = np.sum(w * hits, axis=1)
        p_raw = np.clip(p_raw, 1e-4, 1.0 - 1e-4)
        p_t = expit(logit(p_raw) / fit.temperature)
        return np.clip((1.0 - fit.climatology_w) * p_t + fit.climatology_w * fit.prior, 1e-6, 1.0 - 1e-6)

    mu_raw, sig = _v5_raw_moments(fit, rows)
    # Causal online matured-label drift adaptation (strictly uses target_date <= T!)
    clim_mu = np.full(len(rows), fit.long_clim_mu, dtype=float)
    if fit.config.use_online_prior and fit.online_prior_w > 0.0 and 'f_online_mat_ret' in rows.columns:
        on_ret = rows['f_online_mat_ret'].fillna(fit.long_clim_mu).to_numpy(dtype=float)
        clim_mu = (1.0 - fit.online_prior_w) * clim_mu + fit.online_prior_w * on_ret
    mu = (1.0 - fit.climatology_w) * mu_raw + fit.climatology_w * clim_mu
    return _student_t_up_prob(mu, sig, hurdle, fit.scale_mult * fit.temperature, fit.nu, 1.0)


def _fit_one_v5_horizon(
    frame_with_online: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    test_start: pd.Timestamp,
    horizon: int,
    cfg: V5StrategyConfig,
) -> _V5HorizonFit:
    cal = pd.DatetimeIndex(calendar)
    pos = cal.get_loc(pd.Timestamp(test_start))
    core = fixed_rows(frame_with_online).copy()
    core['actual_return'] = core[f'return_{horizon}']
    core['target_date'] = core[f'target_date_{horizon}']
    core['label_available_at'] = core[f'label_available_at_{horizon}']

    def window_before(boundary_idx: int, count: int, allow_shorter: bool = False):
        stop = boundary_idx - horizon
        start = max(0, stop - count) if allow_shorter else (stop - count)
        days = cal[start:stop]
        ok = core['date'].isin(days) & mature_before(core, cal[boundary_idx])
        return start, core.loc[ok].copy()

    cal_start, calibration = window_before(pos, cfg.calibration_days)
    _, train = window_before(cal_start, cfg.training_days, allow_shorter=True)
    long_ok = core['date'].lt(cal[cal_start]) & mature_before(core, cal[cal_start])
    long_hist = core.loc[long_ok].copy()

    # Overlap-uniqueness + balanced regime weighting
    u_w = np.asarray(uniqueness(train[['date', 'ticker', 'target_date']], cal), dtype=float)
    pos_map = pd.Series(np.arange(len(cal), dtype=float), index=cal)
    age = float(pos_map.reindex(train['date']).max()) - pos_map.reindex(train['date']).to_numpy(dtype=float)
    sw = u_w * np.power(0.5, np.maximum(age, 0.0) / (504.0 if horizon == 1 else 1008.0))
    sw = sw / max(float(np.mean(sw)), 1e-8)

    r_tr = train['actual_return'].to_numpy(dtype=float)
    y_train = (r_tr > 0.0).astype(float)
    prior = float((np.dot(sw, y_train) + 1.0) / (sw.sum() + 2.0))
    long_clim_mu = float(np.mean(np.clip(long_hist['actual_return'].to_numpy(dtype=float), -0.25, 0.25))) if len(long_hist) >= 200 else float(np.average(r_tr, weights=sw))

    embedder = V5CausalEmbedder.fit(
        train,
        min_feature_days=cfg.min_feature_days,
        use_txo=cfg.use_txo,
        use_sbl=cfg.use_sbl,
        use_rev=cfg.use_rev,
    )
    fit = _V5HorizonFit(horizon=horizon, config=cfg, prior=prior, long_clim_mu=long_clim_mu, embedder=embedder)

    y_cal = calibration['actual_return'].gt(0.0).to_numpy(dtype=float)
    tick_cal = calibration['f_tick_pct'].fillna(0.002).to_numpy(dtype=float)
    c_cal = np.zeros(len(calibration), dtype=float)

    # Special case: Embedding kNN Historical Analog Retrieval
    if cfg.family == 'emb_knn':
        fit.knn_vectors = _assemble_knn_vec(embedder, train)
        fit.knn_returns = r_tr
        fit.knn_sigma0 = horizon_vol_scale(train, horizon)
        fit.gamma_up = 0.5
        best_knn = (np.inf, 0.15, 1.0, 0.0)
        for kt in (0.08, 0.15, 0.30):
            fit.knn_temp = kt
            fit.temperature = 1.0
            fit.climatology_w = 0.0
            p0 = _v5_calibrated_prob(fit, calibration, c_cal)
            odds = logit(np.clip(p0, 1e-5, 1.0 - 1e-5))
            lt = float(minimize_scalar(lambda x: float(np.mean(np.logaddexp(0.0, odds / math.exp(x)) - y_cal * (odds / math.exp(x))) + 0.02 * x * x), bounds=(-0.6, 1.4), method='bounded').x)
            temp = math.exp(lt)
            pt = expit(odds / temp)
            for cw in (0.0, 0.20, 0.40):
                loss = float(np.mean(((1.0 - cw) * pt + cw * prior - y_cal) ** 2)) + 0.0005 * cw
                if loss < best_knn[0]:
                    best_knn = (loss, kt, temp, cw)
        fit.knn_temp, fit.temperature, fit.climatology_w = best_knn[1], best_knn[2], best_knn[3]
        fit.cal_brier = best_knn[0]
        return fit

    # --- Layer 1: Day-level Market & Sector ---
    neff_scale = float(horizon)
    day_df = train.drop_duplicates('date').sort_values('date').copy()
    mkt_cols = _eligible_cols(day_df, _v5_mkt_cols(cfg, horizon), cfg.min_feature_days)
    mkt_targets = train.assign(_r=r_tr).groupby('date')['_r'].mean().reindex(day_df['date']).to_numpy(dtype=float)
    tech_t = train.loc[train['ticker'].isin(FIXED_TECH)].assign(_r=r_tr[train['ticker'].isin(FIXED_TECH)]).groupby('date')['_r'].mean()
    fin_t = train.loc[train['ticker'].isin(FIXED_FIN)].assign(_r=r_tr[train['ticker'].isin(FIXED_FIN)]).groupby('date')['_r'].mean()
    sec_targets = (tech_t - fin_t).reindex(day_df['date']).fillna(0.0).to_numpy(dtype=float)
    day_u = np.asarray(uniqueness(day_df[['date', 'ticker', 'target_date']], cal), dtype=float)
    day_w = day_u / max(float(np.mean(day_u)), 1e-8)

    mkt_vol_med = float(np.nanmedian(day_df['f_market_vol_20'].to_numpy(dtype=float)))
    fit.mkt_vol_med = mkt_vol_med if np.isfinite(mkt_vol_med) and mkt_vol_med > 1e-4 else 0.01

    if mkt_cols:
        m_scaler = _Scaler.fit(day_df, mkt_cols)
        fit.mkt_scaler = m_scaler
        fit.mkt_cols = mkt_cols
        xm = _assemble_market_x(fit, day_df)
        alpha_m = max(25.0, 35.0 * neff_scale * max(1.0, xm.shape[1] / 10.0))
        m_scale = max(float(np.sqrt(np.average(mkt_targets ** 2, weights=day_w))), 0.002)
        s_scale = max(float(np.sqrt(np.average(sec_targets ** 2, weights=day_w))), 0.001)
        fit.mkt_target_scale = m_scale
        fit.sec_target_scale = s_scale
        y_m_std = np.clip(mkt_targets / m_scale, -5.0, 5.0)
        y_s_std = np.clip(sec_targets / s_scale, -5.0, 5.0)

        # Build monotone constraints for Layer-1 (active on T+5/10/30 to cure bear buy-the-dip!)
        mono_m = [MONOTONE_SIGNS_MARKET.get(c, 0) if (cfg.use_monotone and horizon >= 5) else 0 for c in mkt_cols]
        if cfg.use_embeddings:
            # GMM cols: [bear(-1), mild_bear(0), mild_bull(0), bull(+1), entropy(0)] + 6 KPCA(0)
            gmm_mono = [-1, 0, 0, 1, 0] if (cfg.use_monotone and horizon >= 5) else [0, 0, 0, 0, 0]
            mono_m.extend(gmm_mono + [0] * 6)

        if cfg.family in ('mono_lgbm', 'online_regime_cure'):
            mkt_model = _MonoLGBM.fit(xm, y_m_std, day_w, mono_m, max_depth=2, n_est=90)
        elif cfg.family == 'mono_catboost':
            mkt_model = _MonoCatBoost.fit(xm, y_m_std, day_w, mono_m, depth=3, iters=110)
        elif cfg.family == 'spline_gam':
            mkt_model = _SplineGAM.fit(xm, y_m_std, day_w, alpha_m)
        else:
            mkt_model = _fit_huber_or_ridge(xm, y_m_std, day_w, alpha_m)

        sec_model = Ridge(alpha=alpha_m * 1.5, fit_intercept=False).fit(xm, y_s_std, sample_weight=day_w)
        fit.mkt_model = mkt_model
        fit.sec_model = sec_model
        res_m = mkt_targets - mkt_model.predict(xm) * m_scale
        res_s = sec_targets - sec_model.predict(xm) * s_scale
        fit.mkt_sigma = max(float(np.sqrt(np.average(res_m ** 2, weights=day_w))), 0.002 * math.sqrt(horizon))
        fit.sec_sigma = max(float(np.sqrt(np.average(res_s ** 2, weights=day_w))), 0.001 * math.sqrt(horizon))

    # --- Layer 2: Cross-Sectional Pure Residual Model ---
    day_m_map = pd.Series(mkt_targets, index=day_df['date'])
    day_s_map = pd.Series(sec_targets, index=day_df['date'])
    beta_col = 'f_beta_overnight_stab' if horizon == 1 else 'f_beta_shrunk'
    bm = train[beta_col].fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    bs = train['f_beta_sector'].fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)
    resid_target = r_tr - bm * train['date'].map(day_m_map).to_numpy(dtype=float) - bs * train['date'].map(day_s_map).to_numpy(dtype=float)
    sigma0_tr = horizon_vol_scale(train, horizon)
    z_target = np.clip(resid_target / sigma0_tr, -6.0, 6.0)

    stock_cols = _eligible_cols(train, _v5_stk_cols(cfg, horizon), cfg.min_feature_days)
    if stock_cols:
        s_scaler = _Scaler.fit(train, stock_cols)
        fit.stock_scaler = s_scaler
        fit.stock_cols = stock_cols
        xs = _assemble_stock_x(fit, train)
        alpha_s = max(35.0, 50.0 * math.sqrt(neff_scale) * max(1.0, xs.shape[1] / 24.0))

        mono_s = [MONOTONE_SIGNS_STOCK.get(c, 0) if (cfg.use_monotone and horizon >= 5) else 0 for c in stock_cols]
        if cfg.use_embeddings:
            mono_s.extend([0] * 6 + ([0, 0]))

        if cfg.family == 'mono_lgbm':
            s_model = _MonoLGBM.fit(xs, z_target, sw, mono_s, max_depth=3, n_est=120)
        elif cfg.family == 'mono_catboost':
            s_model = _MonoCatBoost.fit(xs, z_target, sw, mono_s, depth=4, iters=160)
        elif cfg.family == 'deep_resnet_mlp':
            s_model = _DeepSkipMLP.fit(xs, z_target, sw, alpha_s)
        elif cfg.family == 'spline_gam':
            s_model = _SplineGAM.fit(xs, z_target, sw, alpha_s)
        elif cfg.use_group_dro:
            s_model, _ = _mild_group_dro_fit(xs, z_target, sw, _fixed_ten_groups(train), alpha_s)
        else:
            # online_regime_cure uses fast Huber/Ridge Layer-2 + monotonic Layer-1 + online prior
            s_model = _fit_huber_or_ridge(xs, z_target, sw, alpha_s)

        fit.stock_model = s_model
        res_z = z_target - s_model.predict(xs)
        base_sig = max(float(np.sqrt(np.average(res_z ** 2, weights=sw))), 0.25)
        fit.stock_sigma = base_sig

        scale_cols = _eligible_cols(train, tuple(dict.fromkeys(stock_cols + HETERO_SCALE_EXTRA_COLS)), cfg.min_feature_days)
        sc_scaler = _Scaler.fit(train, scale_cols)
        log_r2 = np.log(np.maximum(res_z ** 2, (0.15 * base_sig) ** 2)) - math.log(base_sig ** 2)
        fit.scale_scaler = sc_scaler
        fit.stock_scale_model = Ridge(alpha=alpha_s * 5.0).fit(sc_scaler.transform(train), np.clip(log_r2, -3.0, 3.0), sample_weight=sw)

    # --- Hurdle, Shape & Causal Online-Prior / Bear-Regime Calibration (Strictly Fixed-10!) ---
    mu_cal, sig_cal = _v5_raw_moments(fit, calibration)
    stress_cal = calibration.get('f_mkt_stress_index', pd.Series(0.0, index=calibration.index)).fillna(0.0).clip(0.0, 4.0).to_numpy(dtype=float)
    gmm_cal, _ = embedder.transform_market(calibration)
    p_bear_cal = gmm_cal[:, 0]
    if cfg.regime_drift_cure and horizon >= 5:
        ma60_neg_c = (-calibration.get('f_mkt_ma60_dist', pd.Series(0.0, index=calibration.index)).fillna(0.0)).clip(0.0, 0.25).to_numpy(dtype=float) / 0.05
        skew_z_c = calibration.get('f_txo_skew_z20', pd.Series(0.0, index=calibration.index)).fillna(0.0).clip(0.0, 3.0).to_numpy(dtype=float) * 0.25 if cfg.use_txo else 0.0
        sbl_p_c = calibration.get('f_f10_sbl_chg20', pd.Series(0.0, index=calibration.index)).fillna(0.0).clip(0.0, 2.0).to_numpy(dtype=float) * 0.35 if cfg.use_sbl else 0.0
        bear_sig_cal = p_bear_cal + 0.45 * ma60_neg_c + 0.25 * skew_z_c + 0.25 * sbl_p_c
    else:
        bear_sig_cal = p_bear_cal
    beta_m_cal = calibration.get(beta_col, pd.Series(1.0, index=calibration.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    is_up = calibration['actual_return'].gt(0.0).to_numpy()
    is_dn = calibration['actual_return'].lt(0.0).to_numpy()

    best = (np.inf, 0.5, 0.5, 1.0, 8.0, 0.0, 0.0)
    for nu in (5.0, 10.0, 100.0):
        def obj_ord(params):
            g_up, g_dn, log_s, dk, br = params
            mu_eff = mu_cal - beta_m_cal * (dk * stress_cal * (0.40 * fit.mkt_sigma) + br * bear_sig_cal * (0.85 * fit.mkt_sigma))
            s_eff = sig_cal * math.exp(log_s)
            h_u = c_cal + g_up * tick_cal
            h_d = c_cal - g_dn * tick_cal
            cdf_u = ndtr((h_u - mu_eff) / s_eff) if nu >= 80.0 else stdtr(nu, (h_u - mu_eff) / s_eff)
            cdf_d = ndtr((h_d - mu_eff) / s_eff) if nu >= 80.0 else stdtr(nu, (h_d - mu_eff) / s_eff)
            p_up = np.clip(1.0 - cdf_u, 1e-6, 1.0 - 1e-6)
            p_dn = np.clip(cdf_d, 1e-6, 1.0 - 1e-6)
            p_ti = np.clip(cdf_u - cdf_d, 1e-6, 1.0 - 1e-6)
            nll = -np.mean(np.where(is_up, np.log(p_up), np.where(is_dn, np.log(p_dn), np.log(p_ti))))
            reg = 0.02 * ((g_up - 0.5) ** 2 + (g_dn - 0.5) ** 2) + 0.04 * (log_s ** 2) + 0.02 * (dk ** 2) + 0.02 * (br ** 2)
            return float(nll + reg)

        g_b = (cfg.gamma_floor, 1.25)
        br_b = (0.0, 2.0 if cfg.regime_drift_cure else 1.5) if horizon >= 5 else (0.0, 0.6)
        res = minimize(obj_ord, [0.5, 0.5, 0.0, 0.0, 0.0], method='L-BFGS-B', bounds=[g_b, g_b, (-0.7, 0.9), (0.0, 1.5), br_b])
        if res.fun < best[0]:
            best = (float(res.fun), float(res.x[0]), float(res.x[1]), float(math.exp(res.x[2])), nu, float(res.x[3]), float(res.x[4]))

    _, fit.gamma_up, fit.gamma_dn, fit.scale_mult, fit.nu, fit.downside_kappa, fit.bear_regime_shift = best

    # Tune climatology_w + causal online_prior_w + temperature strictly on Fixed-10 calibration
    if len(np.unique(y_cal)) == 2:
        mu_c2, sig_c2 = _v5_raw_moments(fit, calibration)
        hurdle_c = c_cal + fit.gamma_up * tick_cal
        on_ret_cal = calibration.get('f_online_mat_ret', pd.Series(fit.long_clim_mu, index=calibration.index)).fillna(fit.long_clim_mu).to_numpy(dtype=float)
        ow_grid = (0.0, 0.35, 0.70, 1.0) if (cfg.use_online_prior and horizon >= 5) else (0.0,)
        cw_grid = (0.0, 0.20, 0.40, 0.60, 0.75) if cfg.regime_drift_cure else (0.0, 0.20, 0.40, 0.60)
        best_c = (np.inf, 0.0, 0.0, 1.0)
        for cw in cw_grid:
            for ow in ow_grid:
                cm = (1.0 - ow) * fit.long_clim_mu + ow * on_ret_cal
                mu_w = (1.0 - cw) * mu_c2 + cw * cm
                def obj_t(lt):
                    p = _student_t_up_prob(mu_w, sig_c2, hurdle_c, fit.scale_mult * math.exp(lt), fit.nu, 1.0)
                    return float(np.mean((p - y_cal) ** 2)) + 0.005 * (lt ** 2)
                rt = minimize_scalar(obj_t, bounds=(-0.45, 0.65), method='bounded')
                sc = float(rt.fun) + 0.0002 * cw
                if sc < best_c[0]:
                    best_c = (sc, float(cw), float(ow), float(math.exp(rt.x)))
        fit.climatology_w, fit.online_prior_w, fit.temperature = best_c[1], best_c[2], best_c[3]

    fit.cal_brier = float(np.mean((_v5_calibrated_prob(fit, calibration, c_cal) - y_cal) ** 2))
    return fit


def fit_v5_suite(frame: pd.DataFrame, calendar: pd.DatetimeIndex, test_start: pd.Timestamp, cfg: V5StrategyConfig) -> V5Suite:
    fits = {}
    for h in HORIZONS:
        online_df = build_causal_online_prior_series(frame, calendar, h, halflife_days=15.0 if h <= 5 else 25.0)
        f_h = frame.merge(online_df, on='date', how='left', validate='many_to_one')
        fits[h] = _fit_one_v5_horizon(f_h, calendar, test_start, h, cfg)
    return V5Suite(config=cfg, horizons=fits, calendar=pd.DatetimeIndex(calendar))


def predict_v5_suite(
    suite: V5Suite,
    rows: pd.DataFrame,
    *,
    full_frame_for_online: pd.DataFrame | None = None,
    calendar_override: pd.DatetimeIndex | None = None,
    hurdle_map: dict | None = None,
    horizons=HORIZONS,
) -> pd.DataFrame:
    h_map = hurdle_map or {}
    cal_use = pd.DatetimeIndex(calendar_override) if calendar_override is not None else suite.calendar
    out = []
    for h in horizons:
        fit = suite.horizons[h]
        r_in = rows
        if full_frame_for_online is not None:
            online_df = build_causal_online_prior_series(full_frame_for_online, cal_use, h, halflife_days=15.0 if h <= 5 else 25.0)
            r_in = rows.drop(columns=[c for c in ('f_online_mat_up', 'f_online_mat_ret') if c in rows.columns]).merge(
                online_df, on='date', how='left', validate='many_to_one'
            )
        extra = np.array([h_map.get((d, t, h), 0.0) for d, t in zip(r_in['date'], r_in['ticker'], strict=True)], dtype=float)
        p = _v5_calibrated_prob(fit, r_in, extra)
        p = np.clip(np.where(np.isfinite(p), p, fit.prior), 1e-6, 1.0 - 1e-6)
        df_h = pd.DataFrame(
            dict(
                date=r_in['date'].to_numpy(),
                ticker=r_in['ticker'].to_numpy(),
                horizon=int(h),
                probability_up=p,
                threshold=float(fit.threshold),
            )
        )
        ret_col = f'return_{h}'
        td_col = f'target_date_{h}'
        if ret_col in r_in.columns:
            df_h['actual_return'] = r_in[ret_col].to_numpy(dtype=float)
        if td_col in r_in.columns:
            df_h['target_date'] = r_in[td_col].to_numpy()
        out.append(df_h)
    return pd.concat(out, ignore_index=True)
