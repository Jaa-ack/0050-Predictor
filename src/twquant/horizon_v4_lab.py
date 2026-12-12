"""Standalone V4 multi-architecture strategy lab for the 20:00 four-horizon forecast.

Implements 8 diverse, strictly causal, Fixed-10-isolated strategy architectures
(S1-S8) plus a dev-selected cross-family BIN log-odds meta-ensemble (S9) without
modifying any frozen V1/V2/V3 protocol, model, ledger, or shared utility.

New strictly causal features (verified by full causal prefix invariance &
external-stock perturbation isolation audits):
  1. 3-Factor TAIFEX Futures (TX + TE + TF financial futures): 13:30->13:45 basis,
     regular close location, prior night return/range, 15:00 evening open & z-score,
     TE-TF rotation, and TX-(TE,TF) non-tech/non-fin residual.
  2. US 7-Sector ETF Causal Vector Alignment (GenAI F2): trailing 60-day
     per-stock softmax correlation weights over (SMH, XLF, XLB, XLE, XLI, XLP, XLC)
     relative returns — zero ticker IDs, zero-shot cross-sector generalization.
  3. Asymmetric Upside/Downside Beta Disentanglement (GenAI F1): separates stock
     upside beta (beta_up) vs bear-day downside beta (beta_dn) against Fixed-10.
  4. Overhead-Supply & Institutional-Selling Chip Fragility (GenAI F3): trailing
     20-day volume share above current close interacted with T-1 foreign selling.
  5. Multi-horizon Market Regime & Stress Dynamics: MA20/MA60 trend distances,
     downside semi-volatility ratio, VIX 20-day z-score, and per-stock drawdown.

Strategies (S1-S8):
  - S1_3Factor_PhysFloor:      3-factor futures + US 7-sector + ordered 3-class
                               with physical tick hurdle floor (gamma_up >= 0.35).
  - S2_Decoupled_LightGBM:     Decoupled Layer-1 + regularized LightGBM Layer-2
                               residual model + heteroskedastic Student-t hurdle.
  - S3_Decoupled_CatBoost:     Decoupled Layer-1 + oblivious-tree CatBoost Layer-2
                               residual model + heteroskedastic Student-t hurdle.
  - S4_Residual_MLP_Bag:       Decoupled Layer-1 + 3-seed bagged Residual MLP
                               nonlinear correction + heteroskedastic Student-t.
  - S5_Spline_GAM_Hurdle:      Decoupled Layer-1 + cubic B-Spline GAM (smooth
                               nonlinear curves) + ordered 3-class Tick hurdle.
  - S6_Regime_LongPrior_Uniq:  Expanding bull+bear long-window climatology prior +
                               overlap-uniqueness weights + stress-gated drift.
  - S7_CatBoost_MultiQuantile: Native CatBoost MultiQuantile residual distribution
                               interpolated at exact physical Tick + action hurdle.
  - S8_GenAI_CDIN_AsymRegime:  GenAI co-designed Causal Disentangled Interference
                               Network (asymmetric beta+/beta- + US sector vector
                               + chip fragility + soft-gated two-regime MoE).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, ndtr, stdtr
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import SplineTransformer

from .horizon_next.validation import SEED, fixed_rows, mature_before, uniqueness
from .horizon_structural import (
    EVENING_MARKET_COLS,
    FIXED_FIN,
    FIXED_OTHER,
    FIXED_TECH,
    MARKET_BASE_COLS,
    STOCK_CROSS_SECTIONAL_COLS,
    StructuralConfig,
    _Scaler,
    _eligible_cols,
    _fixed_ten_groups,
    _rolling_beta,
    _sample_weights,
    _student_t_up_prob,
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
    add_combo_features,
)
from .opening_horizons import HORIZONS
from .taifex_history import parse_taifex_history
from .universe import TRAINING_TICKERS


US_SECTOR_ETFS = ('SMH', 'XLF', 'XLB', 'XLE', 'XLI', 'XLP', 'XLC')

TF_FUTURES_COLS = (
    'f_tf_basis_1345',
    'f_tf_reg_close_loc',
    'f_prev_tf_night_ret',
    'f_prev_tf_night_range',
    'f_evening_tf_open',
    'f_evening_tf_z',
    'f_evening_te_minus_tf',
    'f_tx_non_tech_fin_resid',
)

REGIME_EXTRA_MARKET_COLS = (
    'f_mkt_ma20_dist',
    'f_mkt_ma60_dist',
    'f_mkt_down_vol_ratio',
    'f_macro_vix_z20',
    'f_us_xlb_ret5',
    'f_us_xle_ret5',
    'f_us_xli_ret5',
    'f_us_xlp_ret5',
    'f_us_xlc_ret5',
)

GENAI_STOCK_COLS = (
    'f_us_sector_align_1d',
    'f_us_sector_align_5d',
    'f_overhead_supply_20',
    'f_chip_fragility',
    'f_beta_asym',
    'f_stock_ma60_dist',
    'f_stock_dd60',
)


# ---------------------------------------------------------------------------
# Strictly Causal Feature Builders (V4 Extensions)
# ---------------------------------------------------------------------------

def build_tf_futures_features(
    night_path: Path,
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build strictly causal roll-free TF (financial futures) & 3-factor rotation features."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    core = prices.loc[prices['ticker'].isin(TRAINING_TICKERS)].copy()
    core['date'] = pd.to_datetime(core['date']).astype('datetime64[ns]')
    core = core.drop_duplicates(['date', 'ticker'], keep='last')
    c_mat = core.pivot(index='date', columns='ticker', values='close').reindex(index=cal, columns=TRAINING_TICKERS)
    r_mat = c_mat.pct_change(1, fill_method=None)
    f10_fin_ret1 = r_mat[list(FIXED_FIN)].mean(axis=1).where(r_mat[list(FIXED_FIN)].notna().all(axis=1))
    f10_mkt_ret1 = r_mat.mean(axis=1).where(r_mat.notna().all(axis=1))
    f10_mkt_vol20 = f10_mkt_ret1.rolling(20, min_periods=12).std().clip(lower=0.004)

    hist = parse_taifex_history(night_path.read_bytes())
    out = pd.DataFrame({'date': cal})

    # TF regular session & prior completed night session
    sub = hist.loc[hist['contract'].eq('TF')].copy()
    reg_all = sub.loc[
        sub['session'].eq('regular') & sub['close'].gt(0),
        ['trade_date', 'expiry', 'open', 'high', 'low', 'close'],
    ].sort_values(['expiry', 'trade_date'])
    reg_all['prev_close'] = reg_all.groupby('expiry')['close'].shift(1)
    reg = reg_all.loc[
        reg_all['expiry'].str.fullmatch(r'[0-9]{6}', na=False)
        & reg_all['expiry'].ge(reg_all['trade_date'].dt.strftime('%Y%m'))
    ].sort_values(['trade_date', 'expiry']).drop_duplicates('trade_date')
    reg['ret_reg'] = reg['close'] / reg['prev_close'] - 1.0
    hl = (reg['high'] - reg['low']).where(reg['high'] > reg['low'])
    reg['reg_close_loc'] = ((reg['close'] - reg['low']) / hl).fillna(0.5) - 0.5
    reg_s = reg.set_index('trade_date').reindex(cal)

    prev_n = sub.loc[
        sub['session'].eq('night')
        & sub['open'].gt(0)
        & sub['close'].gt(0)
        & sub['trade_date'].isin(cal)
        & sub['expiry'].str.fullmatch(r'[0-9]{6}', na=False)
        & sub['expiry'].ge(sub['trade_date'].dt.strftime('%Y%m'))
    ].sort_values(['trade_date', 'expiry']).drop_duplicates('trade_date').set_index('trade_date').reindex(cal)

    # Same-day 15:00 TF evening open (TAIFEX attributes evening of day T to next session T+1)
    prev_day_map = pd.Series(cal, index=cal).shift(1)
    tf_ev = sub.loc[
        sub['session'].eq('night')
        & sub['open'].gt(0)
        & sub['expiry'].str.fullmatch(r'[0-9]{6}', na=False)
        & sub['expiry'].ge(sub['trade_date'].dt.strftime('%Y%m'))
    ].copy()
    tf_ev['anchor_date'] = tf_ev['trade_date'].map(prev_day_map)
    tf_ev = tf_ev.loc[tf_ev['anchor_date'].notna()].copy()
    reg_ref = reg_all[['trade_date', 'expiry', 'close']].rename(
        columns={'trade_date': 'anchor_date', 'close': 'reg_close'}
    )
    tf_ev = tf_ev.merge(reg_ref, on=['anchor_date', 'expiry'], how='inner')
    tf_ev = tf_ev.sort_values(['anchor_date', 'expiry']).drop_duplicates('anchor_date')
    tf_ev['ev_open_ret'] = (tf_ev['open'] / tf_ev['reg_close'] - 1.0).clip(-0.08, 0.08)
    tf_ev_s = tf_ev.set_index('anchor_date')['ev_open_ret'].reindex(cal)

    out['f_tf_basis_1345'] = np.clip((reg_s['ret_reg'] - f10_fin_ret1).to_numpy(dtype=float), -0.06, 0.06)
    out['f_tf_reg_close_loc'] = reg_s['reg_close_loc'].to_numpy(dtype=float)
    out['f_prev_tf_night_ret'] = np.clip((prev_n['close'] / prev_n['open'] - 1.0).to_numpy(dtype=float), -0.10, 0.10)
    out['f_prev_tf_night_range'] = np.clip(((prev_n['high'] - prev_n['low']) / prev_n['open']).to_numpy(dtype=float), 0.0, 0.15)
    out['f_evening_tf_open'] = tf_ev_s.to_numpy(dtype=float)
    out['f_evening_tf_z'] = np.clip((tf_ev_s / f10_mkt_vol20).to_numpy(dtype=float), -6.0, 6.0)
    out['_tf_reg_ret'] = reg_s['ret_reg'].to_numpy(dtype=float)
    return out.replace([np.inf, -np.inf], np.nan)


def build_us_7sector_table(sector_path: Path, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Build strictly causal PIT-aligned US 7-sector ETF 1d & 5d return table."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    sec = pd.read_csv(sector_path)
    sec['date'] = pd.to_datetime(sec['date']).astype('datetime64[ns]')
    # US close (~21:00 UTC on date D) is strictly available before Taiwan 20:00 on D+1 calendar day
    sec['avail_date'] = sec['date'] + pd.Timedelta(days=1)
    piv = sec.pivot_table(index='avail_date', columns='symbol', values='adj_close', aggfunc='last').sort_index()
    all_idx = piv.index.union(cal).sort_values()
    aligned = piv.reindex(all_idx).ffill(limit=7).reindex(cal)

    out = pd.DataFrame({'date': cal})
    r1_cols, r5_cols = {}, {}
    for sym in US_SECTOR_ETFS:
        if sym in aligned.columns:
            s = aligned[sym]
            r1 = s.pct_change(1, fill_method=None).clip(-0.15, 0.15)
            r5 = s.pct_change(5, fill_method=None).clip(-0.30, 0.30)
            r1_cols[sym] = r1
            r5_cols[sym] = r5
            lc = sym.lower()
            out[f'_us_sec_{lc}_r1'] = r1.to_numpy(dtype=float)
            out[f'_us_sec_{lc}_r5'] = r5.to_numpy(dtype=float)
            if sym not in ('SMH', 'XLF'):
                out[f'f_us_{lc}_ret5'] = r5.to_numpy(dtype=float)

    if r1_cols:
        r1_df = pd.DataFrame(r1_cols, index=cal)
        r5_df = pd.DataFrame(r5_cols, index=cal)
        m1 = r1_df.mean(axis=1)
        m5 = r5_df.mean(axis=1)
        for sym in r1_cols:
            lc = sym.lower()
            out[f'_us_rel_{lc}_r1'] = (r1_df[sym] - m1).to_numpy(dtype=float)
            out[f'_us_rel_{lc}_r5'] = (r5_df[sym] - m5).to_numpy(dtype=float)
    return out.replace([np.inf, -np.inf], np.nan)


def add_v4_features(
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    evening: pd.DataFrame | None = None,
    futures_struct: pd.DataFrame | None = None,
    tf_futures: pd.DataFrame | None = None,
    slow_market: pd.DataFrame | None = None,
    slow_stock: pd.DataFrame | None = None,
    us_sectors: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly causal V4 feature panel extending V3 combo features."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    frame = add_combo_features(
        prices,
        cal,
        evening=evening,
        futures_struct=futures_struct,
        slow_market=slow_market,
        slow_stock=slow_stock,
    )

    # Merge TF 3-factor futures
    if tf_futures is not None and not tf_futures.empty:
        tf = tf_futures.copy()
        tf['date'] = pd.to_datetime(tf['date']).astype('datetime64[ns]')
        tcols = [c for c in tf.columns if c.startswith('f_') and c not in frame.columns]
        if tcols:
            frame = frame.merge(tf[['date', *tcols]].drop_duplicates('date'), on='date', how='left', validate='many_to_one')
        if 'f_evening_te_open' in frame.columns and 'f_evening_tf_open' in frame.columns:
            frame['f_evening_te_minus_tf'] = (frame['f_evening_te_open'] - frame['f_evening_tf_open']).clip(-0.08, 0.08)
        if 'f_evening_tx_open' in frame.columns and 'f_evening_te_open' in frame.columns and 'f_evening_tf_open' in frame.columns:
            # Implied non-tech/non-financial residual evening move
            frame['f_tx_non_tech_fin_resid'] = (
                frame['f_evening_tx_open'] - 0.65 * frame['f_evening_te_open'] - 0.15 * frame['f_evening_tf_open']
            ).clip(-0.06, 0.06)

    # Merge US 7-sector market columns
    us_rel_r1 = None
    us_rel_r5 = None
    us_raw_r1 = None
    if us_sectors is not None and not us_sectors.empty:
        us = us_sectors.copy()
        us['date'] = pd.to_datetime(us['date']).astype('datetime64[ns]')
        us = us.drop_duplicates('date').set_index('date').reindex(cal)
        mcols = [c for c in us.columns if c.startswith('f_') and c not in frame.columns]
        if mcols:
            frame = frame.merge(us[mcols].rename_axis('date').reset_index(), on='date', how='left', validate='many_to_one')
        avail_syms = [s for s in US_SECTOR_ETFS if f'_us_rel_{s.lower()}_r1' in us.columns]
        if avail_syms:
            us_rel_r1 = pd.DataFrame({s: us[f'_us_rel_{s.lower()}_r1'] for s in avail_syms}, index=cal)
            us_rel_r5 = pd.DataFrame({s: us[f'_us_rel_{s.lower()}_r5'] for s in avail_syms}, index=cal)
            us_raw_r1 = pd.DataFrame({s: us[f'_us_sec_{s.lower()}_r1'] for s in avail_syms}, index=cal)

    # Fixed-10 market regime & trend features (strictly TRAINING_TICKERS!)
    core = frame.loc[frame['ticker'].isin(TRAINING_TICKERS)]
    ret_mat = core.pivot(index='date', columns='ticker', values='f_return_1').reindex(index=cal, columns=TRAINING_TICKERS)
    mkt_ret1 = ret_mat.mean(axis=1).where(ret_mat.notna().all(axis=1))
    cum_idx = np.exp(np.log1p(mkt_ret1.fillna(0.0).clip(-0.5, 0.5)).cumsum())
    ma20 = cum_idx.rolling(20, min_periods=10).mean()
    ma60 = cum_idx.rolling(60, min_periods=25).mean()
    mkt_ma20_dist = (cum_idx / ma20 - 1.0).where(mkt_ret1.notna()).clip(-0.25, 0.25)
    mkt_ma60_dist = (cum_idx / ma60 - 1.0).where(mkt_ret1.notna()).clip(-0.35, 0.35)

    # Downside vs total semi-volatility ratio on Fixed-10 market
    neg_sq = np.where(mkt_ret1 < 0.0, mkt_ret1 ** 2, 0.0)
    neg_s = pd.Series(neg_sq, index=cal).where(mkt_ret1.notna())
    tot_s = (mkt_ret1 ** 2).where(mkt_ret1.notna())
    down_vol_ratio = np.sqrt(
        (neg_s.rolling(20, min_periods=10).mean() + 1e-8) / (tot_s.rolling(20, min_periods=10).mean() + 1e-8)
    ).clip(0.2, 1.5)

    frame['f_mkt_ma20_dist'] = frame['date'].map(mkt_ma20_dist)
    frame['f_mkt_ma60_dist'] = frame['date'].map(mkt_ma60_dist)
    frame['f_mkt_down_vol_ratio'] = frame['date'].map(down_vol_ratio)

    if 'f_macro_vix' in frame.columns:
        vix_s = frame.drop_duplicates('date').set_index('date')['f_macro_vix'].reindex(cal)
        vix_mu = vix_s.rolling(60, min_periods=20).mean()
        vix_sd = vix_s.rolling(60, min_periods=20).std().clip(lower=1.0)
        vix_z = ((vix_s - vix_mu) / vix_sd).clip(-4.0, 5.0)
        frame['f_macro_vix_z20'] = frame['date'].map(vix_z)

    # TF financial factor return (strictly Fixed-10 fin fallback if TF missing)
    fin_ret1 = ret_mat[list(FIXED_FIN)].mean(axis=1).where(ret_mat[list(FIXED_FIN)].notna().all(axis=1))

    # Per-stock strictly causal features: asymmetric beta (F1), US 7-sector alignment (F2),
    # overhead supply (F3), financial beta, and own MA60/drawdown
    from .features import _timestamps
    from .opening_horizons import DECISION

    data = prices.copy()
    data['date'] = pd.to_datetime(data['date']).astype('datetime64[ns]')
    data['available_at'] = _timestamps(data['available_at'], 'available_at', allow_missing=True)
    cutoff = pd.Series(
        pd.DatetimeIndex(data['date']).tz_localize('Asia/Taipei').tz_convert('UTC') + DECISION,
        index=data.index,
    )
    data = data.loc[data['available_at'].le(cutoff)].copy()
    valid = data['volume'].gt(0) | data['ticker'].eq('IX0001')
    data.loc[~valid, ['open', 'high', 'low', 'close']] = np.nan

    mkt_up_mask = mkt_ret1 > 0.0
    mkt_dn_mask = mkt_ret1 < 0.0
    mkt_up_r = mkt_ret1.where(mkt_up_mask)
    mkt_dn_r = mkt_ret1.where(mkt_dn_mask)

    parts = []
    for ticker, rows in data.groupby('ticker', sort=True):
        raw = rows.drop_duplicates('date', keep='last').set_index('date').reindex(cal)
        high = raw['high'].where(raw['high'].gt(0))
        low = raw['low'].where(raw['low'].gt(0))
        close = raw['close'].where(raw['close'].gt(0))
        vol = raw['volume'].where(close.notna()).fillna(0.0)

        ret1 = close.pct_change(1, fill_method=None)
        typ = (high + low + close) / 3.0

        # Own MA60 distance & 60-day drawdown
        c_ma60 = close.rolling(60, min_periods=25).mean()
        stock_ma60_dist = (close / c_ma60 - 1.0).clip(-0.45, 0.45)
        c_max60 = close.rolling(60, min_periods=15).max()
        stock_dd60 = (close / c_max60 - 1.0).clip(-0.50, 0.0)

        # GenAI F1: Asymmetric Upside vs Downside Beta (strictly causal 90-day rolling)
        r_up = ret1.where(mkt_up_mask)
        r_dn = ret1.where(mkt_dn_mask)
        cov_up = r_up.rolling(90, min_periods=15).cov(mkt_up_r)
        var_up = mkt_up_r.rolling(90, min_periods=15).var().replace(0.0, np.nan)
        b_up = (0.55 * (cov_up / var_up).clip(-0.5, 2.5).fillna(1.0) + 0.45 * 1.0).clip(0.1, 2.0)

        cov_dn = r_dn.rolling(90, min_periods=15).cov(mkt_dn_r)
        var_dn = mkt_dn_r.rolling(90, min_periods=15).var().replace(0.0, np.nan)
        b_dn = (0.55 * (cov_dn / var_dn).clip(-0.5, 2.5).fillna(1.0) + 0.45 * 1.0).clip(0.1, 2.0)
        b_asym = (b_dn - b_up).clip(-1.0, 1.0)

        # Financial factor beta (for 3-factor futures decoupling)
        b_fin = (0.5 * _rolling_beta(ret1, fin_ret1, 60, 25).clip(-1.0, 2.0).fillna(0.0)).clip(-0.8, 1.5)

        # GenAI F3: Trailing 20-day overhead-supply ratio (fraction of volume traded above current close)
        t_arr = typ.to_numpy(dtype=float)
        c_arr = close.to_numpy(dtype=float)
        v_arr = vol.to_numpy(dtype=float)
        n = len(cal)
        overhead = np.full(n, np.nan, dtype=float)
        for idx in range(19, n):
            ct = c_arr[idx]
            if not np.isfinite(ct):
                continue
            tv = t_arr[idx - 19 : idx + 1]
            vv = v_arr[idx - 19 : idx + 1]
            ok = np.isfinite(tv) & np.isfinite(vv) & (vv > 0.0)
            tot_v = vv[ok].sum()
            if tot_v > 0.0:
                overhead[idx] = float(vv[ok & (tv > ct)].sum() / tot_v)
            else:
                ok_p = np.isfinite(tv)
                if ok_p.any():
                    overhead[idx] = float(np.mean(tv[ok_p] > ct))

        # GenAI F2: Causal US 7-Sector Vector Alignment (zero ticker IDs, strictly per-stock!)
        align1 = np.full(n, np.nan, dtype=float)
        align5 = np.full(n, np.nan, dtype=float)
        if us_raw_r1 is not None and us_rel_r1 is not None and us_rel_r5 is not None:
            # Lag US return by 0 (already avail_date = US date + 1 <= TW 20:00!) vs stock return
            corrs = []
            for sym in us_raw_r1.columns:
                c_s = ret1.rolling(60, min_periods=25).corr(us_raw_r1[sym]).clip(-0.5, 0.8).fillna(0.0)
                corrs.append(c_s.to_numpy(dtype=float))
            c_mat_s = np.column_stack(corrs)  # (n, K)
            # Softmax weights over trailing correlations
            logits = 4.0 * c_mat_s
            logits = logits - np.max(logits, axis=1, keepdims=True)
            ex = np.exp(logits)
            w_sec = ex / np.sum(ex, axis=1, keepdims=True)
            r1_m = np.nan_to_num(us_rel_r1.to_numpy(dtype=float), nan=0.0)
            r5_m = np.nan_to_num(us_rel_r5.to_numpy(dtype=float), nan=0.0)
            has_r1 = np.isfinite(us_rel_r1.to_numpy(dtype=float)).any(axis=1)
            has_r5 = np.isfinite(us_rel_r5.to_numpy(dtype=float)).any(axis=1)
            a1 = np.sum(w_sec * r1_m, axis=1)
            a5 = np.sum(w_sec * r5_m, axis=1)
            align1 = np.where(has_r1, np.clip(a1, -0.10, 0.10), np.nan)
            align5 = np.where(has_r5, np.clip(a5, -0.20, 0.20), np.nan)

        parts.append(
            pd.DataFrame(
                dict(
                    date=cal,
                    ticker=ticker,
                    f_beta_up=b_up.to_numpy(dtype=float),
                    f_beta_dn=b_dn.to_numpy(dtype=float),
                    f_beta_asym=b_asym.to_numpy(dtype=float),
                    f_beta_fin=b_fin.to_numpy(dtype=float),
                    f_overhead_supply_20=overhead,
                    f_us_sector_align_1d=align1,
                    f_us_sector_align_5d=align5,
                    f_stock_ma60_dist=stock_ma60_dist.to_numpy(dtype=float),
                    f_stock_dd60=stock_dd60.to_numpy(dtype=float),
                )
            )
        )

    v4_stock = pd.concat(parts, ignore_index=True)
    frame = frame.merge(v4_stock, on=['date', 'ticker'], how='left', validate='one_to_one')

    # GenAI F3 interaction: overhead trapped supply x T-1 foreign institutional selling
    if 'f_inst_foreign_5d' in frame.columns:
        sell_press = (-frame['f_inst_foreign_5d']).clip(lower=0.0, upper=3.0).fillna(0.0)
        frame['f_chip_fragility'] = (frame['f_overhead_supply_20'].fillna(0.5) * sell_press).where(
            frame['f_overhead_supply_20'].notna()
        )
    else:
        frame['f_chip_fragility'] = np.nan

    return frame.replace([np.inf, -np.inf], np.nan)


def prefix_audit_v4(
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    evening=None,
    futures_struct=None,
    tf_futures=None,
    slow_market=None,
    slow_stock=None,
    us_sectors=None,
    cutoffs=(),
) -> dict:
    """Verify strict causal prefix invariance across ALL V4 feature columns."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    full = add_v4_features(
        prices,
        cal,
        evening=evening,
        futures_struct=futures_struct,
        tf_futures=tf_futures,
        slow_market=slow_market,
        slow_stock=slow_stock,
        us_sectors=us_sectors,
    ).set_index(['date', 'ticker']).sort_index()
    fcols = [c for c in full.columns if c.startswith('f_')]
    total_cells = 0

    def _cut(df, stop_ts):
        if df is None:
            return None
        return df.loc[pd.to_datetime(df['date']) <= stop_ts].copy()

    for stop in cutoffs:
        stop_ts = pd.Timestamp(stop)
        pref = add_v4_features(
            _cut(prices, stop_ts),
            cal[cal <= stop_ts],
            evening=_cut(evening, stop_ts),
            futures_struct=_cut(futures_struct, stop_ts),
            tf_futures=_cut(tf_futures, stop_ts),
            slow_market=_cut(slow_market, stop_ts),
            slow_stock=_cut(slow_stock, stop_ts),
            us_sectors=_cut(us_sectors, stop_ts),
        ).set_index(['date', 'ticker']).sort_index()
        ref = full.loc[full.index.get_level_values('date') <= stop_ts]
        if not ref.index.equals(pref.index):
            return dict(passed=False, reason='index_mismatch', cutoff=str(stop_ts.date()), compared_cells=total_cells)
        a = ref[fcols].to_numpy(dtype=float)
        b = pref[fcols].to_numpy(dtype=float)
        ok = np.isclose(a, b, atol=1e-12, rtol=1e-10, equal_nan=True)
        total_cells += int(ok.size)
        if not bool(ok.all()):
            bad_cols = [fcols[j] for j in range(len(fcols)) if not bool(ok[:, j].all())]
            return dict(passed=False, reason='value_mismatch', bad_cols=bad_cols[:10], cutoff=str(stop_ts.date()), compared_cells=total_cells)
    return dict(passed=True, compared_cells=total_cells, feature_count=len(fcols), cutoffs=[str(pd.Timestamp(c).date()) for c in cutoffs])


# ---------------------------------------------------------------------------
# Full Statutory Corporate-Action Hurdle (息 + 權 + 權息)
# ---------------------------------------------------------------------------

def historical_statutory_actions(paths: list[Path]) -> tuple[pd.DataFrame, dict]:
    """Extract full TWSE statutory opening auction drops (cash + stock dividends)."""
    import json

    rows = []
    cov_start, cov_end = None, None
    for path in paths:
        doc = json.loads(path.read_bytes())
        fields = doc.get('fields', [])
        if '資料日期' not in fields or '股票代號' not in fields or '開盤競價基準' not in fields or '除權息前收盤價' not in fields:
            continue
        i_dt = fields.index('資料日期')
        i_tk = fields.index('股票代號')
        i_prev = fields.index('除權息前收盤價')
        i_base = fields.index('開盤競價基準')
        i_kind = fields.index('權/息') if '權/息' in fields else None
        i_val = fields.index('權值+息值') if '權值+息值' in fields else None
        for rec in doc.get('data', []):
            raw_dt = str(rec[i_dt]).strip()
            parts = raw_dt.replace('年', '-').replace('月', '-').replace('日', '').split('-')
            if len(parts) != 3:
                continue
            try:
                y = int(parts[0]) + 1911
                ex_dt = pd.Timestamp(year=y, month=int(parts[1]), day=int(parts[2]))
                prev_c = float(str(rec[i_prev]).replace(',', ''))
                open_base = float(str(rec[i_base]).replace(',', ''))
            except (ValueError, TypeError):
                continue
            if not (np.isfinite(prev_c) and prev_c > 0 and np.isfinite(open_base) and open_base > 0):
                continue
            kind = str(rec[i_kind]).strip() if i_kind is not None else ''
            val = float(str(rec[i_val]).replace(',', '')) if i_val is not None else np.nan
            # Statutory hurdle fraction: open >= prev_close * (open_base / prev_close) => drop = 1 - open_base/prev_close
            drop_ratio = max(0.0, 1.0 - open_base / prev_c)
            rows.append(
                dict(
                    ex_date=ex_dt,
                    ticker=str(rec[i_tk]).strip(),
                    kind=kind,
                    prev_close=prev_c,
                    open_base=open_base,
                    drop_ratio=drop_ratio,
                    cash_or_val=val,
                )
            )
            cov_start = ex_dt if cov_start is None else min(cov_start, ex_dt)
            cov_end = ex_dt if cov_end is None else max(cov_end, ex_dt)
    df = pd.DataFrame(rows).drop_duplicates(['ex_date', 'ticker'], keep='last') if rows else pd.DataFrame()
    return df, dict(start=cov_start, end=cov_end, count=len(df))


def build_statutory_hurdle_map(held_df: pd.DataFrame, actions_df: pd.DataFrame, horizons=(1, 5, 10)) -> dict:
    """Compute cumulative statutory hurdle drop for (anchor_date, ticker, horizon) slots."""
    if actions_df.empty:
        return {}
    by_tk = {tk: sub.sort_values('ex_date') for tk, sub in actions_df.groupby('ticker')}
    hurdle_map = {}
    for h in horizons:
        sub_h = held_df.loc[held_df['horizon'].eq(h), ['date', 'ticker', 'target_date']].drop_duplicates(['date', 'ticker'])
        for d, tk, td in zip(sub_h['date'], sub_h['ticker'], sub_h['target_date'], strict=True):
            if tk not in by_tk or pd.isna(td):
                continue
            ev = by_tk[tk]
            hit = ev.loc[(ev['ex_date'] > d) & (ev['ex_date'] <= td)]
            if not hit.empty:
                # Multiplicative compounding of statutory opening reference drops
                retained = float(np.prod(1.0 - hit['drop_ratio'].to_numpy(dtype=float)))
                drop = max(0.0, 1.0 - retained)
                if drop > 1e-6:
                    hurdle_map[(d, tk, h)] = drop
    return hurdle_map


# ---------------------------------------------------------------------------
# Diverse Architecture Wrappers (LightGBM, CatBoost, Residual MLP, Spline GAM)
# ---------------------------------------------------------------------------

class _BaggedResidualMLP:
    """3-seed bagged shallow MLP predicting nonlinear correction atop linear Ridge."""

    def __init__(self, base_ridge, mlps: list, blend_w: float = 0.5):
        self.base_ridge = base_ridge
        self.mlps = mlps
        self.blend_w = blend_w

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, sw: np.ndarray, alpha_lin: float, seeds=(42, 137, 271)):
        base = _fit_huber_or_ridge(x, y, sw, alpha_lin)
        resid = np.clip(y - base.predict(x), -4.0, 4.0)
        mlps = []
        for s in seeds:
            m = MLPRegressor(
                hidden_layer_sizes=(32, 16),
                activation='tanh',
                alpha=8.0,
                batch_size=min(128, max(32, len(x) // 12)),
                learning_rate_init=0.005,
                max_iter=120,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=12,
                random_state=s,
            )
            m.fit(x, resid)
            mlps.append(m)
        return cls(base, mlps, blend_w=0.6)

    def predict(self, x: np.ndarray) -> np.ndarray:
        lin = self.base_ridge.predict(x)
        nl = np.mean([m.predict(x) for m in self.mlps], axis=0)
        return lin + self.blend_w * np.clip(nl, -2.5, 2.5)


class _SplineGAM:
    """Smooth nonlinear Generalized Additive Model via B-Splines + Ridge."""

    def __init__(self, spline, ridge):
        self.spline = spline
        self.ridge = ridge

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, sw: np.ndarray, alpha: float):
        sp = SplineTransformer(n_knots=4, degree=2, include_bias=False, extrapolation='constant')
        xz = sp.fit_transform(np.clip(x, -4.5, 4.5))
        rg = Ridge(alpha=alpha * 3.5).fit(xz, y, sample_weight=sw)
        return cls(sp, rg)

    def predict(self, x: np.ndarray) -> np.ndarray:
        xz = self.spline.transform(np.clip(x, -4.5, 4.5))
        return self.ridge.predict(xz)


class _DecoupledLGBM:
    """Heavily regularized shallow LightGBM blended with linear backbone for small panels."""

    def __init__(self, base_lin, lgb_model, nl_weight: float = 0.65):
        self.base_lin = base_lin
        self.lgb_model = lgb_model
        self.nl_weight = nl_weight

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, sw: np.ndarray, alpha_lin: float, *, max_depth: int = 3, n_estimators: int = 100):
        import lightgbm as lgb

        base = _fit_huber_or_ridge(x, y, sw, alpha_lin)
        model = lgb.LGBMRegressor(
            objective='huber',
            alpha=1.5,
            n_estimators=n_estimators,
            learning_rate=0.03,
            max_depth=max_depth,
            num_leaves=min(7, 2 ** max_depth - 1),
            min_child_samples=max(35, len(x) // 80),
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_alpha=2.5,
            reg_lambda=15.0,
            random_state=SEED,
            n_jobs=1,
            verbose=-1,
        )
        model.fit(x, y, sample_weight=sw)
        return cls(base, model, nl_weight=0.65)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (1.0 - self.nl_weight) * self.base_lin.predict(x) + self.nl_weight * self.lgb_model.predict(x)


class _DecoupledCatBoost:
    """Oblivious-tree CatBoostRegressor blended with linear backbone for zero-shot transfer."""

    def __init__(self, base_lin, cb_model, nl_weight: float = 0.70):
        self.base_lin = base_lin
        self.cb_model = cb_model
        self.nl_weight = nl_weight

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, sw: np.ndarray, alpha_lin: float, *, depth: int = 4, iterations: int = 160):
        from catboost import CatBoostRegressor

        base = _fit_huber_or_ridge(x, y, sw, alpha_lin)
        model = CatBoostRegressor(
            loss_function='RMSE',
            iterations=iterations,
            learning_rate=0.035,
            depth=depth,
            l2_leaf_reg=18.0,
            random_strength=1.5,
            subsample=0.8,
            random_seed=SEED,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
        )
        model.fit(x, y, sample_weight=sw)
        return cls(base, model, nl_weight=0.70)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (1.0 - self.nl_weight) * self.base_lin.predict(x) + self.nl_weight * self.cb_model.predict(x)


# ---------------------------------------------------------------------------
# V4 Strategy Config & Unified Fit/Predict Engine (Strictly Fixed-10 Fitted)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class V4StrategyConfig:
    name: str
    family: str  # phys_floor | lgbm | catboost | mlp | spline_gam | regime_long | cb_multiquantile | genai_cdin
    use_tf_futures: bool = True
    use_slow_macro: bool = True
    use_genai_features: bool = False
    use_downside_regime: bool = True
    formulation: str = 'ordered_three_class'  # ordered_three_class | student_t_hurdle | cb_multiquantile
    gamma_floor: float = 0.35
    use_expanding_prior: bool = False
    use_uniqueness_weights: bool = False
    use_asymmetric_beta: bool = False
    use_two_regime_moe: bool = False
    training_days: int = 756
    calibration_days: int = 126
    min_feature_days: int = 63


def build_v4_strategy_catalog() -> dict[str, V4StrategyConfig]:
    """Return the 8 diverse next-generation strategies (S1-S8)."""
    return {
        'S1_3Factor_PhysFloor': V4StrategyConfig(
            name='S1_3Factor_PhysFloor',
            family='phys_floor',
            use_tf_futures=True,
            use_slow_macro=True,
            use_genai_features=True,
            use_downside_regime=True,
            formulation='ordered_three_class',
            gamma_floor=0.35,
        ),
        'S2_Decoupled_LightGBM': V4StrategyConfig(
            name='S2_Decoupled_LightGBM',
            family='lgbm',
            use_tf_futures=True,
            use_slow_macro=True,
            use_genai_features=True,
            use_downside_regime=True,
            formulation='ordered_three_class',
            gamma_floor=0.35,
        ),
        'S3_Decoupled_CatBoost': V4StrategyConfig(
            name='S3_Decoupled_CatBoost',
            family='catboost',
            use_tf_futures=True,
            use_slow_macro=True,
            use_genai_features=True,
            use_downside_regime=True,
            formulation='ordered_three_class',
            gamma_floor=0.35,
        ),
        'S4_Residual_MLP_Bag': V4StrategyConfig(
            name='S4_Residual_MLP_Bag',
            family='mlp',
            use_tf_futures=True,
            use_slow_macro=True,
            use_genai_features=True,
            use_downside_regime=True,
            formulation='ordered_three_class',
            gamma_floor=0.35,
        ),
        'S5_Spline_GAM_Hurdle': V4StrategyConfig(
            name='S5_Spline_GAM_Hurdle',
            family='spline_gam',
            use_tf_futures=True,
            use_slow_macro=True,
            use_genai_features=True,
            use_downside_regime=True,
            formulation='ordered_three_class',
            gamma_floor=0.35,
        ),
        'S6_Regime_LongPrior_Uniq': V4StrategyConfig(
            name='S6_Regime_LongPrior_Uniq',
            family='regime_long',
            use_tf_futures=True,
            use_slow_macro=True,
            use_genai_features=True,
            use_downside_regime=True,
            formulation='ordered_three_class',
            gamma_floor=0.35,
            use_expanding_prior=True,
            use_uniqueness_weights=True,
            training_days=1260,
        ),
        'S7_CatBoost_MultiQuantile': V4StrategyConfig(
            name='S7_CatBoost_MultiQuantile',
            family='cb_multiquantile',
            use_tf_futures=True,
            use_slow_macro=True,
            use_genai_features=True,
            use_downside_regime=True,
            formulation='cb_multiquantile',
            gamma_floor=0.45,
            use_expanding_prior=True,
            use_uniqueness_weights=True,
        ),
        'S8_GenAI_CDIN_AsymRegime': V4StrategyConfig(
            name='S8_GenAI_CDIN_AsymRegime',
            family='genai_cdin',
            use_tf_futures=True,
            use_slow_macro=True,
            use_genai_features=True,
            use_downside_regime=True,
            formulation='ordered_three_class',
            gamma_floor=0.35,
            use_expanding_prior=True,
            use_uniqueness_weights=True,
            use_asymmetric_beta=True,
            use_two_regime_moe=True,
        ),
    }


@dataclass
class _V4HorizonFit:
    horizon: int
    config: V4StrategyConfig
    prior: float
    long_prior: float
    long_climatology_mu: float
    # Layer 1 (market / tech-fin sector / non-tech residual)
    mkt_scaler: _Scaler | None = None
    mkt_model: object = None
    mkt_stress_model: object = None  # For S8 two-regime MoE
    sec_model: object = None
    mkt_target_scale: float = 1.0
    sec_target_scale: float = 1.0
    mkt_sigma: float = 0.01
    sec_sigma: float = 0.005
    mkt_vol_med: float = 0.01
    stress_gate_mid: float = 1.2
    # Layer 2 (stock residual)
    stock_scaler: _Scaler | None = None
    stock_model: object = None
    stock_stress_model: object = None  # For S8 two-regime MoE
    scale_scaler: _Scaler | None = None
    stock_scale_model: object = None
    stock_sigma: float = 1.0
    # MultiQuantile CatBoost
    quantiles: np.ndarray | None = None
    mq_model: object = None
    # Hurdle, shape & regime stress parameters
    gamma_up: float = 0.5
    gamma_dn: float = 0.5
    scale_mult: float = 1.0
    nu: float = 7.0
    downside_kappa: float = 0.0
    stress_vol_boost: float = 0.0
    bear_prior_damp: float = 0.0
    temperature: float = 1.0
    climatology_w: float = 0.0
    threshold: float = 0.5
    cal_brier: float = np.nan


@dataclass
class V4Suite:
    config: V4StrategyConfig
    horizons: dict[int, _V4HorizonFit]
    calendar: pd.DatetimeIndex


def _v4_market_cols(cfg: V4StrategyConfig, horizon: int) -> tuple[str, ...]:
    cols = list(MARKET_BASE_COLS) + list(EVENING_MARKET_COLS) + list(FUTURES_STRUCT_COLS)
    if cfg.use_tf_futures:
        cols.extend(TF_FUTURES_COLS)
    if cfg.use_slow_macro and (horizon > 1 or cfg.family in ('lgbm', 'catboost', 'genai_cdin', 'regime_long', 'cb_multiquantile')):
        cols.extend(SLOW_MARKET_COLS)
    if cfg.use_downside_regime:
        cols.extend(DOWNSIDE_MARKET_COLS)
        cols.extend(REGIME_EXTRA_MARKET_COLS)
    return tuple(dict.fromkeys(cols))


def _v4_stock_cols(cfg: V4StrategyConfig, horizon: int) -> tuple[str, ...]:
    cols = list(STOCK_CROSS_SECTIONAL_COLS) + list(MICRO_PLUS_COLS) + list(HETERO_STOCK_COLS)
    if cfg.use_slow_macro:
        cols.extend(SLOW_STOCK_COLS)
    if cfg.use_genai_features:
        cols.extend(GENAI_STOCK_COLS)
    return tuple(dict.fromkeys(cols))


def _split_fixed_ten_v4(frame: pd.DataFrame, calendar: pd.DatetimeIndex, test_start: pd.Timestamp, horizon: int, cfg: V4StrategyConfig):
    cal = pd.DatetimeIndex(calendar)
    pos = cal.get_loc(pd.Timestamp(test_start))
    core = fixed_rows(frame).copy()
    core['actual_return'] = core[f'return_{horizon}']
    core['target_date'] = core[f'target_date_{horizon}']
    core['label_available_at'] = core[f'label_available_at_{horizon}']

    def window_before(boundary_idx: int, count: int, allow_shorter: bool = False):
        stop = boundary_idx - horizon
        start = max(0, stop - count) if allow_shorter else (stop - count)
        if start < 0 or stop <= start:
            raise ValueError('Insufficient history for purged V4 split')
        days = cal[start:stop]
        ok = core['date'].isin(days) & mature_before(core, cal[boundary_idx])
        part = core.loc[ok].copy()
        if set(part['ticker']) != set(TRAINING_TICKERS):
            raise ValueError('Missing mature fixed-ten stocks in V4 split')
        return start, part

    cal_start, calibration = window_before(pos, cfg.calibration_days)
    _, train = window_before(cal_start, cfg.training_days, allow_shorter=True)
    # Expanding full bull+bear mature history prior to cal_start (for long-horizon drift de-biasing)
    long_ok = core['date'].lt(cal[cal_start]) & mature_before(core, cal[cal_start])
    long_hist = core.loc[long_ok].copy()
    return train, calibration, long_hist


def _compute_v4_weights(df: pd.DataFrame, calendar: pd.DatetimeIndex, horizon: int, cfg: V4StrategyConfig) -> np.ndarray:
    if cfg.use_uniqueness_weights:
        u = np.asarray(uniqueness(df[['date', 'ticker', 'target_date']], calendar), dtype=float)
        # Blend uniqueness with gentle time-decay (half-life 756d for long horizons, 504d for short)
        pos_map = pd.Series(np.arange(len(calendar), dtype=float), index=calendar)
        age = float(pos_map.reindex(df['date']).max()) - pos_map.reindex(df['date']).to_numpy(dtype=float)
        hl = 504.0 if horizon == 1 else 1008.0
        decay = np.power(0.5, np.maximum(age, 0.0) / hl)
        w = u * decay
        # Mildly boost bear-regime observations so bull windows do not overwhelm long-horizon models
        if horizon >= 5 and 'f_mkt_stress_index' in df.columns:
            st = df['f_mkt_stress_index'].fillna(0.0).clip(0.0, 3.0).to_numpy(dtype=float)
            w = w * (1.0 + 0.35 * st)
        return w / max(float(np.mean(w)), 1e-8)
    dummy_sc = StructuralConfig(weighting='neff_decay')
    return _sample_weights(df, calendar, dummy_sc)


def _v4_raw_moments(fit: _V4HorizonFit, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    h = fit.horizon
    cfg = fit.config
    sigma0 = horizon_vol_scale(rows, h)
    beta_col = 'f_beta_overnight_stab' if h == 1 else 'f_beta_shrunk'
    beta_m = rows.get(beta_col, pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    beta_s = rows.get('f_beta_sector', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)
    stress = rows.get('f_mkt_stress_index', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 4.0).to_numpy(dtype=float)

    if fit.mkt_scaler is not None and fit.mkt_model is not None:
        xm = fit.mkt_scaler.transform(rows)
        mu_m = fit.mkt_model.predict(xm) * fit.mkt_target_scale
        if cfg.use_two_regime_moe and fit.mkt_stress_model is not None:
            g_stress = expit(1.8 * (stress - fit.stress_gate_mid))
            mu_m_st = fit.mkt_stress_model.predict(xm) * fit.mkt_target_scale
            mu_m = (1.0 - g_stress) * mu_m + g_stress * mu_m_st
        mu_s = (fit.sec_model.predict(xm) * fit.sec_target_scale) if fit.sec_model is not None else np.zeros(len(rows))
    else:
        mu_m = np.zeros(len(rows))
        mu_s = np.zeros(len(rows))

    mkt_vol_now = rows.get('f_market_vol_20', pd.Series(fit.mkt_vol_med, index=rows.index)).fillna(fit.mkt_vol_med).to_numpy(dtype=float)
    vol_ratio = np.clip(mkt_vol_now / max(fit.mkt_vol_med, 1e-4), 0.55, 2.2)
    sig_m = fit.mkt_sigma * vol_ratio
    sig_s = fit.sec_sigma * vol_ratio

    if cfg.use_downside_regime:
        if fit.downside_kappa > 0.0:
            mu_m = mu_m - fit.downside_kappa * stress * (0.40 * fit.mkt_sigma)
        if fit.stress_vol_boost > 0.0:
            sig_m = sig_m * (1.0 + fit.stress_vol_boost * stress * 0.25)

    # GenAI F1: Asymmetric Upside/Downside Beta Transmission
    if cfg.use_asymmetric_beta:
        b_up = rows.get('f_beta_up', pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.1, 2.0).to_numpy(dtype=float)
        b_dn = rows.get('f_beta_dn', pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.1, 2.0).to_numpy(dtype=float)
        beta_eff = np.where(mu_m >= 0.0, 0.5 * beta_m + 0.5 * b_up, 0.5 * beta_m + 0.5 * b_dn)
    else:
        beta_eff = beta_m

    if fit.stock_scaler is not None and fit.stock_model is not None:
        xs = fit.stock_scaler.transform(rows)
        mu_z = fit.stock_model.predict(xs)
        if cfg.use_two_regime_moe and fit.stock_stress_model is not None:
            g_stress = expit(1.8 * (stress - fit.stress_gate_mid))
            mu_z = (1.0 - g_stress) * mu_z + g_stress * fit.stock_stress_model.predict(xs)
        if fit.stock_scale_model is not None and fit.scale_scaler is not None:
            xscale = fit.scale_scaler.transform(rows)
            log_v = np.clip(fit.stock_scale_model.predict(xscale), -1.4, 1.4)
            sig_z = fit.stock_sigma * np.exp(0.5 * log_v)
        else:
            sig_z = np.full(len(rows), fit.stock_sigma)
    else:
        mu_z = np.zeros(len(rows))
        sig_z = np.full(len(rows), fit.stock_sigma)

    mu = beta_eff * mu_m + beta_s * mu_s + sigma0 * mu_z
    sig_e = sigma0 * sig_z
    sig = np.sqrt((beta_eff * sig_m) ** 2 + (beta_s * sig_s) ** 2 + sig_e ** 2)
    return mu, np.maximum(sig, 1e-4)


def _v4_calibrated_prob(fit: _V4HorizonFit, rows: pd.DataFrame, hurdle_extra: np.ndarray) -> np.ndarray:
    tick = rows.get('f_tick_pct', pd.Series(0.002, index=rows.index)).fillna(0.002).to_numpy(dtype=float)
    hurdle = hurdle_extra + fit.gamma_up * tick
    stress = rows.get('f_mkt_stress_index', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 4.0).to_numpy(dtype=float)

    if fit.config.formulation == 'cb_multiquantile' and fit.mq_model is not None and fit.stock_scaler is not None:
        sigma0 = horizon_vol_scale(rows, fit.horizon)
        xs = fit.stock_scaler.transform(rows)
        q_z = np.sort(np.asarray(fit.mq_model.predict(xs), dtype=float), axis=1)
        beta_col = 'f_beta_overnight_stab' if fit.horizon == 1 else 'f_beta_shrunk'
        bm = rows.get(beta_col, pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
        bs = rows.get('f_beta_sector', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)
        if fit.mkt_scaler is not None and fit.mkt_model is not None:
            xm = fit.mkt_scaler.transform(rows)
            mu_m = fit.mkt_model.predict(xm) * fit.mkt_target_scale
            mu_s = (fit.sec_model.predict(xm) * fit.sec_target_scale) if fit.sec_model is not None else np.zeros(len(rows))
            if fit.downside_kappa > 0.0:
                mu_m = mu_m - fit.downside_kappa * stress * (0.40 * fit.mkt_sigma)
            shift = bm * mu_m + bs * mu_s
        else:
            shift = np.zeros(len(rows))
        q_ret = shift[:, None] + q_z * sigma0[:, None]
        p_raw = np.array([1.0 - np.interp(h_i, q_i, fit.quantiles, left=0.02, right=0.98) for h_i, q_i in zip(hurdle, q_ret, strict=True)])
        p_raw = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
        p_temp = expit(logit(p_raw) / fit.temperature)
        # Regime-damped long-history prior (prevents bull bias in bear stress!)
        eff_prior = fit.long_prior if fit.config.use_expanding_prior else fit.prior
        if fit.bear_prior_damp > 0.0:
            eff_prior = np.clip(eff_prior - fit.bear_prior_damp * stress * 0.08, 0.35, 0.70)
        return np.clip((1.0 - fit.climatology_w) * p_temp + fit.climatology_w * eff_prior, 1e-6, 1.0 - 1e-6)

    mu_raw, sig = _v4_raw_moments(fit, rows)
    clim_mu = fit.long_climatology_mu
    if fit.bear_prior_damp > 0.0:
        # Attenuate positive bull climatology drift during elevated market stress!
        damp_factor = np.clip(1.0 - fit.bear_prior_damp * stress * 0.45, -0.5, 1.0)
        clim_mu_eff = clim_mu * damp_factor
    else:
        clim_mu_eff = clim_mu
    mu = (1.0 - fit.climatology_w) * mu_raw + fit.climatology_w * clim_mu_eff
    return _student_t_up_prob(mu, sig, hurdle, fit.scale_mult * fit.temperature, fit.nu, 1.0)


def _fit_one_v4_horizon(
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    long_hist: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    horizon: int,
    cfg: V4StrategyConfig,
) -> _V4HorizonFit:
    y_train = train['actual_return'].gt(0.0).to_numpy(dtype=float)
    sw = _compute_v4_weights(train, calendar, horizon, cfg)
    prior = float((np.dot(sw, y_train) + 1.0) / (sw.sum() + 2.0))

    r_tr = train['actual_return'].to_numpy(dtype=float)
    if cfg.use_expanding_prior and len(long_hist) >= 200:
        r_long = long_hist['actual_return'].to_numpy(dtype=float)
        long_prior = float(np.mean(r_long > 0.0))
        # Winsorized expanding bull+bear mean drift
        long_clim_mu = float(np.mean(np.clip(r_long, -0.25, 0.25)))
    else:
        long_prior = prior
        long_clim_mu = float(np.average(r_tr, weights=sw))

    fit = _V4HorizonFit(
        horizon=horizon,
        config=cfg,
        prior=prior,
        long_prior=long_prior,
        long_climatology_mu=long_clim_mu,
    )

    y_cal = calibration['actual_return'].gt(0.0).to_numpy(dtype=float)
    tick_cal = calibration['f_tick_pct'].fillna(0.002).to_numpy(dtype=float)
    c_cal = np.zeros(len(calibration), dtype=float)

    # --- Layer 1: Day-level Fixed-10 Market & Sector Models ---
    neff_scale = float(horizon)
    mkt_cols = _eligible_cols(train, _v4_market_cols(cfg, horizon), cfg.min_feature_days)
    day_df = train.drop_duplicates('date').sort_values('date').copy()
    mkt_targets = train.assign(_r=r_tr).groupby('date')['_r'].mean().reindex(day_df['date']).to_numpy(dtype=float)
    tech_t = train.loc[train['ticker'].isin(FIXED_TECH)].assign(_r=r_tr[train['ticker'].isin(FIXED_TECH)]).groupby('date')['_r'].mean()
    fin_t = train.loc[train['ticker'].isin(FIXED_FIN)].assign(_r=r_tr[train['ticker'].isin(FIXED_FIN)]).groupby('date')['_r'].mean()
    sec_targets = (tech_t - fin_t).reindex(day_df['date']).fillna(0.0).to_numpy(dtype=float)
    day_w = _compute_v4_weights(day_df, calendar, horizon, cfg)

    mkt_vol_med = float(np.nanmedian(day_df['f_market_vol_20'].to_numpy(dtype=float)))
    fit.mkt_vol_med = mkt_vol_med if np.isfinite(mkt_vol_med) and mkt_vol_med > 1e-4 else 0.01

    if mkt_cols:
        m_scaler = _Scaler.fit(day_df, mkt_cols)
        xm = m_scaler.transform(day_df)
        alpha_m = max(20.0, 30.0 * neff_scale * max(1.0, len(mkt_cols) / 8.0))
        m_scale = max(float(np.sqrt(np.average(mkt_targets ** 2, weights=day_w))), 0.002)
        s_scale = max(float(np.sqrt(np.average(sec_targets ** 2, weights=day_w))), 0.001)
        fit.mkt_target_scale = m_scale
        fit.sec_target_scale = s_scale
        y_m_std = np.clip(mkt_targets / m_scale, -5.0, 5.0)
        y_s_std = np.clip(sec_targets / s_scale, -5.0, 5.0)

        if cfg.family == 'spline_gam':
            mkt_model = _SplineGAM.fit(xm, y_m_std, day_w, alpha_m)
        elif cfg.family == 'catboost':
            mkt_model = _DecoupledCatBoost.fit(xm, y_m_std, day_w, alpha_m, depth=3, iterations=100)
        elif cfg.family == 'lgbm':
            mkt_model = _DecoupledLGBM.fit(xm, y_m_std, day_w, alpha_m, max_depth=2, n_estimators=80)
        else:
            mkt_model = _fit_huber_or_ridge(xm, y_m_std, day_w, alpha_m)

        if cfg.use_two_regime_moe:
            # S8 Bear-Stress specialist Layer-1 model weighted toward elevated stress days
            st_d = day_df.get('f_mkt_stress_index', pd.Series(0.0, index=day_df.index)).fillna(0.0).to_numpy(dtype=float)
            fit.stress_gate_mid = float(np.nanpercentile(st_d, 70)) if np.isfinite(st_d).any() else 1.2
            w_st = day_w * (0.25 + 2.5 * expit(1.8 * (st_d - fit.stress_gate_mid)))
            fit.mkt_stress_model = _fit_huber_or_ridge(xm, y_m_std, w_st, alpha_m * 1.4)

        sec_model = Ridge(alpha=alpha_m * 1.5, fit_intercept=False).fit(xm, y_s_std, sample_weight=day_w)
        fit.mkt_scaler = m_scaler
        fit.mkt_model = mkt_model
        fit.sec_model = sec_model
        res_m = mkt_targets - mkt_model.predict(xm) * m_scale
        res_s = sec_targets - sec_model.predict(xm) * s_scale
        fit.mkt_sigma = max(float(np.sqrt(np.average(res_m ** 2, weights=day_w))), 0.002 * math.sqrt(horizon))
        fit.sec_sigma = max(float(np.sqrt(np.average(res_s ** 2, weights=day_w))), 0.001 * math.sqrt(horizon))

    # --- Layer 2: Cross-Sectional Pure Residual Target ---
    day_m_map = pd.Series(mkt_targets, index=day_df['date'])
    day_s_map = pd.Series(sec_targets, index=day_df['date'])
    beta_col = 'f_beta_overnight_stab' if horizon == 1 else 'f_beta_shrunk'
    bm = train[beta_col].fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    bs = train['f_beta_sector'].fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)
    m_tr_vec = train['date'].map(day_m_map).to_numpy(dtype=float)
    if cfg.use_asymmetric_beta:
        b_up_t = train['f_beta_up'].fillna(1.0).clip(0.1, 2.0).to_numpy(dtype=float)
        b_dn_t = train['f_beta_dn'].fillna(1.0).clip(0.1, 2.0).to_numpy(dtype=float)
        bm_eff = np.where(m_tr_vec >= 0.0, 0.5 * bm + 0.5 * b_up_t, 0.5 * bm + 0.5 * b_dn_t)
    else:
        bm_eff = bm

    resid_target = r_tr - bm_eff * m_tr_vec - bs * train['date'].map(day_s_map).to_numpy(dtype=float)
    sigma0_tr = horizon_vol_scale(train, horizon)
    z_target = np.clip(resid_target / sigma0_tr, -6.0, 6.0)
    stock_cols = _eligible_cols(train, _v4_stock_cols(cfg, horizon), cfg.min_feature_days)

    if stock_cols:
        s_scaler = _Scaler.fit(train, stock_cols)
        xs = s_scaler.transform(train)
        alpha_s = max(30.0, 45.0 * math.sqrt(neff_scale) * max(1.0, len(stock_cols) / 24.0))

        if cfg.formulation == 'cb_multiquantile':
            from catboost import CatBoostRegressor

            qs = np.array([0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90])
            q_str = ','.join(f'{q:.2f}' for q in qs)
            mq = CatBoostRegressor(
                loss_function=f'MultiQuantile:alpha={q_str}',
                iterations=160,
                learning_rate=0.04,
                depth=4,
                l2_leaf_reg=18.0,
                random_strength=1.5,
                random_seed=SEED,
                thread_count=1,
                verbose=0,
                allow_writing_files=False,
            )
            mq.fit(xs, z_target, sample_weight=sw)
            fit.stock_scaler = s_scaler
            fit.quantiles = qs
            fit.mq_model = mq
            med_pred = np.asarray(mq.predict(xs), dtype=float)[:, 3]
            res_z = z_target - med_pred
            fit.stock_sigma = max(float(np.sqrt(np.average(res_z ** 2, weights=sw))), 0.25)
        else:
            if cfg.family == 'lgbm':
                s_model = _DecoupledLGBM.fit(xs, z_target, sw, alpha_s, max_depth=3, n_estimators=110)
            elif cfg.family == 'catboost':
                s_model = _DecoupledCatBoost.fit(xs, z_target, sw, alpha_s, depth=4, iterations=160)
            elif cfg.family == 'mlp':
                s_model = _BaggedResidualMLP.fit(xs, z_target, sw, alpha_s)
            elif cfg.family == 'spline_gam':
                s_model = _SplineGAM.fit(xs, z_target, sw, alpha_s)
            else:
                s_model, _ = _mild_group_dro_fit(xs, z_target, sw, _fixed_ten_groups(train), alpha_s)

            if cfg.use_two_regime_moe:
                st_tr = train.get('f_mkt_stress_index', pd.Series(0.0, index=train.index)).fillna(0.0).to_numpy(dtype=float)
                w_st_tr = sw * (0.20 + 2.5 * expit(1.8 * (st_tr - fit.stress_gate_mid)))
                fit.stock_stress_model = _fit_huber_or_ridge(xs, z_target, w_st_tr, alpha_s * 1.3)

            fit.stock_scaler = s_scaler
            fit.stock_model = s_model
            res_z = z_target - s_model.predict(xs)
            base_sig = max(float(np.sqrt(np.average(res_z ** 2, weights=sw))), 0.25)
            fit.stock_sigma = base_sig

            # Heteroskedastic residual log-variance model
            scale_cands = stock_cols + HETERO_SCALE_EXTRA_COLS
            scale_cols = _eligible_cols(train, tuple(dict.fromkeys(scale_cands)), cfg.min_feature_days)
            sc_scaler = _Scaler.fit(train, scale_cols)
            log_r2 = np.log(np.maximum(res_z ** 2, (0.15 * base_sig) ** 2)) - math.log(base_sig ** 2)
            fit.scale_scaler = sc_scaler
            fit.stock_scale_model = Ridge(alpha=alpha_s * 5.0).fit(
                sc_scaler.transform(train), np.clip(log_r2, -3.0, 3.0), sample_weight=sw
            )

    # --- Hurdle, Shape & Regime Calibration (Strictly Fixed-10!) ---
    if cfg.formulation == 'cb_multiquantile':
        fit.gamma_up = cfg.gamma_floor
        if len(np.unique(y_cal)) == 2:
            best_dk = (np.inf, 0.0, 0.0)
            for dk in (0.0, 0.25, 0.55):
                for bd in (0.0, 0.4, 0.8):
                    fit.downside_kappa = dk
                    fit.bear_prior_damp = bd
                    p_try = _v4_calibrated_prob(fit, calibration, c_cal)
                    loss = float(np.mean((p_try - y_cal) ** 2)) + 0.0015 * (dk ** 2 + bd ** 2)
                    if loss < best_dk[0]:
                        best_dk = (loss, dk, bd)
            fit.downside_kappa, fit.bear_prior_damp = best_dk[1], best_dk[2]
            p_raw = _v4_calibrated_prob(fit, calibration, c_cal)
            odds = logit(np.clip(p_raw, 1e-6, 1.0 - 1e-6))
            def t_obj(lt):
                z = odds / math.exp(lt)
                return float(np.mean(np.logaddexp(0.0, z) - y_cal * z) + 0.02 * (lt ** 2))
            fit.temperature = float(math.exp(minimize_scalar(t_obj, bounds=(-0.6, 1.4), method='bounded').x))
            p_t = expit(odds / fit.temperature)
            anchor = fit.long_prior if cfg.use_expanding_prior else fit.prior
            fit.climatology_w = float(min((0.0, 0.15, 0.30, 0.50), key=lambda w: float(np.mean(((1.0 - w) * p_t + w * anchor - y_cal) ** 2)) + 0.0005 * w))
        fit.cal_brier = float(np.mean((_v4_calibrated_prob(fit, calibration, c_cal) - y_cal) ** 2))
        return fit

    mu_cal, sig_cal = _v4_raw_moments(fit, calibration)
    stress_cal = calibration.get('f_mkt_stress_index', pd.Series(0.0, index=calibration.index)).fillna(0.0).clip(0.0, 4.0).to_numpy(dtype=float)
    beta_m_cal = calibration.get(beta_col, pd.Series(1.0, index=calibration.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    is_up = calibration['actual_return'].gt(0.0).to_numpy()
    is_dn = calibration['actual_return'].lt(0.0).to_numpy()

    best = (np.inf, max(0.5, cfg.gamma_floor), max(0.5, cfg.gamma_floor), 1.0, 7.0, 0.0, 0.0)
    for nu in (5.0, 10.0, 100.0):
        def obj_ord(params):
            g_up, g_dn, log_s, dk, sv = params
            mu_eff = mu_cal - (beta_m_cal * dk * stress_cal * (0.40 * fit.mkt_sigma) if cfg.use_downside_regime else 0.0)
            s_eff = sig_cal * math.exp(log_s) * (1.0 + (sv * stress_cal * 0.25 if cfg.use_downside_regime else 0.0))
            h_u = c_cal + g_up * tick_cal
            h_d = c_cal - g_dn * tick_cal
            cdf_u = ndtr((h_u - mu_eff) / s_eff) if nu >= 80.0 else stdtr(nu, (h_u - mu_eff) / s_eff)
            cdf_d = ndtr((h_d - mu_eff) / s_eff) if nu >= 80.0 else stdtr(nu, (h_d - mu_eff) / s_eff)
            p_up = np.clip(1.0 - cdf_u, 1e-6, 1.0 - 1e-6)
            p_dn = np.clip(cdf_d, 1e-6, 1.0 - 1e-6)
            p_ti = np.clip(cdf_u - cdf_d, 1e-6, 1.0 - 1e-6)
            nll = -np.mean(np.where(is_up, np.log(p_up), np.where(is_dn, np.log(p_dn), np.log(p_ti))))
            reg = 0.02 * ((g_up - 0.5) ** 2 + (g_dn - 0.5) ** 2) + 0.04 * (log_s ** 2) + 0.02 * (dk ** 2) + 0.03 * (sv ** 2)
            return float(nll + reg)

        g_b = (cfg.gamma_floor, 1.25)
        dk_b = (0.0, 1.5) if cfg.use_downside_regime else (0.0, 0.0)
        sv_b = (0.0, 0.6) if cfg.use_downside_regime else (0.0, 0.0)
        res = minimize(obj_ord, [max(0.5, cfg.gamma_floor), max(0.5, cfg.gamma_floor), 0.0, 0.0, 0.0], method='L-BFGS-B', bounds=[g_b, g_b, (-0.7, 0.9), dk_b, sv_b])
        if res.fun < best[0]:
            best = (float(res.fun), float(res.x[0]), float(res.x[1]), float(math.exp(res.x[2])), nu, float(res.x[3]), float(res.x[4]))

    _, fit.gamma_up, fit.gamma_dn, fit.scale_mult, fit.nu, fit.downside_kappa, fit.stress_vol_boost = best

    # Temperature + climatology + bear-prior-damping calibration on Fixed-10 calibration
    if len(np.unique(y_cal)) == 2:
        mu_c2, sig_c2 = _v4_raw_moments(fit, calibration)
        hurdle_c = c_cal + fit.gamma_up * tick_cal
        best_cal = (np.inf, 0.0, 1.0, 0.0)
        bd_grid = (0.0, 0.5, 1.0) if (cfg.use_expanding_prior and horizon >= 5) else (0.0,)
        for w in (0.0, 0.20, 0.40, 0.60):
            for bd in bd_grid:
                damp = np.clip(1.0 - bd * stress_cal * 0.45, -0.5, 1.0) if bd > 0.0 else 1.0
                mu_w = (1.0 - w) * mu_c2 + w * (fit.long_climatology_mu * damp)
                def obj_t(lt):
                    p = _student_t_up_prob(mu_w, sig_c2, hurdle_c, fit.scale_mult * math.exp(lt), fit.nu, 1.0)
                    return float(np.mean((p - y_cal) ** 2)) + 0.005 * (lt ** 2)
                r_t = minimize_scalar(obj_t, bounds=(-0.45, 0.65), method='bounded')
                sc = float(r_t.fun) + 0.0002 * w + 0.0003 * bd
                if sc < best_cal[0]:
                    best_cal = (sc, float(w), float(math.exp(r_t.x)), float(bd))
        fit.climatology_w, fit.temperature, fit.bear_prior_damp = best_cal[1], best_cal[2], best_cal[3]

    fit.cal_brier = float(np.mean((_v4_calibrated_prob(fit, calibration, c_cal) - y_cal) ** 2))
    return fit


def fit_v4_suite(frame: pd.DataFrame, calendar: pd.DatetimeIndex, test_start: pd.Timestamp, cfg: V4StrategyConfig) -> V4Suite:
    fits = {}
    for h in HORIZONS:
        train, cal, long_hist = _split_fixed_ten_v4(frame, calendar, test_start, h, cfg)
        fits[h] = _fit_one_v4_horizon(train, cal, long_hist, calendar, h, cfg)
    return V4Suite(config=cfg, horizons=fits, calendar=pd.DatetimeIndex(calendar))


def predict_v4_suite(
    suite: V4Suite,
    rows: pd.DataFrame,
    *,
    hurdle_map: dict | None = None,
    horizons=HORIZONS,
) -> pd.DataFrame:
    h_map = hurdle_map or {}
    out = []
    for h in horizons:
        fit = suite.horizons[h]
        extra = np.array([h_map.get((d, t, h), 0.0) for d, t in zip(rows['date'], rows['ticker'], strict=True)], dtype=float)
        p = _v4_calibrated_prob(fit, rows, extra)
        p = np.clip(np.where(np.isfinite(p), p, fit.prior), 1e-6, 1.0 - 1e-6)
        ret_col = f'return_{h}'
        td_col = f'target_date_{h}'
        df_h = pd.DataFrame(
            dict(
                date=rows['date'].to_numpy(),
                ticker=rows['ticker'].to_numpy(),
                horizon=int(h),
                probability_up=p,
                threshold=float(fit.threshold),
            )
        )
        if ret_col in rows.columns:
            df_h['actual_return'] = rows[ret_col].to_numpy(dtype=float)
        if td_col in rows.columns:
            df_h['target_date'] = rows[td_col].to_numpy()
        out.append(df_h)
    return pd.concat(out, ignore_index=True)
