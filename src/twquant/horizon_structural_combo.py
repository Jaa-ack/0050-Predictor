"""Standalone combinatorial optimization framework for the 20:00 multi-horizon strategy.

Builds strictly on top of ``twquant.horizon_structural`` without modifying any
frozen strategy, production pipeline, or shared utility. Five orthogonal,
strictly causal optimization modules (A-E) can be toggled individually or in
all 32 factorial combinations, evaluated strictly on Fixed-10 development folds,
and composed into a unified per-horizon optimal strategy.

Modules:
  A (use_micro_plus):      Enhanced OHLCV closing-auction / liquidity-impact proxies.
  B (use_futures_struct):  Roll-free TAIFEX 13:30->13:45 basis, 15:00 z-score, prior night.
  C (use_slow_flow_macro): Strictly T-1 lagged institutional flow & margin + PIT US/macro.
  D (use_downside_regime): De-biased zero-intercept sector rotation + Fixed-10 downside
                           stress attenuation + non-collapsing quantile regularization.
  E (use_hetero_weak):     Two-state shock/calm interactions, R2-stabilized overnight beta,
                           shock-aware heteroskedastic scale, mild Group DRO + RFF blend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, ndtr, stdtr
from sklearn.linear_model import HuberRegressor, QuantileRegressor, Ridge
from threadpoolctl import threadpool_limits

from .features import _timestamps, point_in_time_join
from .horizon_next.validation import SEED, fixed_rows, mature_before
from .horizon_structural import (
    EVENING_MARKET_COLS,
    FIXED_FIN,
    FIXED_OTHER,
    FIXED_TECH,
    MARKET_BASE_COLS,
    STOCK_CROSS_SECTIONAL_COLS,
    StructuralConfig,
    _RFFRidge,
    _Scaler,
    _causal_ewma_prior,
    _eligible_cols,
    _fixed_ten_groups,
    _rolling_beta,
    _safe_div,
    _sample_weights,
    _student_t_up_prob,
    _time_decay_weights,
    _winsor_rms,
    add_structural_features,
    horizon_vol_scale,
)
from .opening_horizons import DECISION, HORIZONS
from .taifex_history import parse_taifex_history
from .universe import TRAINING_TICKERS


# --- Feature groups per optimization direction ---
MICRO_PLUS_COLS = (
    'f_close_pressure_rvol',
    'f_close_pressure_amihud',
    'f_wick_asym',
    'f_tug_of_war',
    'f_close_pressure_excess',
    'f_gk_vol_ratio',
    'f_overnight_ret_5',
    'f_overnight_ret_20',
    'f_gap_exhaustion',
)

FUTURES_STRUCT_COLS = (
    'f_tx_basis_1345',
    'f_te_basis_1345',
    'f_tx_reg_close_loc',
    'f_te_reg_close_loc',
    'f_prev_tx_night_ret',
    'f_prev_te_night_ret',
    'f_prev_tx_night_range',
    'f_prev_te_night_range',
    'f_evening_tx_z',
    'f_evening_te_z',
)

SLOW_MARKET_COLS = (
    'f_macro_vix',
    'f_macro_vix_chg5',
    'f_macro_term_spread',
    'f_macro_dgs10_chg5',
    'f_macro_fx_ret',
    'f_macro_fx_ret5',
    'f_us_smh_ret1',
    'f_us_smh_ret5',
    'f_us_tsm_ret1',
    'f_us_tsm_ret5',
    'f_us_spy_ret5',
    'f_us_xlf_ret5',
    'f_f10_foreign_flow_1d',
    'f_f10_foreign_flow_5d',
    'f_f10_margin_chg5',
)

SLOW_STOCK_COLS = (
    'f_inst_foreign_1d',
    'f_inst_foreign_5d',
    'f_inst_trust_5d',
    'f_inst_dealer_1d',
    'f_margin_chg5',
    'f_short_ratio',
)

DOWNSIDE_MARKET_COLS = (
    'f_mkt_vol_ratio_20_60',
    'f_mkt_drawdown_60',
    'f_mkt_breadth_ma5',
    'f_mkt_breadth_ma20',
    'f_mkt_stress_trend',
    'f_mkt_down_streak',
    'f_mkt_stress_index',
)

HETERO_STOCK_COLS = (
    'f_abs_ret_z',
    'f_log_rvol',
    'f_shock_x_close_press',
    'f_high_tick_x_close_press',
)

HETERO_SCALE_EXTRA_COLS = (
    'f_abs_ret_z',
    'f_log_rvol',
    'f_tick_to_overnight_vol',
    'f_vol_ratio_20_60',
)


@dataclass(frozen=True)
class ComboConfig:
    """Configuration toggling the 5 orthogonal optimization directions A-E."""

    use_micro_plus: bool = False        # Direction A
    use_futures_struct: bool = False    # Direction B
    use_slow_flow_macro: bool = False   # Direction C
    use_downside_regime: bool = False   # Direction D
    use_hetero_weak: bool = False       # Direction E
    formulation: str = 'ordered_three_class'  # ordered_three_class | student_t_hurdle | quantile_crps
    use_evening: bool = True
    use_tick_hurdle: bool = True
    fit_mu_shift: bool = False
    reconciliation: str = 'path_reconciled'   # independent | path_reconciled
    calibration: str = 'temp_climatology'     # raw_half | temp_climatology | causal_prior_shift
    training_days: int = 756
    calibration_days: int = 126
    min_feature_days: int = 63

    @property
    def tag(self) -> str:
        bits = []
        if self.use_micro_plus:
            bits.append('A')
        if self.use_futures_struct:
            bits.append('B')
        if self.use_slow_flow_macro:
            bits.append('C')
        if self.use_downside_regime:
            bits.append('D')
        if self.use_hetero_weak:
            bits.append('E')
        return '+'.join(bits) if bits else 'BASE'


def enumerate_factorial_configs(**base_kwargs) -> dict[str, ComboConfig]:
    """Return all 2^5 = 32 exact combinations of optimization modules A-E."""
    combos: dict[str, ComboConfig] = {}
    for bits in itertools.product((False, True), repeat=5):
        cfg = ComboConfig(
            use_micro_plus=bits[0],
            use_futures_struct=bits[1],
            use_slow_flow_macro=bits[2],
            use_downside_regime=bits[3],
            use_hetero_weak=bits[4],
            **base_kwargs,
        )
        combos[cfg.tag] = cfg
    # Sort cleanly by subset size, then alphabetically
    ordered = sorted(
        combos.items(),
        key=lambda kv: (0 if kv[0] == 'BASE' else kv[0].count('+') + 1, kv[0]),
    )
    return dict(ordered)


def best_combo_configs(*, include_evening: bool = True) -> dict[int, ComboConfig]:
    """Return the Fixed-10 dev-selected optimal single configuration per horizon.

    Derived strictly from the 2^5 factorial ablation + formulation cross-check
    on 4 mature Fixed-10 development folds (2023-12-29..2026-01-27):
    - T+1: Direction B only (roll-free TAIFEX 13:30->13:45 basis + 15:00 z-score
      + prior night session) with decoupled Student-t tick hurdle and zero shift.
    - T+5 / T+10 / T+30: Directions A+C+D+E with non-collapsing Quantile-CRPS
      (enhanced OHLCV microstructure + T-1 institutional/margin & PIT US/macro
      + de-biased sector & live quantile alpha + shock-aware heterogeneity).
    """
    t1_cfg = ComboConfig(
        use_futures_struct=True,
        formulation='student_t_hurdle',
        use_evening=include_evening,
        use_tick_hurdle=True,
        fit_mu_shift=False,
        reconciliation='path_reconciled',
        calibration='temp_climatology',
    )
    long_cfg = ComboConfig(
        use_micro_plus=True,
        use_futures_struct=False,
        use_slow_flow_macro=True,
        use_downside_regime=True,
        use_hetero_weak=True,
        formulation='quantile_crps',
        use_evening=include_evening,
        use_tick_hurdle=True,
        fit_mu_shift=False,
        reconciliation='independent',
        calibration='temp_climatology',
    )
    return {1: t1_cfg, 5: long_cfg, 10: long_cfg, 30: long_cfg}


# ---------------------------------------------------------------------------
# Causal Feature Builders for Archived Data Sources
# ---------------------------------------------------------------------------

def build_futures_structure_features(
    night_path: Path,
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build strictly causal roll-free TX/TE 13:30->13:45 basis and prior night features.

    Spot benchmarks are computed strictly from the immutable Fixed-10 universe.
    All regular-session 13:45 closes and prior night closes (05:00 TST) occur
    strictly before the 20:00 Asia/Taipei anchor decision cutoff.
    """
    cal = pd.DatetimeIndex(calendar).sort_values()
    # Strictly Fixed-10 spot benchmark
    core = prices.loc[prices['ticker'].isin(TRAINING_TICKERS)].copy()
    core['date'] = pd.to_datetime(core['date']).astype('datetime64[ns]')
    core = core.drop_duplicates(['date', 'ticker'], keep='last')
    c_mat = core.pivot(index='date', columns='ticker', values='close').reindex(index=cal, columns=TRAINING_TICKERS)
    r_mat = c_mat.pct_change(1, fill_method=None)
    f10_mkt_ret1 = r_mat.mean(axis=1).where(r_mat.notna().all(axis=1))
    f10_tech_ret1 = r_mat[list(FIXED_TECH)].mean(axis=1).where(r_mat[list(FIXED_TECH)].notna().all(axis=1))

    hist = parse_taifex_history(night_path.read_bytes())
    out = pd.DataFrame({'date': cal})

    for code, bench in (('TX', f10_mkt_ret1), ('TE', f10_tech_ret1)):
        lc = code.lower()
        sub = hist.loc[hist['contract'].eq(code)].copy()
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

        # Prior completed night session: TAIFEX labels the overnight session
        # ending at 05:00 on trade_date T with trade_date == T (strictly < 20:00 T).
        prev_n = sub.loc[
            sub['session'].eq('night')
            & sub['open'].gt(0)
            & sub['close'].gt(0)
            & sub['trade_date'].isin(cal)
            & sub['expiry'].str.fullmatch(r'[0-9]{6}', na=False)
            & sub['expiry'].ge(sub['trade_date'].dt.strftime('%Y%m'))
        ].sort_values(['trade_date', 'expiry']).drop_duplicates('trade_date').set_index('trade_date').reindex(cal)

        out[f'f_{lc}_basis_1345'] = np.clip((reg_s['ret_reg'] - bench).to_numpy(dtype=float), -0.06, 0.06)
        out[f'f_{lc}_reg_close_loc'] = reg_s['reg_close_loc'].to_numpy(dtype=float)
        out[f'f_prev_{lc}_night_ret'] = np.clip((prev_n['close'] / prev_n['open'] - 1.0).to_numpy(dtype=float), -0.10, 0.10)
        out[f'f_prev_{lc}_night_range'] = np.clip(((prev_n['high'] - prev_n['low']) / prev_n['open']).to_numpy(dtype=float), 0.0, 0.15)

    return out.replace([np.inf, -np.inf], np.nan)


def build_slow_flow_macro_features(
    inst_path: Path,
    margin_path: Path,
    events_path: Path,
    sector_path: Path,
    fx_path: Path,
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly causal PIT macro/US context and T-1 lagged institutional/margin flows.

    Returns ``(slow_market_df, slow_stock_df)``:
    - ``slow_market_df``: date-indexed PIT VIX, US 10Y-2Y, FX, and US equity/semi momentum.
    - ``slow_stock_df``: (date, ticker)-indexed institutional net buy & margin/short
      explicitly shifted by 1 trading session (T-1) to respect post-20:00 publication.
    """
    cal = pd.DatetimeIndex(calendar).sort_values()
    decision_ts = cal.tz_localize('Asia/Taipei').tz_convert('UTC') + DECISION
    daily_grid = pd.DataFrame(dict(ticker='*', date=cal, decision_ts=decision_ts))

    # 1. PIT FRED & FMP US equities from events.csv
    events = pd.read_csv(events_path, dtype={'ticker': str}, low_memory=False)
    want = ['fred_VIXCLS', 'fred_DGS10', 'fred_DGS2', 'fmp_tsm_close', 'fmp_spy_close']
    fields = events.loc[events['feature'].isin(want) & events['data_kind'].eq('historical')].copy()
    joined = point_in_time_join(daily_grid, fields)

    vix = pd.Series(joined['f_ext_fred_VIXCLS'].to_numpy(dtype=float), index=cal)
    dgs10 = pd.Series(joined['f_ext_fred_DGS10'].to_numpy(dtype=float), index=cal)
    dgs2 = pd.Series(joined['f_ext_fred_DGS2'].to_numpy(dtype=float), index=cal)
    same_v = joined['f_ext_fred_DGS10_age_days'].eq(joined['f_ext_fred_DGS2_age_days']).to_numpy()
    tsm = pd.Series(joined['f_ext_fmp_tsm_close'].to_numpy(dtype=float), index=cal)
    spy = pd.Series(joined['f_ext_fmp_spy_close'].to_numpy(dtype=float), index=cal)

    slow_mkt = pd.DataFrame({'date': cal})
    slow_mkt['f_macro_vix'] = vix.to_numpy()
    slow_mkt['f_macro_vix_chg5'] = np.clip(vix.pct_change(5, fill_method=None).to_numpy(), -0.6, 1.5)
    slow_mkt['f_macro_term_spread'] = np.where(same_v, (dgs10 - dgs2).to_numpy(), np.nan)
    slow_mkt['f_macro_dgs10_chg5'] = np.clip(dgs10.diff(5).to_numpy(), -1.5, 1.5)
    slow_mkt['f_us_tsm_ret1'] = np.clip(tsm.pct_change(1, fill_method=None).to_numpy(), -0.15, 0.15)
    slow_mkt['f_us_tsm_ret5'] = np.clip(tsm.pct_change(5, fill_method=None).to_numpy(), -0.30, 0.30)
    slow_mkt['f_us_spy_ret5'] = np.clip(spy.pct_change(5, fill_method=None).to_numpy(), -0.25, 0.25)

    # 2. PIT US sector ETFs (SMH, XLF): US close on D_us is available at D_us 22:00 UTC
    sec_raw = pd.read_csv(sector_path)
    sec_raw = sec_raw.loc[sec_raw['symbol'].isin(['SMH', 'XLF'])].copy()
    sec_raw['date'] = pd.to_datetime(sec_raw['date'])
    sec_events = pd.DataFrame(
        dict(
            ticker='*',
            feature='us_' + sec_raw['symbol'].str.lower() + '_close',
            value=pd.to_numeric(sec_raw['adj_close'], errors='coerce'),
            period_end=sec_raw['date'].dt.strftime('%Y-%m-%d'),
            published_at=sec_raw['date'].dt.strftime('%Y-%m-%d') + ' 22:00:00+00:00',
            available_at=sec_raw['date'].dt.strftime('%Y-%m-%d') + ' 22:00:00+00:00',
            version=0,
            data_kind='historical',
        )
    ).dropna(subset=['value'])
    sec_joined = point_in_time_join(daily_grid, sec_events)
    smh = pd.Series(sec_joined['f_ext_us_smh_close'].to_numpy(dtype=float), index=cal)
    xlf = pd.Series(sec_joined['f_ext_us_xlf_close'].to_numpy(dtype=float), index=cal)
    slow_mkt['f_us_smh_ret1'] = np.clip(smh.pct_change(1, fill_method=None).to_numpy(), -0.15, 0.15)
    slow_mkt['f_us_smh_ret5'] = np.clip(smh.pct_change(5, fill_method=None).to_numpy(), -0.30, 0.30)
    slow_mkt['f_us_xlf_ret5'] = np.clip(xlf.pct_change(5, fill_method=None).to_numpy(), -0.25, 0.25)

    # 3. Prior USD/TWD FX (strictly shifted by 1 session)
    raw_fx = json.loads(fx_path.read_bytes())
    fx_ser = pd.DataFrame(raw_fx).set_index('日期')['NTD_USD'].astype(float)
    fx_ser.index = pd.to_datetime(fx_ser.index, format='%Y%m%d')
    fx_aligned = fx_ser.sort_index().reindex(cal).ffill(limit=5)
    slow_mkt['f_macro_fx_ret'] = np.clip(fx_aligned.pct_change(1, fill_method=None).shift(1).to_numpy(), -0.05, 0.05)
    slow_mkt['f_macro_fx_ret5'] = np.clip(fx_aligned.pct_change(5, fill_method=None).shift(1).to_numpy(), -0.10, 0.10)

    # 4. Stock-level T-1 lagged institutional flows & margin/short balance
    p_vol = prices[['date', 'ticker', 'volume']].copy()
    p_vol['date'] = pd.to_datetime(p_vol['date']).astype('datetime64[ns]')
    p_vol = p_vol.drop_duplicates(['date', 'ticker'], keep='last')
    tickers = sorted(p_vol['ticker'].unique())
    vol_mat = p_vol.pivot(index='date', columns='ticker', values='volume').reindex(index=cal, columns=tickers)
    vol_ma20_lag1 = vol_mat.rolling(20, min_periods=10).mean().shift(1)

    inst = pd.read_csv(inst_path, dtype={'stock_id': str})
    inst['ticker'] = inst['stock_id'].str.strip().str.zfill(4)
    inst['date'] = pd.to_datetime(inst['date']).astype('datetime64[ns]')
    inst['net'] = pd.to_numeric(inst['buy'], errors='coerce').fillna(0.0) - pd.to_numeric(inst['sell'], errors='coerce').fillna(0.0)
    inst = inst.loc[inst['ticker'].isin(tickers)]

    def _bucket(name: str) -> str:
        if 'Foreign' in name:
            return 'foreign'
        if 'Trust' in name:
            return 'trust'
        return 'dealer'

    inst['bucket'] = inst['name'].astype(str).map(_bucket)
    inst_piv = inst.groupby(['date', 'ticker', 'bucket'], as_index=False)['net'].sum()

    def _flow_mat(bucket_name: str) -> pd.DataFrame:
        sub = inst_piv.loc[inst_piv['bucket'].eq(bucket_name)]
        mat = sub.pivot(index='date', columns='ticker', values='net').reindex(index=cal, columns=tickers)
        # Strictly T-1 lagged relative to anchor date T!
        return mat.shift(1)

    for_lag1 = _flow_mat('foreign')
    tru_lag1 = _flow_mat('trust')
    dlr_lag1 = _flow_mat('dealer')

    denom = vol_ma20_lag1.where(vol_ma20_lag1 > 1e3)
    f_for_1d = (for_lag1 / denom).clip(-3.0, 3.0)
    f_for_5d = (for_lag1.rolling(5, min_periods=3).sum() / (5.0 * denom)).clip(-3.0, 3.0)
    f_tru_5d = (tru_lag1.rolling(5, min_periods=3).sum() / (5.0 * denom)).clip(-3.0, 3.0)
    f_dlr_1d = (dlr_lag1 / denom).clip(-3.0, 3.0)

    margin = pd.read_csv(
        margin_path,
        usecols=['date', 'stock_id', 'MarginPurchaseTodayBalance', 'ShortSaleTodayBalance'],
        dtype={'stock_id': str},
    )
    margin['ticker'] = margin['stock_id'].str.strip().str.zfill(4)
    margin['date'] = pd.to_datetime(margin['date']).astype('datetime64[ns]')
    margin = margin.loc[margin['ticker'].isin(tickers)].drop_duplicates(['date', 'ticker'], keep='last')
    m_bal = margin.pivot(index='date', columns='ticker', values='MarginPurchaseTodayBalance').reindex(index=cal, columns=tickers).astype(float)
    s_bal = margin.pivot(index='date', columns='ticker', values='ShortSaleTodayBalance').reindex(index=cal, columns=tickers).astype(float)
    # Strictly T-1 lagged!
    m_bal_lag1 = m_bal.shift(1)
    s_bal_lag1 = s_bal.shift(1)
    m_prev5 = m_bal_lag1.shift(5)
    f_margin_chg5 = ((m_bal_lag1 - m_prev5) / (m_prev5.abs() + 50.0)).clip(-0.5, 0.5)
    f_short_ratio = (s_bal_lag1 / (m_bal_lag1.abs() + 100.0)).clip(0.0, 1.0)

    # Stack cleanly into (date, ticker) table
    parts = []
    for tk in tickers:
        df_t = pd.DataFrame(
            dict(
                date=cal,
                ticker=tk,
                f_inst_foreign_1d=f_for_1d[tk].to_numpy(),
                f_inst_foreign_5d=f_for_5d[tk].to_numpy(),
                f_inst_trust_5d=f_tru_5d[tk].to_numpy(),
                f_inst_dealer_1d=f_dlr_1d[tk].to_numpy(),
                f_margin_chg5=f_margin_chg5[tk].to_numpy(),
                f_short_ratio=f_short_ratio[tk].to_numpy(),
            )
        )
        parts.append(df_t)
    slow_stock = pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    return slow_mkt.replace([np.inf, -np.inf], np.nan), slow_stock


# ---------------------------------------------------------------------------
# Unified Causal Feature Panel Builder (Base + A, B, C, D, E)
# ---------------------------------------------------------------------------

def add_combo_features(
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    evening: pd.DataFrame | None = None,
    futures_struct: pd.DataFrame | None = None,
    slow_market: pd.DataFrame | None = None,
    slow_stock: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly causal base structural features plus all A-E optimization features.

    Every market/aggregate column uses ONLY the immutable Fixed-10 training universe.
    """
    cal = pd.DatetimeIndex(calendar).sort_values()
    frame = add_structural_features(prices, cal, evening=evening)

    # Filter prices strictly by 20:00 decision cutoff (mirroring add_structural_features)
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

    # Fixed-10 market aggregates for A (excess close pressure) & D (downside stress) & E (R2 beta)
    core = frame.loc[frame['ticker'].isin(TRAINING_TICKERS)]
    ret_mat = core.pivot(index='date', columns='ticker', values='f_return_1').reindex(index=cal, columns=TRAINING_TICKERS)
    gap_mat = core.pivot(index='date', columns='ticker', values='f_gap').reindex(index=cal, columns=TRAINING_TICKERS)
    cp_mat = core.pivot(index='date', columns='ticker', values='f_close_pressure').reindex(index=cal, columns=TRAINING_TICKERS)

    mkt_ret1 = ret_mat.mean(axis=1).where(ret_mat.notna().all(axis=1))
    mkt_gap1 = gap_mat.mean(axis=1).where(gap_mat.notna().all(axis=1))
    mkt_cp = cp_mat.mean(axis=1).where(cp_mat.notna().all(axis=1))
    mkt_breadth = ret_mat.gt(0.0).mean(axis=1).where(ret_mat.notna().all(axis=1))
    mkt_vol20 = mkt_ret1.rolling(20, min_periods=12).std()
    mkt_vol60 = mkt_ret1.rolling(60, min_periods=30).std()
    mkt_vol_ratio = np.log(mkt_vol20.clip(lower=1e-4) / mkt_vol60.clip(lower=1e-4))

    cum_idx = np.exp(np.log1p(mkt_ret1.fillna(0.0).clip(lower=-0.5, upper=0.5)).cumsum())
    mkt_dd60 = (cum_idx / cum_idx.rolling(60, min_periods=10).max() - 1.0).where(mkt_ret1.notna())
    mkt_br_ma5 = mkt_breadth.rolling(5, min_periods=3).mean()
    mkt_br_ma20 = mkt_breadth.rolling(20, min_periods=10).mean()
    mkt_ret5 = np.expm1(np.log1p(mkt_ret1.clip(lower=-0.5)).rolling(5, min_periods=3).sum())
    mkt_stress_trend = mkt_vol_ratio * np.minimum(mkt_ret5, 0.0)
    mkt_down_streak = mkt_ret1.lt(0.0).astype(float).where(mkt_ret1.notna()).ewm(halflife=5.0, adjust=False, min_periods=3).mean() - 0.5
    mkt_stress_index = (
        mkt_vol_ratio.clip(lower=0.0, upper=2.0).fillna(0.0)
        + (-mkt_dd60 / 0.05 - 0.5).clip(lower=0.0, upper=3.0).fillna(0.0)
        + (0.45 - mkt_br_ma5).clip(lower=0.0, upper=0.5).fillna(0.0) * 2.0
    ).where(mkt_vol20.notna())

    frame['f_mkt_vol_ratio_20_60'] = frame['date'].map(mkt_vol_ratio)
    frame['f_mkt_drawdown_60'] = frame['date'].map(mkt_dd60)
    frame['f_mkt_breadth_ma5'] = frame['date'].map(mkt_br_ma5)
    frame['f_mkt_breadth_ma20'] = frame['date'].map(mkt_br_ma20)
    frame['f_mkt_stress_trend'] = frame['date'].map(mkt_stress_trend)
    frame['f_mkt_down_streak'] = frame['date'].map(mkt_down_streak)
    frame['f_mkt_stress_index'] = frame['date'].map(mkt_stress_index)
    frame['f_close_pressure_excess'] = frame['f_close_pressure'] - frame['date'].map(mkt_cp)

    # Per-stock causal A (micro_plus) and E (hetero_weak) features
    extra_parts = []
    for ticker, rows in data.groupby('ticker', sort=True):
        raw = rows.drop_duplicates('date', keep='last').set_index('date').reindex(cal)
        opened = raw['open'].where(raw['open'].gt(0))
        high = raw['high'].where(raw['high'].gt(0))
        low = raw['low'].where(raw['low'].gt(0))
        close = raw['close'].where(raw['close'].gt(0))
        vol = raw['volume'].where(close.notna())

        ret1 = close.pct_change(1, fill_method=None)
        gap = opened / close.shift(1) - 1.0
        intraday = close / opened - 1.0
        vol20 = ret1.rolling(20, min_periods=12).std()
        on_vol20 = _winsor_rms(gap, 20, 10)
        intra_vol20 = _winsor_rms(intraday, 20, 10)
        on_scale = np.maximum(on_vol20.fillna(0.6 * vol20), 0.002)
        intra_scale = np.maximum(intra_vol20.fillna(0.8 * vol20), 0.002)

        # Amihud illiquidity standardized strictly against own trailing 126-day median
        dollar_vol = (close * vol).where((close * vol) > 0)
        amihud = (ret1.abs() / dollar_vol).rolling(20, min_periods=10).mean()
        amihud_med = amihud.rolling(126, min_periods=20).median().replace(0.0, np.nan)
        amihud_z = np.log((amihud / amihud_med).clip(lower=0.05, upper=20.0))

        # Garman-Klass intraday volatility ratio
        log_hl = np.log((high / low).where((high >= low) & low.gt(0)))
        log_co = np.log((close / opened).where(close.gt(0) & opened.gt(0)))
        gk_var = (0.5 * (log_hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (log_co ** 2)).clip(lower=0.0)
        gk_vol20 = np.sqrt(gk_var.rolling(20, min_periods=10).mean())
        gk_ratio = (gk_vol20 / vol20.clip(lower=1e-4)).clip(0.2, 3.0)

        on_ret5 = (gap.rolling(5, min_periods=3).sum() / (on_scale * math.sqrt(5.0))).clip(-5.0, 5.0)
        on_ret20 = (gap.rolling(20, min_periods=10).sum() / (on_scale * math.sqrt(20.0))).clip(-5.0, 5.0)
        gap_exh = (gap / on_scale).clip(-4.0, 4.0) * (intraday / intra_scale).clip(-4.0, 4.0)
        abs_ret_z = (ret1.abs() / vol20.clip(lower=1e-4)).clip(0.0, 6.0)

        # R2-stabilized overnight beta (Direction E)
        b_g_raw = _rolling_beta(gap, mkt_gap1, 60, 25)
        r_g = gap.rolling(60, min_periods=25).corr(mkt_gap1)
        r2_g = (r_g * r_g).clip(0.0, 1.0).fillna(0.0)
        w_rel = (0.25 + 0.55 * r2_g).clip(0.25, 0.80)
        b_g_stab = (w_rel * b_g_raw.fillna(0.85) + (1.0 - w_rel) * 0.85).clip(0.0, 1.8)

        extra_parts.append(
            pd.DataFrame(
                dict(
                    date=cal,
                    ticker=ticker,
                    f_amihud_z=amihud_z.to_numpy(),
                    f_gk_vol_ratio=gk_ratio.to_numpy(),
                    f_overnight_ret_5=on_ret5.to_numpy(),
                    f_overnight_ret_20=on_ret20.to_numpy(),
                    f_gap_exhaustion=gap_exh.to_numpy(),
                    f_abs_ret_z=abs_ret_z.to_numpy(),
                    f_beta_overnight_stab=b_g_stab.to_numpy(),
                )
            )
        )
    extra_df = pd.concat(extra_parts, ignore_index=True)
    frame = frame.merge(extra_df, on=['date', 'ticker'], how='left', validate='one_to_one')

    # Interactions derived cleanly from already-causal columns
    log_rvol = np.log1p(frame['f_rvol_20'].clip(lower=0.0, upper=15.0))
    frame['f_log_rvol'] = log_rvol
    frame['f_close_pressure_rvol'] = frame['f_close_pressure'] * log_rvol
    frame['f_close_pressure_amihud'] = frame['f_close_pressure'] * frame['f_amihud_z'].clip(-2.0, 3.0)
    frame['f_wick_asym'] = frame['f_price_lower_wick'] - frame['f_price_upper_wick']
    frame['f_tug_of_war'] = frame['f_intraday'] - frame['f_gap']
    frame['f_shock_x_close_press'] = (frame['f_abs_ret_z'] - 1.5).clip(lower=0.0, upper=3.0) * frame['f_close_pressure']
    frame['f_high_tick_x_close_press'] = np.log1p(frame['f_tick_to_overnight_vol'].clip(lower=0.0, upper=10.0)) * frame['f_close_pressure']

    # Evening vol-standardized z-scores (Direction B)
    if 'f_evening_tx_open' in frame.columns:
        mv = frame['f_market_vol_20'].clip(lower=0.004)
        frame['f_evening_tx_z'] = (frame['f_evening_tx_open'] / mv).clip(-6.0, 6.0)
    if 'f_evening_te_open' in frame.columns:
        mv = frame['f_market_vol_20'].clip(lower=0.004)
        frame['f_evening_te_z'] = (frame['f_evening_te_open'] / mv).clip(-6.0, 6.0)

    # Merge optional causal external tables
    if futures_struct is not None and not futures_struct.empty:
        fs = futures_struct.copy()
        fs['date'] = pd.to_datetime(fs['date']).astype('datetime64[ns]')
        fcols = [c for c in fs.columns if c.startswith('f_') and c not in frame.columns]
        if fcols:
            frame = frame.merge(fs[['date', *fcols]].drop_duplicates('date'), on='date', how='left', validate='many_to_one')

    if slow_market is not None and not slow_market.empty:
        sm = slow_market.copy()
        sm['date'] = pd.to_datetime(sm['date']).astype('datetime64[ns]')
        mcols = [c for c in sm.columns if c.startswith('f_') and c not in frame.columns]
        if mcols:
            frame = frame.merge(sm[['date', *mcols]].drop_duplicates('date'), on='date', how='left', validate='many_to_one')

    if slow_stock is not None and not slow_stock.empty:
        ss = slow_stock.copy()
        ss['date'] = pd.to_datetime(ss['date']).astype('datetime64[ns]')
        scols = [c for c in ss.columns if c.startswith('f_') and c not in frame.columns]
        if scols:
            frame = frame.merge(ss[['date', 'ticker', *scols]].drop_duplicates(['date', 'ticker']), on=['date', 'ticker'], how='left', validate='one_to_one')
        # Compute Fixed-10 aggregate market flow & margin strictly from TRAINING_TICKERS!
        core_ss = frame.loc[frame['ticker'].isin(TRAINING_TICKERS)]
        for src_col, dst_col in (
            ('f_inst_foreign_1d', 'f_f10_foreign_flow_1d'),
            ('f_inst_foreign_5d', 'f_f10_foreign_flow_5d'),
            ('f_margin_chg5', 'f_f10_margin_chg5'),
        ):
            if src_col in core_ss.columns:
                agg = core_ss.groupby('date')[src_col].mean().reindex(cal)
                frame[dst_col] = frame['date'].map(agg)

    return frame.replace([np.inf, -np.inf], np.nan)


def prefix_audit_combo(
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    evening: pd.DataFrame | None = None,
    futures_struct: pd.DataFrame | None = None,
    slow_market: pd.DataFrame | None = None,
    slow_stock: pd.DataFrame | None = None,
    cutoffs=(),
    builder=None,
) -> dict:
    """Verify strict causal prefix invariance across all base + A-E feature columns."""
    build = builder or (
        lambda p, c, ev, fs, sm, ss: add_combo_features(
            p, c, evening=ev, futures_struct=fs, slow_market=sm, slow_stock=ss
        )
    )
    cal = pd.DatetimeIndex(calendar).sort_values()
    full = build(prices, cal, evening, futures_struct, slow_market, slow_stock).set_index(['date', 'ticker']).sort_index()
    fcols = [c for c in full.columns if c.startswith('f_')]
    total_cells = 0

    def _cut(df, stop_ts):
        if df is None:
            return None
        return df.loc[pd.to_datetime(df['date']) <= stop_ts].copy()

    for stop in cutoffs:
        stop_ts = pd.Timestamp(stop)
        pref = build(
            _cut(prices, stop_ts),
            cal[cal <= stop_ts],
            _cut(evening, stop_ts),
            _cut(futures_struct, stop_ts),
            _cut(slow_market, stop_ts),
            _cut(slow_stock, stop_ts),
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
# Combinatorial Model Fitting & Prediction (Fixed-10 Only)
# ---------------------------------------------------------------------------

@dataclass
class _ComboHorizonFit:
    horizon: int
    config: ComboConfig
    prior: float
    # Layer 1 (market/sector)
    mkt_scaler: _Scaler | None = None
    mkt_model: object = None
    sec_model: object = None
    mkt_target_scale: float = 1.0
    sec_target_scale: float = 1.0
    mkt_sigma: float = 0.01
    sec_sigma: float = 0.005
    mkt_vol_med: float = 0.01
    # Layer 2 (stock residual)
    stock_scaler: _Scaler | None = None
    stock_model: object = None
    stock_rff_model: object = None
    rff_weight: float = 0.0
    scale_scaler: _Scaler | None = None
    stock_scale_model: object = None
    stock_sigma: float = 1.0
    # Quantiles (when formulation == 'quantile_crps')
    quantiles: np.ndarray | None = None
    quantile_models: list = field(default_factory=list)
    # Physical hurdle & shape
    gamma_up: float = 0.5
    gamma_dn: float = 0.5
    scale_mult: float = 1.0
    nu: float = 7.0
    mu_shift: float = 0.0
    # Direction D: downside stress regime parameters (fitted strictly on Fixed-10!)
    downside_kappa: float = 0.0
    stress_vol_boost: float = 0.0
    # Calibration
    temperature: float = 1.0
    climatology_w: float = 0.0
    climatology_mu: float = 0.0
    prior_shift_kappa: float = 0.0
    threshold: float = 0.5
    # Incremental leg weight
    leg_mu_weight: float = 0.0
    # Diagnostics
    dro_weights: dict = field(default_factory=dict)
    cal_brier: float = np.nan


@dataclass
class ComboSuite:
    config: ComboConfig
    horizons: dict
    leg_models: dict
    fixed_ten_history: pd.DataFrame
    calendar: pd.DatetimeIndex


@dataclass
class UnifiedComboSuite:
    """Per-horizon independent optimal configurations wrapped into one executable strategy."""

    configs_by_horizon: dict[int, ComboConfig]
    suites_by_horizon: dict[int, ComboSuite]
    calendar: pd.DatetimeIndex


def _split_fixed_ten_combo(frame: pd.DataFrame, calendar: pd.DatetimeIndex, test_start: pd.Timestamp, horizon: int, cfg: ComboConfig):
    cal = pd.DatetimeIndex(calendar)
    pos = cal.get_loc(pd.Timestamp(test_start))
    core = fixed_rows(frame).copy()
    core['actual_return'] = core[f'return_{horizon}']
    core['target_date'] = core[f'target_date_{horizon}']
    core['label_available_at'] = core[f'label_available_at_{horizon}']

    def window_before(boundary_idx: int, count: int):
        stop = boundary_idx - horizon
        start = stop - count
        if start < 0:
            raise ValueError('Insufficient history for purged combo split')
        days = cal[start:stop]
        ok = core['date'].isin(days) & mature_before(core, cal[boundary_idx])
        part = core.loc[ok].copy()
        if set(part['ticker']) != set(TRAINING_TICKERS):
            raise ValueError('Missing mature fixed-ten stocks in combo split')
        return start, part

    cal_start, calibration = window_before(pos, cfg.calibration_days)
    _, train = window_before(cal_start, cfg.training_days)
    return train, calibration


def _fit_huber_or_ridge(x: np.ndarray, y: np.ndarray, sw: np.ndarray, alpha: float):
    try:
        return HuberRegressor(alpha=alpha, max_iter=300, epsilon=1.5).fit(x, y, sample_weight=sw)
    except Exception:
        return Ridge(alpha=alpha).fit(x, y, sample_weight=sw)


def _mild_group_dro_fit(x: np.ndarray, y: np.ndarray, base_w: np.ndarray, groups: np.ndarray, alpha: float):
    """Mild Fixed-10 Group DRO balancing tech/fin/other residual errors."""
    uniq = np.unique(groups)
    if len(uniq) <= 1:
        return _fit_huber_or_ridge(x, y, base_w, alpha), {0: 1.0}
    q = np.full(len(uniq), 1.0 / len(uniq))
    model = None
    eta = 0.35
    for _ in range(4):
        sw = base_w.copy()
        for idx, g in enumerate(uniq):
            mask = groups == g
            if mask.any():
                sw[mask] *= q[idx] / max(base_w[mask].sum() / base_w.sum(), 1e-6)
        sw = sw / np.mean(sw)
        model = _fit_huber_or_ridge(x, y, sw, alpha)
        pred = model.predict(x)
        losses = np.array([
            float(np.average((pred[groups == g] - y[groups == g]) ** 2, weights=base_w[groups == g]))
            for g in uniq
        ])
        losses = losses / max(float(np.mean(losses)), 1e-6)
        q = q * np.exp(eta * (losses - np.mean(losses)))
        q = np.clip(q, 0.22, 0.50)
        q = q / q.sum()
    return model, {int(g): float(w) for g, w in zip(uniq, q, strict=True)}


def _market_feature_candidates(cfg: ComboConfig) -> tuple:
    cols = list(MARKET_BASE_COLS)
    if cfg.use_evening:
        cols.extend(EVENING_MARKET_COLS)
    if cfg.use_futures_struct:
        cols.extend(FUTURES_STRUCT_COLS)
    if cfg.use_slow_flow_macro:
        cols.extend(SLOW_MARKET_COLS)
    if cfg.use_downside_regime:
        cols.extend(DOWNSIDE_MARKET_COLS)
    return tuple(dict.fromkeys(cols))


def _stock_feature_candidates(cfg: ComboConfig) -> tuple:
    cols = list(STOCK_CROSS_SECTIONAL_COLS)
    if cfg.use_micro_plus:
        cols.extend(MICRO_PLUS_COLS)
    if cfg.use_slow_flow_macro:
        cols.extend(SLOW_STOCK_COLS)
    if cfg.use_hetero_weak:
        cols.extend(HETERO_STOCK_COLS)
    return tuple(dict.fromkeys(cols))


def _beta_col_for(horizon: int, cfg: ComboConfig) -> str:
    if horizon == 1:
        return 'f_beta_overnight_stab' if cfg.use_hetero_weak else 'f_beta_overnight'
    return 'f_beta_shrunk'


def _combo_raw_moments(fit: _ComboHorizonFit, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    h = fit.horizon
    cfg = fit.config
    sigma0 = horizon_vol_scale(rows, h)
    beta_col = _beta_col_for(h, cfg)
    beta_m = rows.get(beta_col, pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    beta_s = rows.get('f_beta_sector', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)

    if fit.mkt_scaler is not None and fit.mkt_model is not None:
        xm = fit.mkt_scaler.transform(rows)
        mu_m = fit.mkt_model.predict(xm) * fit.mkt_target_scale
        mu_s = (fit.sec_model.predict(xm) * fit.sec_target_scale) if fit.sec_model is not None else np.zeros(len(rows))
    else:
        mu_m = np.zeros(len(rows))
        mu_s = np.zeros(len(rows))

    mkt_vol_now = rows.get('f_market_vol_20', pd.Series(fit.mkt_vol_med, index=rows.index)).fillna(fit.mkt_vol_med).to_numpy(dtype=float)
    vol_ratio = np.clip(mkt_vol_now / max(fit.mkt_vol_med, 1e-4), 0.55, 2.2)
    sig_m = fit.mkt_sigma * vol_ratio
    sig_s = fit.sec_sigma * vol_ratio

    # Direction D: downside stress drift attenuation & uncertainty expansion
    if cfg.use_downside_regime:
        stress = rows.get('f_mkt_stress_index', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 4.0).to_numpy(dtype=float)
        if fit.downside_kappa > 0.0:
            mu_m = mu_m - fit.downside_kappa * stress * (0.35 * fit.mkt_sigma)
        if fit.stress_vol_boost > 0.0:
            sig_m = sig_m * (1.0 + fit.stress_vol_boost * stress * 0.25)

    if fit.stock_scaler is not None and fit.stock_model is not None:
        xs = fit.stock_scaler.transform(rows)
        mu_z = fit.stock_model.predict(xs)
        if fit.stock_rff_model is not None and fit.rff_weight > 0.0:
            mu_z = (1.0 - fit.rff_weight) * mu_z + fit.rff_weight * fit.stock_rff_model.predict(xs)
        if fit.stock_scale_model is not None and fit.scale_scaler is not None:
            xscale = fit.scale_scaler.transform(rows)
            log_v = np.clip(fit.stock_scale_model.predict(xscale), -1.4, 1.4)
            sig_z = fit.stock_sigma * np.exp(0.5 * log_v)
        else:
            sig_z = np.full(len(rows), fit.stock_sigma)
    else:
        mu_z = np.zeros(len(rows))
        sig_z = np.full(len(rows), fit.stock_sigma)

    mu = beta_m * mu_m + beta_s * mu_s + sigma0 * mu_z + fit.mu_shift * sigma0
    sig_e = sigma0 * sig_z
    sig = np.sqrt((beta_m * sig_m) ** 2 + (beta_s * sig_s) ** 2 + sig_e ** 2)
    return mu, np.maximum(sig, 1e-4)


def _combo_calibrated_prob(
    fit: _ComboHorizonFit,
    rows: pd.DataFrame,
    cash_arr: np.ndarray,
    mu_override: np.ndarray | None = None,
) -> np.ndarray:
    tick = rows.get('f_tick_pct', pd.Series(0.002, index=rows.index)).fillna(0.002).to_numpy(dtype=float)
    hurdle = cash_arr + (fit.gamma_up * tick if fit.config.use_tick_hurdle else 0.0)

    if fit.config.formulation == 'quantile_crps' and fit.quantile_models and fit.stock_scaler is not None:
        sigma0 = horizon_vol_scale(rows, fit.horizon)
        xs = fit.stock_scaler.transform(rows)
        q_z = np.sort(np.column_stack([m.predict(xs) for m in fit.quantile_models]), axis=1)
        beta_col = _beta_col_for(fit.horizon, fit.config)
        bm = rows.get(beta_col, pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
        bs = rows.get('f_beta_sector', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)
        if fit.mkt_scaler is not None and fit.mkt_model is not None:
            xm = fit.mkt_scaler.transform(rows)
            mu_m = fit.mkt_model.predict(xm) * fit.mkt_target_scale
            mu_s = (fit.sec_model.predict(xm) * fit.sec_target_scale) if fit.sec_model is not None else np.zeros(len(rows))
            if fit.config.use_downside_regime and fit.downside_kappa > 0.0:
                stress = rows.get('f_mkt_stress_index', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 4.0).to_numpy(dtype=float)
                mu_m = mu_m - fit.downside_kappa * stress * (0.35 * fit.mkt_sigma)
            shift = bm * mu_m + bs * mu_s
        else:
            shift = np.zeros(len(rows))
        q_ret = shift[:, None] + q_z * sigma0[:, None]
        p_raw = np.array([1.0 - np.interp(h_i, q_i, fit.quantiles, left=0.02, right=0.98) for h_i, q_i in zip(hurdle, q_ret, strict=True)])
        p_raw = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
        if fit.config.calibration != 'raw_half':
            p_temp = expit(logit(p_raw) / fit.temperature)
            return np.clip((1.0 - fit.climatology_w) * p_temp + fit.climatology_w * fit.prior, 1e-6, 1.0 - 1e-6)
        return p_raw

    mu_raw, sig = _combo_raw_moments(fit, rows)
    mu = mu_raw if mu_override is None else mu_override
    if fit.config.calibration != 'raw_half':
        mu = (1.0 - fit.climatology_w) * mu + fit.climatology_w * fit.climatology_mu
    return _student_t_up_prob(mu, sig, hurdle, fit.scale_mult * fit.temperature, fit.nu, 1.0)


def _fit_one_combo_horizon(
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    horizon: int,
    cfg: ComboConfig,
    cash_map: dict | None = None,
) -> _ComboHorizonFit:
    cash_map = cash_map or {}
    y_train = train['actual_return'].gt(0.0).to_numpy(dtype=float)
    dummy_sc = StructuralConfig(weighting='neff_decay')
    sw = _sample_weights(train, calendar, dummy_sc)
    prior = float((np.dot(sw, y_train) + 1.0) / (sw.sum() + 2.0))
    fit = _ComboHorizonFit(horizon=horizon, config=cfg, prior=prior)

    def econ_ret(df):
        if not cash_map:
            return df['actual_return'].to_numpy(dtype=float), np.zeros(len(df), dtype=float)
        c = np.array([cash_map.get((d, t, horizon), 0.0) for d, t in zip(df['date'], df['ticker'], strict=True)], dtype=float)
        return df['actual_return'].to_numpy(dtype=float) + c, c

    r_tr, _ = econ_ret(train)
    _, c_cal = econ_ret(calibration)
    y_cal = calibration['actual_return'].gt(0.0).to_numpy(dtype=float)
    tick_cal = calibration['f_tick_pct'].fillna(0.002).to_numpy(dtype=float)

    # --- Layer 1: Day-level Fixed-10 Market & Sector Models ---
    neff_scale = float(horizon)
    mkt_cols = _eligible_cols(train, _market_feature_candidates(cfg), cfg.min_feature_days)
    day_df = train.drop_duplicates('date').sort_values('date').copy()
    mkt_targets = train.assign(_r=r_tr).groupby('date')['_r'].mean().reindex(day_df['date']).to_numpy(dtype=float)
    tech_t = train.loc[train['ticker'].isin(FIXED_TECH)].assign(_r=r_tr[train['ticker'].isin(FIXED_TECH)]).groupby('date')['_r'].mean()
    fin_t = train.loc[train['ticker'].isin(FIXED_FIN)].assign(_r=r_tr[train['ticker'].isin(FIXED_FIN)]).groupby('date')['_r'].mean()
    sec_targets = (tech_t - fin_t).reindex(day_df['date']).fillna(0.0).to_numpy(dtype=float)
    day_w = _sample_weights(day_df, calendar, dummy_sc)

    mkt_vol_med = float(np.nanmedian(day_df['f_market_vol_20'].to_numpy(dtype=float)))
    fit.mkt_vol_med = mkt_vol_med if np.isfinite(mkt_vol_med) and mkt_vol_med > 1e-4 else 0.01

    if mkt_cols:
        m_scaler = _Scaler.fit(day_df, mkt_cols)
        xm = m_scaler.transform(day_df)
        alpha_m = max(15.0, 25.0 * neff_scale * max(1.0, len(mkt_cols) / 6.0))
        m_scale = max(float(np.sqrt(np.average(mkt_targets ** 2, weights=day_w))), 0.002)
        s_scale = max(float(np.sqrt(np.average(sec_targets ** 2, weights=day_w))), 0.001)
        fit.mkt_target_scale = m_scale
        fit.sec_target_scale = s_scale
        mkt_model = _fit_huber_or_ridge(xm, np.clip(mkt_targets / m_scale, -5.0, 5.0), day_w, alpha_m)
        # Direction D removes the static Tech-minus-Fin intercept bias!
        sec_model = Ridge(alpha=alpha_m * 1.5, fit_intercept=not cfg.use_downside_regime).fit(
            xm, np.clip(sec_targets / s_scale, -5.0, 5.0), sample_weight=day_w
        )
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
    beta_col = _beta_col_for(horizon, cfg)
    bm = train[beta_col].fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    bs = train['f_beta_sector'].fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)
    resid_target = r_tr - bm * train['date'].map(day_m_map).to_numpy(dtype=float) - bs * train['date'].map(day_s_map).to_numpy(dtype=float)
    sigma0_tr = horizon_vol_scale(train, horizon)
    z_target = np.clip(resid_target / sigma0_tr, -6.0, 6.0)
    stock_cols = _eligible_cols(train, _stock_feature_candidates(cfg), cfg.min_feature_days)

    if stock_cols:
        s_scaler = _Scaler.fit(train, stock_cols)
        xs = s_scaler.transform(train)
        alpha_s = max(25.0, 40.0 * math.sqrt(neff_scale) * max(1.0, len(stock_cols) / 24.0))
        if cfg.formulation == 'quantile_crps':
            qs = np.array([0.08, 0.20, 0.35, 0.50, 0.65, 0.80, 0.92])
            # Direction D fixes the over-shrunk L1 alpha that previously zeroed all Layer-2 stock features!
            q_alpha = max(0.002, 0.0035 * math.sqrt(neff_scale)) if cfg.use_downside_regime else max(0.015, 0.025 * math.sqrt(neff_scale))
            q_models = [
                QuantileRegressor(quantile=float(q), alpha=q_alpha, solver='highs').fit(xs, z_target, sample_weight=sw)
                for q in qs
            ]
            fit.stock_scaler = s_scaler
            fit.quantiles = qs
            fit.quantile_models = q_models
            fit.stock_model = q_models[3]
            res_z = z_target - fit.stock_model.predict(xs)
            fit.stock_sigma = max(float(np.sqrt(np.average(res_z ** 2, weights=sw))), 0.25)
        else:
            if cfg.use_hetero_weak:
                s_model, dro_w = _mild_group_dro_fit(xs, z_target, sw, _fixed_ten_groups(train), alpha_s)
                fit.dro_weights = dro_w
                # Complementary nonlinear RFF residual expert blended on Fixed-10 calibration
                rff_model = _RFFRidge.fit(xs, z_target, sw, alpha=max(alpha_s * 3.0, 40.0), n_features=128, gamma=0.20)
                fit.stock_rff_model = rff_model
            else:
                s_model = _fit_huber_or_ridge(xs, z_target, sw, alpha_s)
            fit.stock_scaler = s_scaler
            fit.stock_model = s_model
            res_z = z_target - s_model.predict(xs)
            base_sig = max(float(np.sqrt(np.average(res_z ** 2, weights=sw))), 0.25)
            fit.stock_sigma = base_sig

            # Heteroskedastic residual log-variance model (expanded under Direction E)
            scale_cands = stock_cols + (HETERO_SCALE_EXTRA_COLS if cfg.use_hetero_weak else ())
            scale_cols = _eligible_cols(train, tuple(dict.fromkeys(scale_cands)), cfg.min_feature_days)
            sc_scaler = _Scaler.fit(train, scale_cols)
            log_r2 = np.log(np.maximum(res_z ** 2, (0.15 * base_sig) ** 2)) - math.log(base_sig ** 2)
            fit.scale_scaler = sc_scaler
            fit.stock_scale_model = Ridge(alpha=alpha_s * 5.0).fit(
                sc_scaler.transform(train), np.clip(log_r2, -3.0, 3.0), sample_weight=sw
            )

    # Direction E: choose optimal convex RFF residual weight on Fixed-10 calibration
    if cfg.use_hetero_weak and fit.stock_rff_model is not None and fit.stock_scaler is not None:
        xs_cal = fit.stock_scaler.transform(calibration)
        p_lin = fit.stock_model.predict(xs_cal)
        p_rff = fit.stock_rff_model.predict(xs_cal)
        cal_mkt = calibration.assign(_r=calibration['actual_return'].to_numpy(dtype=float)).groupby('date')['_r'].mean()
        cal_bm = calibration[beta_col].fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
        cal_res = (calibration['actual_return'].to_numpy(dtype=float) - cal_bm * calibration['date'].map(cal_mkt).to_numpy(dtype=float)) / horizon_vol_scale(calibration, horizon)
        best_rw = min((0.0, 0.20, 0.35, 0.50), key=lambda w: float(np.mean((((1.0 - w) * p_lin + w * p_rff) - np.clip(cal_res, -6.0, 6.0)) ** 2)) + 0.002 * w)
        fit.rff_weight = float(best_rw)

    # --- Hurdle, Shape & Direction D Stress Calibration (strictly Fixed-10!) ---
    if cfg.formulation == 'quantile_crps':
        fit.gamma_up = 0.5 if cfg.use_tick_hurdle else 0.0
        if cfg.use_downside_regime and len(np.unique(y_cal)) == 2:
            # Tune scalar downside_kappa on Fixed-10 calibration for quantile formulation
            best_dk = (np.inf, 0.0)
            for dk in (0.0, 0.15, 0.35, 0.60, 0.90):
                fit.downside_kappa = dk
                p_try = _combo_calibrated_prob(fit, calibration, c_cal)
                loss = float(np.mean((p_try - y_cal) ** 2)) + 0.002 * (dk ** 2)
                if loss < best_dk[0]:
                    best_dk = (loss, dk)
            fit.downside_kappa = best_dk[1]
        # Temperature & climatology calibration for quantile_crps
        p_raw_cal = _combo_calibrated_prob(fit, calibration, c_cal)
        _calibrate_quantile_fit(fit, p_raw_cal, y_cal)
        return fit

    mu_cal, sig_cal = _combo_raw_moments(fit, calibration)
    sigma0_cal = horizon_vol_scale(calibration, horizon)
    stress_cal = calibration.get('f_mkt_stress_index', pd.Series(0.0, index=calibration.index)).fillna(0.0).clip(0.0, 4.0).to_numpy(dtype=float)
    beta_m_cal = calibration.get(beta_col, pd.Series(1.0, index=calibration.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)

    if cfg.formulation == 'ordered_three_class':
        is_up = calibration['actual_return'].gt(0.0).to_numpy()
        is_dn = calibration['actual_return'].lt(0.0).to_numpy()
        best = (np.inf, 0.5, 0.5, 1.0, 7.0, 0.0, 0.0, 0.0)
        for nu in (5.0, 10.0, 100.0):
            def obj_ord(params):
                g_up, g_dn, log_s, m_sh, dk, sv = params
                mu_eff = mu_cal + m_sh * sigma0_cal - (beta_m_cal * dk * stress_cal * (0.35 * fit.mkt_sigma) if cfg.use_downside_regime else 0.0)
                s_eff = sig_cal * math.exp(log_s) * (1.0 + (sv * stress_cal * 0.25 if cfg.use_downside_regime else 0.0))
                h_u = c_cal + (g_up * tick_cal if cfg.use_tick_hurdle else 0.0)
                h_d = c_cal - (g_dn * tick_cal if cfg.use_tick_hurdle else 0.0)
                cdf_u = ndtr((h_u - mu_eff) / s_eff) if nu >= 80.0 else stdtr(nu, (h_u - mu_eff) / s_eff)
                cdf_d = ndtr((h_d - mu_eff) / s_eff) if nu >= 80.0 else stdtr(nu, (h_d - mu_eff) / s_eff)
                p_up = np.clip(1.0 - cdf_u, 1e-6, 1.0 - 1e-6)
                p_dn = np.clip(cdf_d, 1e-6, 1.0 - 1e-6)
                p_ti = np.clip(cdf_u - cdf_d, 1e-6, 1.0 - 1e-6)
                nll = -np.mean(np.where(is_up, np.log(p_up), np.where(is_dn, np.log(p_dn), np.log(p_ti))))
                reg = 0.02 * ((g_up - 0.5) ** 2 + (g_dn - 0.5) ** 2) + 0.04 * (log_s ** 2) + 0.08 * (m_sh ** 2) + 0.025 * (dk ** 2) + 0.03 * (sv ** 2)
                return float(nll + reg)

            m_b = (-0.5, 0.5) if cfg.fit_mu_shift else (0.0, 0.0)
            g_b = (0.05, 1.25) if cfg.use_tick_hurdle else (0.0, 0.0)
            dk_b = (0.0, 1.2) if cfg.use_downside_regime else (0.0, 0.0)
            sv_b = (0.0, 0.6) if cfg.use_downside_regime else (0.0, 0.0)
            init = [0.5 if cfg.use_tick_hurdle else 0.0, 0.5 if cfg.use_tick_hurdle else 0.0, 0.0, 0.0, 0.0, 0.0]
            res = minimize(obj_ord, init, method='L-BFGS-B', bounds=[g_b, g_b, (-0.7, 0.9), m_b, dk_b, sv_b])
            if res.fun < best[0]:
                best = (float(res.fun), float(res.x[0]), float(res.x[1]), float(math.exp(res.x[2])), nu, float(res.x[3]), float(res.x[4]), float(res.x[5]))
        _, fit.gamma_up, fit.gamma_dn, fit.scale_mult, fit.nu, fit.mu_shift, fit.downside_kappa, fit.stress_vol_boost = best
    else:
        # student_t_hurdle
        best = (np.inf, 0.5, 1.0, 7.0, 0.0, 0.0, 0.0)
        for nu in (4.0, 8.0, 100.0):
            def obj_st(params):
                g_up, log_s, m_sh, dk, sv = params
                mu_eff = mu_cal + m_sh * sigma0_cal - (beta_m_cal * dk * stress_cal * (0.35 * fit.mkt_sigma) if cfg.use_downside_regime else 0.0)
                s_eff = sig_cal * (1.0 + (sv * stress_cal * 0.25 if cfg.use_downside_regime else 0.0))
                h_tot = c_cal + (g_up * tick_cal if cfg.use_tick_hurdle else 0.0)
                p = _student_t_up_prob(mu_eff, s_eff, h_tot, math.exp(log_s), nu)
                brier = float(np.mean((p - y_cal) ** 2))
                ll = float(-np.mean(y_cal * np.log(p) + (1.0 - y_cal) * np.log1p(-p)))
                reg = 0.005 * ((g_up - 0.5) ** 2) + 0.015 * (log_s ** 2) + 0.04 * (m_sh ** 2) + 0.015 * (dk ** 2) + 0.02 * (sv ** 2)
                return brier + 0.15 * ll + reg

            m_b = (-0.5, 0.5) if cfg.fit_mu_shift else (0.0, 0.0)
            g_b = (0.0, 1.25) if cfg.use_tick_hurdle else (0.0, 0.0)
            dk_b = (0.0, 1.2) if cfg.use_downside_regime else (0.0, 0.0)
            sv_b = (0.0, 0.6) if cfg.use_downside_regime else (0.0, 0.0)
            init = [0.5 if cfg.use_tick_hurdle else 0.0, 0.0, 0.0, 0.0, 0.0]
            res = minimize(obj_st, init, method='L-BFGS-B', bounds=[g_b, (-0.7, 0.9), m_b, dk_b, sv_b])
            if res.fun < best[0]:
                best = (float(res.fun), float(res.x[0]), float(math.exp(res.x[1])), nu, float(res.x[2]), float(res.x[3]), float(res.x[4]))
        _, fit.gamma_up, fit.scale_mult, fit.nu, fit.mu_shift, fit.downside_kappa, fit.stress_vol_boost = best

    fit.climatology_mu = float(np.average(r_tr, weights=sw))
    _calibrate_combo_distributional(fit, calibration, c_cal, y_cal)
    return fit


def _calibrate_combo_distributional(fit: _ComboHorizonFit, calibration: pd.DataFrame, c_cal: np.ndarray, y_cal: np.ndarray):
    if fit.config.calibration == 'raw_half' or len(np.unique(y_cal)) < 2:
        fit.temperature = 1.0
        fit.climatology_w = 0.0
        fit.threshold = 0.5
        p0 = _combo_calibrated_prob(fit, calibration, c_cal)
        fit.cal_brier = float(np.mean((p0 - y_cal) ** 2))
        return
    mu_raw, sig = _combo_raw_moments(fit, calibration)
    tick = calibration.get('f_tick_pct', pd.Series(0.002, index=calibration.index)).fillna(0.002).to_numpy(dtype=float)
    hurdle = c_cal + (fit.gamma_up * tick if fit.config.use_tick_hurdle else 0.0)
    best = (np.inf, 0.0, 1.0)
    for w in (0.0, 0.20, 0.40, 0.60, 0.80):
        mu_w = (1.0 - w) * mu_raw + w * fit.climatology_mu
        def obj_s(log_t):
            p = _student_t_up_prob(mu_w, sig, hurdle, fit.scale_mult * math.exp(log_t), fit.nu, 1.0)
            return float(np.mean((p - y_cal) ** 2)) + 0.005 * (log_t ** 2)
        res = minimize_scalar(obj_s, bounds=(-0.45, 0.65), method='bounded')
        score = float(res.fun) + 0.0002 * w
        if score < best[0]:
            best = (score, float(w), float(math.exp(res.x)))
    fit.climatology_w = best[1]
    fit.temperature = best[2]
    p_cal = _combo_calibrated_prob(fit, calibration, c_cal)
    fit.cal_brier = float(np.mean((p_cal - y_cal) ** 2))
    fit.prior_shift_kappa = 0.35 if fit.config.calibration == 'causal_prior_shift' else 0.0
    fit.threshold = 0.5


def _calibrate_quantile_fit(fit: _ComboHorizonFit, p_cal: np.ndarray, y_cal: np.ndarray):
    p = np.clip(p_cal, 1e-6, 1.0 - 1e-6)
    fit.cal_brier = float(np.mean((p - y_cal) ** 2))
    if fit.config.calibration == 'raw_half' or len(np.unique(y_cal)) < 2 or np.ptp(p) < 1e-8:
        fit.temperature = 1.0
        fit.climatology_w = 0.0
        fit.threshold = 0.5
        return
    odds = logit(p)
    def temp_obj(log_t):
        z = odds / math.exp(log_t)
        return float(np.mean(np.logaddexp(0.0, z) - y_cal * z) + 0.02 * (log_t ** 2))
    fit.temperature = float(math.exp(minimize_scalar(temp_obj, bounds=(-0.8, 1.6), method='bounded').x))
    p_temp = expit(odds / fit.temperature)
    anchor_prior = 0.5 * fit.prior + 0.5 * float(np.mean(y_cal))
    best_w = min(
        (0.0, 0.15, 0.30, 0.50, 0.70),
        key=lambda w: float(np.mean(((1.0 - w) * p_temp + w * anchor_prior - y_cal) ** 2)) + 0.0005 * w,
    )
    fit.climatology_w = float(best_w)
    p_blend = (1.0 - fit.climatology_w) * p_temp + fit.climatology_w * anchor_prior
    fit.cal_brier = float(np.mean((p_blend - y_cal) ** 2))
    fit.prior_shift_kappa = 0.35 if fit.config.calibration == 'causal_prior_shift' else 0.0
    fit.threshold = 0.5


def _fit_combo_leg(train_df: pd.DataFrame, start_h: int, end_h: int, cfg: ComboConfig):
    span = end_h - start_h
    r_start = train_df[f'return_{start_h}'].to_numpy(dtype=float)
    r_end = train_df[f'return_{end_h}'].to_numpy(dtype=float)
    valid = np.isfinite(r_start) & np.isfinite(r_end) & (1.0 + r_start > 1e-4)
    sub = train_df.loc[valid].copy()
    if len(sub) < 100:
        return None
    leg_ret = (1.0 + r_end[valid]) / (1.0 + r_start[valid]) - 1.0
    z = np.clip(leg_ret / horizon_vol_scale(sub, span), -6.0, 6.0)
    cols = _eligible_cols(sub, _stock_feature_candidates(cfg), cfg.min_feature_days)
    if not cols:
        return None
    scaler = _Scaler.fit(sub, cols)
    w = _time_decay_weights(sub['date'], half_life_days=378.0)
    model = Ridge(alpha=max(80.0, 60.0 * span)).fit(scaler.transform(sub), z, sample_weight=w)
    return dict(scaler=scaler, model=model, span=span)


def _combo_path_return(fit_h1: _ComboHorizonFit, leg_models: dict, rows: pd.DataFrame, target_h: int) -> np.ndarray:
    mu1, _ = _combo_raw_moments(fit_h1, rows)
    total = mu1.copy()
    legs = [(1, 5)] if target_h == 5 else [(1, 5), (5, 10)] if target_h == 10 else [(1, 5), (5, 10), (10, 30)]
    for pair in legs:
        leg = leg_models.get(pair)
        if leg is not None:
            z = leg['model'].predict(leg['scaler'].transform(rows))
            total = (1.0 + total) * (1.0 + z * horizon_vol_scale(rows, leg['span'])) - 1.0
    return total


@threadpool_limits.wrap(limits=1)
def fit_combo_suite(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    test_start: pd.Timestamp,
    cfg: ComboConfig,
    *,
    cash_yields: dict | None = None,
) -> ComboSuite:
    """Fit all four horizons strictly on mature Fixed-10 splits prior to test_start."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    horizons_fit = {}
    cal_blocks = {}
    for h in HORIZONS:
        train, calibration = _split_fixed_ten_combo(frame, cal, test_start, h, cfg)
        horizons_fit[h] = _fit_one_combo_horizon(train, calibration, cal, h, cfg, cash_map=cash_yields)
        cal_blocks[h] = (train, calibration)

    leg_models = {}
    if cfg.reconciliation == 'path_reconciled' and cfg.formulation != 'quantile_crps':
        train30, _ = cal_blocks[30]
        for a, b in ((1, 5), (5, 10), (10, 30)):
            leg = _fit_combo_leg(train30, a, b, cfg)
            if leg is not None:
                leg_models[(a, b)] = leg
        for h in (5, 10, 30):
            fit_h = horizons_fit[h]
            _, cal_h = cal_blocks[h]
            y_cal = cal_h['actual_return'].gt(0.0).to_numpy(dtype=float)
            c_cal = np.array([(cash_yields or {}).get((d, t, h), 0.0) for d, t in zip(cal_h['date'], cal_h['ticker'], strict=True)], dtype=float)
            tick_cal = cal_h['f_tick_pct'].fillna(0.002).to_numpy(dtype=float)
            hurdle = c_cal + (fit_h.gamma_up * tick_cal if cfg.use_tick_hurdle else 0.0)
            mu_dir, sig_dir = _combo_raw_moments(fit_h, cal_h)
            mu_path = _combo_path_return(horizons_fit[1], leg_models, cal_h, h)
            best_w, best_loss = 0.0, np.inf
            for w in (0.0, 0.25, 0.50, 0.75, 1.0):
                mu_rec = (1.0 - w) * mu_dir + w * mu_path
                p = _student_t_up_prob(mu_rec, sig_dir, hurdle, fit_h.scale_mult, fit_h.nu, 1.0)
                loss = float(np.mean((p - y_cal) ** 2))
                if loss < best_loss:
                    best_loss, best_w = loss, w
            fit_h.leg_mu_weight = best_w

    keep_cols = ['date', 'ticker', *(f'return_{h}' for h in HORIZONS), *(f'target_date_{h}' for h in HORIZONS), *(f'label_available_at_{h}' for h in HORIZONS)]
    fixed_hist = frame.loc[frame['ticker'].isin(TRAINING_TICKERS), [c for c in keep_cols if c in frame.columns]].copy()
    return ComboSuite(config=cfg, horizons=horizons_fit, leg_models=leg_models, fixed_ten_history=fixed_hist, calendar=cal)


def predict_combo_suite(
    suite: ComboSuite,
    rows: pd.DataFrame,
    *,
    cash_yields: dict | None = None,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Predict requested horizons for arbitrary target stocks using the frozen Fixed-10 suite."""
    cash_map = cash_yields or {}
    outputs = []
    unique_dates = pd.DatetimeIndex(sorted(rows['date'].unique()))
    for h in horizons:
        fit = suite.horizons[h]
        c_arr = np.array([cash_map.get((d, t, h), 0.0) for d, t in zip(rows['date'], rows['ticker'], strict=True)], dtype=float)
        mu_use = None
        if suite.config.reconciliation == 'path_reconciled' and fit.config.formulation != 'quantile_crps' and h > 1 and fit.leg_mu_weight > 0.0:
            mu_dir, _ = _combo_raw_moments(fit, rows)
            mu_path = _combo_path_return(suite.horizons[1], suite.leg_models, rows, h)
            mu_use = (1.0 - fit.leg_mu_weight) * mu_dir + fit.leg_mu_weight * mu_path

        p_cal = _combo_calibrated_prob(fit, rows, c_arr, mu_override=mu_use)

        if fit.config.calibration == 'causal_prior_shift' and fit.prior_shift_kappa > 0.0:
            ewma_map = _causal_ewma_prior(suite.fixed_ten_history, unique_dates, h, fit.prior)
            live_prior = rows['date'].map(ewma_map).fillna(fit.prior).to_numpy(dtype=float)
            shift = fit.prior_shift_kappa * (logit(np.clip(live_prior, 0.05, 0.95)) - logit(np.clip(fit.prior, 0.05, 0.95)))
            p_final = expit(logit(np.clip(p_cal, 1e-6, 1.0 - 1e-6)) + shift)
        else:
            p_final = p_cal

        p_final = np.clip(np.where(np.isfinite(p_final), p_final, fit.prior), 1e-6, 1.0 - 1e-6)
        mu_diag, sig_diag = _combo_raw_moments(fit, rows)
        out = pd.DataFrame(
            dict(
                date=rows['date'].to_numpy(),
                ticker=rows['ticker'].to_numpy(),
                horizon=h,
                probability_up=p_final,
                expected_return=mu_diag,
                expected_sigma=sig_diag,
                threshold=float(fit.threshold),
            )
        )
        if f'return_{h}' in rows.columns:
            out['actual_return'] = rows[f'return_{h}'].to_numpy()
        if f'target_date_{h}' in rows.columns:
            out['target_date'] = rows[f'target_date_{h}'].to_numpy()
        outputs.append(out)
    return pd.concat(outputs, ignore_index=True)


@threadpool_limits.wrap(limits=1)
def fit_unified_combo(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    test_start: pd.Timestamp,
    configs_by_horizon: dict[int, ComboConfig],
    *,
    cash_yields: dict | None = None,
) -> UnifiedComboSuite:
    """Fit distinct optimal ComboConfigs per horizon (deduplicating identical configs)."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    cache: dict[ComboConfig, ComboSuite] = {}
    suites_by_h: dict[int, ComboSuite] = {}
    for h in HORIZONS:
        cfg = configs_by_horizon[h]
        if cfg not in cache:
            cache[cfg] = fit_combo_suite(frame, cal, test_start, cfg, cash_yields=cash_yields)
        suites_by_h[h] = cache[cfg]
    return UnifiedComboSuite(configs_by_horizon=dict(configs_by_horizon), suites_by_horizon=suites_by_h, calendar=cal)


def predict_unified_combo(
    unified: UnifiedComboSuite,
    rows: pd.DataFrame,
    *,
    cash_yields: dict | None = None,
) -> pd.DataFrame:
    """Produce complete 4-horizon predictions from the per-horizon optimal unified strategy."""
    parts = [
        predict_combo_suite(unified.suites_by_horizon[h], rows, cash_yields=cash_yields, horizons=(h,))
        for h in HORIZONS
    ]
    return pd.concat(parts, ignore_index=True)
