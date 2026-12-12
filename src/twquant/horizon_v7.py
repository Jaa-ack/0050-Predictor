"""V7 Dual/CDF3 Multi-Horizon Macro Pyramid + PureFlowCAPM 4-Engine Model (Strictly Causal, Fixed-10 Isolated).

Brand-new standalone module; does NOT modify any archived V1-V6 / specialist modules.

Core architecture for the 20:00 Asia/Taipei four-horizon task (T+1, T+5, T+10, T+30):
  1. Strictly Causal PIT Feature Layer (`add_v7_features`):
     - 4-era stationary global yield-curve spreads (^TYX-^TNX, ^TNX-^FVX, ^TYX-^FVX) strictly UTC < 19:50 Taipei.
     - Full-55 strictly T-1 lagged valuation (DY, log1p(PBR)) & Foreign Shareholding Ratio (+ 60d delta).
     - Full-55 strictly causal prior-3-year ex-dividend seasonality (`f_causal_exdiv_season30`) and
       explicit TWSE TWT48U `lead <= 16d` statutory hurdles (`f_stat_hurdle_{H}_L16`).
     - Fixed-10-only cross-sectional standardization (`f_xsz_*`): daily mean/std computed EXCLUSIVELY
       from `TRAINING_TICKERS`, guaranteeing `max_abs_diff == 0.0` under arbitrary external stock perturbations.
  2. Stage-1 Multi-Horizon Macro Pyramid (`V7Stage1Pyramid`, for H in {5, 10, 30}):
     - Fits strictly on `TRAINING_TICKERS` matured before `as_of` (`mature_before`), weighted by
       5-year exponential time decay (HL=1825d) x Lopez de Prado label uniqueness.
     - Predicts daily Fixed-10 market regime across sub-horizons (5, 10, 30) for BOTH MeanBin
       (mean(r_F10) > 0) and BreadthBin (frac_up(F10) > q, supporting DualBrd q=0.5 and CDF3 q in {0.3, 0.5, 0.7})
       via 5-fold purged-embargoed OOF using monotonic ExtraTrees + Oblivious CatBoost (depth=2).
  3. Stage-2 PureFlowCAPM + Bear-Vulnerability 4-Engine Backbone (`V7HorizonModel`):
     - Pure regime-invariant institutional flows + pure conditional systematic risk interactions
       (`beta_shrunk, beta_dn, beta_overnight, vol60, emb_aff_techfin, intraday_vol_20, overnight_vol_60` x `zm`).
     - Strictly non-positive Bear-Vulnerability Penalty:
         `_val_bear_vuln = -max(0, -val_def) * max(0, -zm) <= 0` (+1 monotonic).
     - 4 diverse monotonic engines blended in log-odds space:
         5-seed ExtraTrees (0.45) + 2-seed Oblivious CatBoost (0.25)
         + 3-seed HistGradientBoosting (0.15) + Continuous Return RegProbit (0.15).
  4. Multi-View Pyramid Ensemble (`V7PyramidEnsemble`):
     - Combines M1 (Cycle DualBrd), M2 (Spreads DualBrd), and M3 (Spreads CDF3 Zeff) in log-odds space.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor

from .horizon_next.validation import SEED, fixed_rows, mature_before, uniqueness
from .horizon_structural import horizon_vol_scale
from .specialist_75 import build_horizon_hurdle_series
from .universe import TRAINING_TICKERS


# ---------------------------------------------------------------------------
# Feature Lists & Strictly Pre-Holdout 4-Era Monotonic Sign Map
# ---------------------------------------------------------------------------

MKT_BASE_COLS: tuple[str, ...] = (
    'f_dom_yc_30_5_rz504',
    'f_dom_yc_30_5_d60',
    'f_dom_us5y_lvl_rz504',
    'f_dom_us5y_lvl_d60',
    'f_dom_us10y_lvl_rz504',
    'f_macro_term_spread_rz504',
    'f_tx_term_spread_rz504',
    'f_dom_usdtwd_ma60_rz504',
    'f_dom_avgo_ma60_rz504',
    'f_txo_skew_10d_rz504',
)

MKT_SPREADS_COLS: tuple[str, ...] = MKT_BASE_COLS + (
    'f_dom_yc_30_10',
    'f_dom_yc_30_10_rz504',
    'f_dom_yc_30_10_d60',
    'f_dom_yc_30_5',
    'f_dom_yc_10_5',
)

MKT_CYCLE_COLS: tuple[str, ...] = MKT_SPREADS_COLS + (
    'f_macro_term_spread',
    'f_macro_m2_yoy',
)

STK_PURE_FLOW_COLS: tuple[str, ...] = (
    'f_xsz_inst_foreign_60d',
    'f_xsz_inst_foreign_20d',
    'f_xsz_inst_foreign_pos20',
    'f_xsz_inst_total_20d',
    'f_xsz_inst_foreign_120d',
    'f_xsz_inst_foreign_10d',
    'f_xsz_inst_trust_20d',
    'f_xsz_inst_dealer_20d',
    'f_xsz_sbl_net_flow_5d',
    'f_causal_exdiv_season30',
    'f_xsz_v7_fshr_chg60',
)

T1_DIRECT_COLS: tuple[str, ...] = (
    'f_fut_day_lead',
    'f_fut_evening_open',
    'f_fut_night_ret',
    'f_fut_te_day_lead',
    'f_fut_tf_day_lead',
    'f_fut_te_minus_tx',
    'f_us_smh_ret',
    'f_us_tsm_ret',
    'f_us_spy_ret',
    'f_us_vix_chg',
    'f_close_pos',
    'f_ret_1d',
    'f_overnight_1d',
    'f_xsz_inst_foreign_5d',
    'f_xsz_inst_foreign_20d',
    'f_xsz_inst_total_20d',
    'f_xsz_v7_fshr_chg60',
    'f_txo_skew_10d_rz504',
)

XSZ_SOURCE_COLS: tuple[str, ...] = (
    'f_inst_foreign_120d',
    'f_inst_foreign_60d',
    'f_inst_foreign_20d',
    'f_inst_foreign_10d',
    'f_inst_foreign_5d',
    'f_inst_foreign_pos20',
    'f_inst_total_20d',
    'f_inst_trust_20d',
    'f_inst_dealer_20d',
    'f_sbl_net_flow_5d',
    'f_v7_dy_t1',
    'f_v7_pbr_t1',
    'f_v7_fshr_t1',
    'f_v7_fshr_chg60',
)

MACRO_ROLL_COLS: tuple[str, ...] = (
    'f_dom_yc_30_5',
    'f_macro_term_spread',
    'f_macro_m2_yoy',
    'f_dom_us5y_lvl',
    'f_dom_us10y_lvl',
    'f_dom_usdtwd_ma60',
    'f_dom_avgo_ma60',
    'f_tx_term_spread',
    'f_txo_skew_10d',
)

MONO_MAP: dict[str, int] = {
    # Stage-1 stationary spreads & macro cycle (4-era pre-holdout verified)
    'f_dom_yc_30_10': 1,
    'f_dom_yc_30_10_rz504': 1,
    'f_dom_yc_30_10_d60': 1,
    'f_dom_yc_30_5': 1,
    'f_dom_yc_30_5_rz504': 1,
    'f_dom_yc_30_5_d60': 1,
    'f_dom_yc_10_5': 1,
    'f_dom_us5y_lvl_rz504': -1,
    'f_dom_us5y_lvl_d60': -1,
    'f_dom_us10y_lvl_rz504': -1,
    'f_macro_term_spread': 1,
    'f_macro_term_spread_rz504': 1,
    'f_macro_m2_yoy': 1,
    'f_tx_term_spread_rz504': -1,
    'f_dom_usdtwd_ma60_rz504': -1,
    'f_dom_avgo_ma60_rz504': 1,
    'f_txo_skew_10d_rz504': 1,
    # Stage-2 pure regime-invariant flows
    'f_xsz_inst_foreign_60d': 1,
    'f_xsz_inst_foreign_20d': 1,
    'f_xsz_inst_foreign_pos20': 1,
    'f_xsz_inst_total_20d': 1,
    'f_xsz_inst_foreign_120d': 1,
    'f_xsz_inst_foreign_10d': 1,
    'f_xsz_inst_foreign_5d': 1,
    'f_xsz_inst_trust_20d': 1,
    'f_xsz_inst_dealer_20d': -1,
    'f_xsz_sbl_net_flow_5d': -1,
    'f_causal_exdiv_season30': -1,
    'f_xsz_v7_fshr_chg60': 1,
    # Hurdles & Pyramid guides & CAPM interactions
    '_zh': -1,
    '_zt': -1,
    '_p_mkt_h5': 1,
    '_p_mkt_h10': 1,
    '_p_mkt_h30': 1,
    '_p_brd50_h5': 1,
    '_p_brd50_h10': 1,
    '_p_brd30_h30': 1,
    '_p_brd50_h30': 1,
    '_p_brd70_h30': 1,
    '_beta_x_pmkt': 1,
    '_betadn_x_pmkt': 1,
    '_betaov_x_pmkt': 1,
    '_vol60_x_pmkt': 1,
    '_techfin_x_pmkt': 1,
    '_ivol20_x_pmkt': 1,
    '_ovol60_x_pmkt': 1,
    '_val_bear_vuln': 1,
    '_flow_composite': 1,
    # T+1 direct evening/lead signals
    'f_fut_day_lead': 1,
    'f_fut_evening_open': 1,
    'f_fut_night_ret': 1,
    'f_fut_te_day_lead': 1,
    'f_fut_tf_day_lead': 1,
    'f_us_smh_ret': 1,
    'f_us_tsm_ret': 1,
    'f_us_spy_ret': 1,
    'f_us_vix_chg': -1,
    '_beta_x_fut': 1,
}


# ---------------------------------------------------------------------------
# 1. Strictly Causal PIT Feature Builders (Zero Future / External Leakage)
# ---------------------------------------------------------------------------

def build_v7_global_spreads(
    global_macro_df: pd.DataFrame | None,
    dates: pd.DatetimeIndex,
    cutoff_minutes_before_2000: int = 10,
) -> pd.DataFrame:
    """Align ^IRX/^FVX/^TNX/^TYX strictly < 19:50 Asia/Taipei UTC and build yield-curve spreads."""
    cal = pd.DatetimeIndex(pd.to_datetime(dates).astype('datetime64[ns]')).unique().sort_values()
    out = pd.DataFrame({'date': cal})
    if global_macro_df is None or global_macro_df.empty:
        out['f_dom_yc_30_10'] = np.nan
        out['f_dom_yc_10_5'] = np.nan
        return out

    g = global_macro_df.copy()
    g['avail'] = pd.to_datetime(g['available_utc'], utc=True).astype('datetime64[ns, UTC]')
    cut_utc = pd.DataFrame({
        'date': cal,
        'cut_utc': (
            cal.tz_localize('Asia/Taipei')
            + pd.Timedelta(hours=20)
            - pd.Timedelta(minutes=cutoff_minutes_before_2000)
        ).tz_convert('UTC').astype('datetime64[ns, UTC]'),
    }).sort_values('cut_utc')

    piv: dict[str, pd.Series] = {}
    for sym in ('^IRX', '^FVX', '^TNX', '^TYX'):
        s_g = g.loc[g['symbol'] == sym, ['avail', 'close']].dropna().sort_values('avail')
        if s_g.empty:
            piv[sym] = pd.Series(np.nan, index=cal)
        else:
            m = pd.merge_asof(
                cut_utc, s_g, left_on='cut_utc', right_on='avail',
                direction='backward', allow_exact_matches=True, tolerance=pd.Timedelta(days=10),
            )
            piv[sym] = pd.Series(m['close'].to_numpy(dtype=float), index=cal)

    P = pd.DataFrame(piv, index=cal)
    out['f_dom_yc_30_10'] = (P['^TYX'] - P['^TNX']).to_numpy(dtype=float)
    out['f_dom_yc_10_5'] = (P['^TNX'] - P['^FVX']).to_numpy(dtype=float)
    return out


def build_v7_t1_valuation_shareholding(
    valuation_df: pd.DataFrame | None,
    shareholding_df: pd.DataFrame | None,
    dates: pd.DatetimeIndex,
    tickers: Sequence[str],
) -> pd.DataFrame:
    """Build strictly T-1 lagged valuation (DY, log1p(PBR)) and Foreign Shareholding Ratio features.

    Because TWSE daily PER/PBR and TDCC/FinMind foreign shareholding are published after close,
    applying per-ticker `.shift(1)` BEFORE backward `merge_asof` guarantees strict T-1 causality.
    """
    cal = pd.DatetimeIndex(pd.to_datetime(dates).astype('datetime64[ns]')).unique().sort_values()
    date_grid = pd.DataFrame({'date': cal})
    tks = [str(t).strip() for t in tickers]

    v_parts: list[pd.DataFrame] = []
    if valuation_df is not None and not valuation_df.empty:
        val = valuation_df.copy()
        val['date'] = pd.to_datetime(val['date']).astype('datetime64[ns]')
        tk_col = 'stock_id' if 'stock_id' in val.columns else 'ticker'
        val['ticker'] = val[tk_col].astype(str).str.strip()
        val = val.loc[val['ticker'].isin(tks)].sort_values(['ticker', 'date']).drop_duplicates(['ticker', 'date'], keep='last')
        for tk, grp in val.groupby('ticker', sort=True):
            g = grp.copy()
            g['f_v7_dy_t1'] = pd.to_numeric(g['dividend_yield'], errors='coerce').shift(1).clip(0.0, 20.0)
            g['f_v7_pbr_t1'] = np.log1p(pd.to_numeric(g['PBR'], errors='coerce').shift(1).clip(0.0, 50.0))
            j = pd.merge_asof(
                date_grid, g[['date', 'f_v7_dy_t1', 'f_v7_pbr_t1']].sort_values('date'),
                on='date', direction='backward', tolerance=pd.Timedelta(days=10),
            )
            j['ticker'] = tk
            v_parts.append(j)
    v_all = pd.concat(v_parts, ignore_index=True) if v_parts else pd.DataFrame(columns=['date', 'ticker', 'f_v7_dy_t1', 'f_v7_pbr_t1'])

    f_parts: list[pd.DataFrame] = []
    if shareholding_df is not None and not shareholding_df.empty:
        fsh = shareholding_df.copy()
        fsh['date'] = pd.to_datetime(fsh['date']).astype('datetime64[ns]')
        tk_col = 'stock_id' if 'stock_id' in fsh.columns else 'ticker'
        fsh['ticker'] = fsh[tk_col].astype(str).str.strip()
        fsh = fsh.loc[fsh['ticker'].isin(tks)].sort_values(['ticker', 'date']).drop_duplicates(['ticker', 'date'], keep='last')
        ratio_col = 'ForeignInvestmentSharesRatio' if 'ForeignInvestmentSharesRatio' in fsh.columns else 'foreign_ratio'
        for tk, grp in fsh.groupby('ticker', sort=True):
            g = grp.copy()
            r = pd.to_numeric(g[ratio_col], errors='coerce').shift(1)
            g['f_v7_fshr_t1'] = r.clip(0.0, 100.0)
            g['f_v7_fshr_chg60'] = (r - r.shift(60)).clip(-25.0, 25.0)
            j = pd.merge_asof(
                date_grid, g[['date', 'f_v7_fshr_t1', 'f_v7_fshr_chg60']].sort_values('date'),
                on='date', direction='backward', tolerance=pd.Timedelta(days=10),
            )
            j['ticker'] = tk
            f_parts.append(j)
    f_all = pd.concat(f_parts, ignore_index=True) if f_parts else pd.DataFrame(columns=['date', 'ticker', 'f_v7_fshr_t1', 'f_v7_fshr_chg60'])

    if v_all.empty and f_all.empty:
        return pd.DataFrame(columns=['date', 'ticker', 'f_v7_dy_t1', 'f_v7_pbr_t1', 'f_v7_fshr_t1', 'f_v7_fshr_chg60'])
    return v_all.merge(f_all, on=['date', 'ticker'], how='outer')


def compute_causal_exdiv_seasonality(
    df: pd.DataFrame,
    actions_df: pd.DataFrame | None,
    window_calendar_days: int = 44,
    lookback_years: int = 3,
) -> np.ndarray:
    """Strictly causal prior-3-year ex-dividend seasonality for each (date, ticker).

    Uses ONLY statutory actions from strictly prior calendar years (`yr - lookback_years <= ex_yr < yr`),
    so current-year ex-dividend dates NEVER enter this feature.
    """
    n = len(df)
    exp_drop = np.zeros(n, dtype=float)
    if actions_df is None or actions_df.empty or n == 0:
        return exp_drop

    act = actions_df.copy()
    act['ex_date'] = pd.to_datetime(act['ex_date']).astype('datetime64[ns]')
    act['ticker'] = act['ticker'].astype(str).str.strip()
    act['doy'] = act['ex_date'].dt.day_of_year.to_numpy(dtype=float)
    act['yr'] = act['ex_date'].dt.year.to_numpy(dtype=float)
    act['drop_ratio'] = pd.to_numeric(act['drop_ratio'], errors='coerce').fillna(0.0)

    by_tk = {
        tk: grp[['yr', 'doy', 'drop_ratio']].to_numpy(dtype=float)
        for tk, grp in act.groupby('ticker')
    }
    d_arr = pd.to_datetime(df['date'])
    doy_arr = d_arr.dt.day_of_year.to_numpy(dtype=float)
    yr_arr = d_arr.dt.year.to_numpy(dtype=float)
    tks = df['ticker'].astype(str).str.strip().to_numpy()

    for i in range(n):
        arr = by_tk.get(tks[i])
        if arr is None:
            continue
        my = (arr[:, 0] >= yr_arr[i] - lookback_years) & (arr[:, 0] < yr_arr[i])
        if not my.any():
            continue
        sub_a = arr[my]
        diff = (sub_a[:, 1] - doy_arr[i]) % 365.0
        hit = (diff > 0.0) & (diff <= float(window_calendar_days))
        if hit.any():
            exp_drop[i] = float(np.sum(sub_a[hit, 2]) / float(lookback_years))
    return np.clip(exp_drop, 0.0, 0.15)


def add_v7_local_flow_features(
    panel: pd.DataFrame,
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    inst_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Append strictly T-1 lagged multi-horizon institutional flow features (10/20/60/120d + pos20)."""
    cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]')).sort_values()
    out = panel.copy()
    out['date'] = pd.to_datetime(out['date']).astype('datetime64[ns]')
    out['ticker'] = out['ticker'].astype(str).str.strip()
    all_tks = sorted(out['ticker'].unique())

    p = prices[['date', 'ticker', 'volume']].copy()
    p['date'] = pd.to_datetime(p['date']).astype('datetime64[ns]')
    p['ticker'] = p['ticker'].astype(str).str.strip()
    p = p.drop_duplicates(['date', 'ticker'], keep='last')

    if inst_df is not None and not inst_df.empty:
        piv_inst = inst_df.groupby(['date', 'ticker', 'party'])['net'].sum().unstack(fill_value=0.0).reset_index()
    else:
        piv_inst = pd.DataFrame(columns=['date', 'ticker', 'foreign', 'trust', 'dealer'])

    parts: list[pd.DataFrame] = []
    for tk in all_tks:
        sp = p.loc[p['ticker'] == tk].set_index('date').reindex(cal)
        v20 = sp['volume'].rolling(20, min_periods=5).mean().clip(lower=1e4)
        d = pd.DataFrame({'date': cal, 'ticker': tk})

        si = piv_inst.loc[piv_inst['ticker'] == tk].set_index('date').reindex(cal)
        has_i = si.notna().any(axis=1)
        for party in ('foreign', 'trust', 'dealer'):
            if party in si.columns:
                raw_s = si[party].fillna(0.0).where(has_i).shift(1)
            else:
                raw_s = pd.Series(np.nan, index=cal)
            for w in (10, 20, 60, 120):
                d[f'f_inst_{party}_{w}d'] = (
                    raw_s.rolling(w, min_periods=max(5, w // 2)).sum() / (v20.shift(1) * float(w))
                ).clip(-0.5, 0.5).to_numpy(dtype=float)
            d[f'f_inst_{party}_pos20'] = (
                (raw_s > 0.0).where(raw_s.notna()).rolling(20, min_periods=10).mean().to_numpy(dtype=float)
            )
        d['f_inst_total_20d'] = (d['f_inst_foreign_20d'] + d['f_inst_trust_20d']).clip(-0.6, 0.6)
        parts.append(d)

    extra_df = pd.concat(parts, ignore_index=True)
    drop_c = [c for c in extra_df.columns if c.startswith('f_') and c in out.columns]
    out = out.drop(columns=drop_c).merge(extra_df, on=['date', 'ticker'], how='left', validate='one_to_one')
    return out.replace([np.inf, -np.inf], np.nan)


def add_v7_features(
    panel: pd.DataFrame,
    *,
    global_macro_df: pd.DataFrame | None = None,
    valuation_df: pd.DataFrame | None = None,
    shareholding_df: pd.DataFrame | None = None,
    actions_df: pd.DataFrame | None = None,
    cutoff_minutes_before_2000: int = 10,
) -> pd.DataFrame:
    """Append all V7 strictly causal PIT features to a panel (zero external-stock leakage).

    Key invariants verified by automated tests:
      1. Causal Prefix Invariance: cutting all inputs at `cutoff_date` produces identical features
         on all rows with `date <= cutoff_date` (`atol=1e-12`).
      2. Fixed-10 External Isolation: perturbing non-`TRAINING_TICKERS` prices, flows, valuation,
         or shareholding leaves all `TRAINING_TICKERS` features bit-for-bit identical (`max_abs_diff == 0.0`).
    """
    out = panel.copy()
    out['date'] = pd.to_datetime(out['date']).astype('datetime64[ns]')
    out['ticker'] = out['ticker'].astype(str).str.strip()
    all_dates = pd.DatetimeIndex(sorted(out['date'].unique()))
    all_tickers = sorted(out['ticker'].unique())

    # 1. Global yield-curve spreads & causal rolling 504d z-scores / 60d changes
    spreads = build_v7_global_spreads(
        global_macro_df, all_dates, cutoff_minutes_before_2000=cutoff_minutes_before_2000,
    ).set_index('date')

    present_macro = [c for c in MACRO_ROLL_COLS if c in out.columns]
    # Use ONLY Fixed-10 rows (or date-level macro if no Fixed-10 rows exist in a unit test)
    f10_mask = out['ticker'].isin(TRAINING_TICKERS)
    day_src = out.loc[f10_mask] if f10_mask.any() else out
    dall = day_src[['date', *present_macro]].drop_duplicates('date').sort_values('date').set_index('date').reindex(all_dates)
    for c in ('f_dom_yc_30_10', 'f_dom_yc_10_5'):
        dall[c] = spreads[c].reindex(all_dates)

    m_new: dict[str, pd.Series] = {
        'f_dom_yc_30_10': dall['f_dom_yc_30_10'].astype(float),
        'f_dom_yc_10_5': dall['f_dom_yc_10_5'].astype(float),
    }
    for c in [*present_macro, 'f_dom_yc_30_10', 'f_dom_yc_10_5']:
        s = dall[c].astype(float)
        rm = s.rolling(504, min_periods=126).mean()
        rs = s.rolling(504, min_periods=126).std().clip(lower=1e-4)
        m_new[f'{c}_rz504'] = ((s - rm) / rs).clip(-3.5, 3.5)
        m_new[f'{c}_d60'] = (s - s.shift(60)).clip(-5.0, 5.0)
    mdf = pd.DataFrame(m_new, index=all_dates).reset_index().rename(columns={'index': 'date'})
    out = out.drop(columns=[c for c in m_new if c in out.columns]).merge(mdf, on='date', how='left', validate='many_to_one')

    # 2. Full-55 strictly T-1 valuation & foreign shareholding
    v7_stk = build_v7_t1_valuation_shareholding(valuation_df, shareholding_df, all_dates, all_tickers)
    v7_cols = [c for c in ('f_v7_dy_t1', 'f_v7_pbr_t1', 'f_v7_fshr_t1', 'f_v7_fshr_chg60') if c in v7_stk.columns]
    if v7_cols:
        out = out.drop(columns=[c for c in v7_cols if c in out.columns]).merge(
            v7_stk[['date', 'ticker', *v7_cols]], on=['date', 'ticker'], how='left', validate='one_to_one',
        )
    for c in ('f_v7_dy_t1', 'f_v7_pbr_t1', 'f_v7_fshr_t1', 'f_v7_fshr_chg60'):
        if c not in out.columns:
            out[c] = np.nan

    # 3. Causal prior-3-year ex-dividend seasonality + strict TWSE TWT48U lead<=16d hurdles
    out['f_causal_exdiv_season30'] = compute_causal_exdiv_seasonality(out, actions_df)
    if actions_df is not None and not actions_df.empty:
        for h in (5, 10, 30):
            td_col = f'target_date_{h}'
            if td_col in out.columns:
                h16 = np.zeros(len(out), dtype=float)
                for tk, idx in out.groupby('ticker').groups.items():
                    pos_i = out.index.get_indexer(idx)
                    h16[pos_i] = build_horizon_hurdle_series(
                        out.loc[idx, 'date'], out.loc[idx, td_col], str(tk), actions_df, announce_lead_days=16,
                    )
                out[f'f_stat_hurdle_{h}_L16'] = h16

    # 4. Fixed-10 ONLY Cross-Sectional Z-scores (external stocks NEVER enter mean/std!)
    xsz_present = [c for c in XSZ_SOURCE_COLS if c in out.columns]
    if xsz_present:
        f10_rows = out.loc[out['ticker'].isin(TRAINING_TICKERS), ['date', 'ticker', *xsz_present]]
        if not f10_rows.empty:
            st_m = {f'__m_{c}': f10_rows.groupby('date')[c].mean() for c in xsz_present}
            st_m.update({f'__s_{c}': f10_rows.groupby('date')[c].std().clip(lower=1e-4) for c in xsz_present})
            st_df = pd.DataFrame(st_m).reset_index()
            out = out.merge(st_df, on='date', how='left', validate='many_to_one')
            nx = {
                f'f_xsz_{c[2:]}': ((out[c] - out[f'__m_{c}']) / out[f'__s_{c}']).clip(-3.5, 3.5)
                for c in xsz_present
            }
            drop_cols = [c for c in out.columns if c.startswith(('__m_', '__s_')) or c in nx]
            out = pd.concat([out.drop(columns=drop_cols), pd.DataFrame(nx, index=out.index)], axis=1)

    return out


# ---------------------------------------------------------------------------
# 2. Helper Utilities (Time Decay, Monotonic 1D Platt Calibration)
# ---------------------------------------------------------------------------

def _time_decay_weights(dates: pd.Series, as_of: pd.Timestamp, half_life_days: float = 1825.0) -> np.ndarray:
    if half_life_days is None or half_life_days <= 0.0:
        return np.ones(len(dates), dtype=float)
    age = np.maximum(0.0, (pd.Timestamp(as_of) - pd.to_datetime(dates)).dt.days.to_numpy(dtype=float))
    return np.power(0.5, age / float(half_life_days))


def _fit_mono_platt_1d(x: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 2.0) -> tuple[float, float]:
    """Strictly positive-slope weighted logistic calibration (Platt scaling) on Fixed-10 OOF."""
    n = max(len(x), 1)

    def _loss_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(th[0] + th[1] * x, -20.0, 20.0)
        p = expit(z)
        ll = -float(np.mean(w * (y * np.log(np.clip(p, 1e-9, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-9, 1.0)))))
        reg = 0.5 * (l2 / n) * float(th[1] ** 2)
        d = w * (p - y) / n
        return ll + reg, np.array([float(d.sum()), float(np.dot(x, d) + (l2 / n) * th[1])])

    res = minimize(_loss_grad, np.array([0.0, 1.0]), method='L-BFGS-B', jac=True, bounds=[(-10.0, 10.0), (0.01, 10.0)])
    return float(res.x[0]), float(res.x[1])


# ---------------------------------------------------------------------------
# 3. Stage-1 Multi-Horizon Macro Pyramid (MeanBin + Dual/CDF3 BreadthBin)
# ---------------------------------------------------------------------------

@dataclass
class _DayGuideBundle:
    cols: list[str]
    med: pd.Series
    std: pd.Series
    lgb_model: lgb.LGBMClassifier
    cb_model: CatBoostClassifier
    s1_cb_weight: float = 0.50

    def predict_logit(self, df: pd.DataFrame) -> np.ndarray:
        Xe = ((df[self.cols].fillna(self.med) - self.med) / self.std).fillna(0.0).clip(-4.0, 4.0).to_numpy(dtype=float)
        p = (
            (1.0 - self.s1_cb_weight) * self.lgb_model.predict_proba(Xe)[:, 1]
            + self.s1_cb_weight * self.cb_model.predict_proba(Xe)[:, 1]
        )
        return logit(np.clip(p, 0.05, 0.95))


def _fit_single_day_guide(
    tr_df: pd.DataFrame,
    macro_cols: Sequence[str],
    h_sub: int,
    as_of: pd.Timestamp,
    calendar: pd.DatetimeIndex,
    *,
    target_mode: str = 'mean',
    breadth_threshold: float = 0.50,
    half_life_days: float = 1825.0,
    s1_cb_weight: float = 0.50,
    seed: int = SEED,
) -> tuple[pd.Series, _DayGuideBundle]:
    """Fit a single daily Fixed-10 Stage-1 guide with 5-fold purged-embargoed OOF."""
    day_tr = tr_df.drop_duplicates('date').sort_values('date').copy()
    ret_col = f'return_{h_sub}'
    if target_mode == 'breadth':
        y_day = (
            tr_df.groupby('date')[ret_col]
            .apply(lambda s: float((s > 0.0).mean() > breadth_threshold))
            .reindex(day_tr['date'])
            .to_numpy(dtype=float)
        )
    else:
        y_day = (
            tr_df.groupby('date')[ret_col]
            .mean()
            .gt(0.0)
            .astype(float)
            .reindex(day_tr['date'])
            .to_numpy(dtype=float)
        )
    ok = np.isfinite(y_day)
    day_tr = day_tr.loc[ok].copy()
    y_day = y_day[ok]

    td_col = f'target_date_{h_sub}'
    du = np.asarray(
        uniqueness(day_tr[['date', 'ticker', td_col]].rename(columns={td_col: 'target_date'}), calendar),
        dtype=float,
    )
    dw = du * _time_decay_weights(day_tr['date'], as_of, half_life_days)
    dw = dw / max(float(dw.mean()), 1e-8)

    cols = [c for c in macro_cols if c in day_tr.columns]
    med = day_tr[cols].median().fillna(0.0)
    std = day_tr[cols].std().replace(0.0, 1.0).fillna(1.0)
    Xm = ((day_tr[cols].fillna(med) - med) / std).fillna(0.0).clip(-4.0, 4.0).to_numpy(dtype=float)
    mono = [MONO_MAP.get(c, 0) for c in cols]

    def _fit_pair(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[lgb.LGBMClassifier, CatBoostClassifier]:
        yi = y.astype(int)
        c1 = lgb.LGBMClassifier(
            n_estimators=120, learning_rate=0.025, max_depth=2, num_leaves=4,
            min_child_samples=max(25, len(X) // 20), subsample=0.75, subsample_freq=1,
            colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=25.0, extra_trees=True,
            monotone_constraints=mono, random_state=seed, n_jobs=1, verbose=-1,
        ).fit(X, yi, sample_weight=w)
        c2 = CatBoostClassifier(
            iterations=200, learning_rate=0.025, depth=2, l2_leaf_reg=60.0,
            monotone_constraints=mono, random_seed=seed, verbose=0, thread_count=1,
            allow_writing_files=False,
        ).fit(X, yi, sample_weight=w)
        return c1, c2

    n_d = len(day_tr)
    oof = np.zeros(n_d, dtype=float)
    for b in range(5):
        s_i, e_i = int(n_d * b / 5), int(n_d * (b + 1) / 5)
        mv = np.zeros(n_d, dtype=bool)
        mv[s_i:e_i] = True
        mf = np.ones(n_d, dtype=bool)
        mf[max(0, s_i - h_sub): min(n_d, e_i + h_sub)] = False
        if mf.sum() < 80 or len(np.unique(y_day[mf].astype(int))) < 2:
            continue
        c1, c2 = _fit_pair(Xm[mf], y_day[mf], dw[mf])
        p_val = (1.0 - s1_cb_weight) * c1.predict_proba(Xm[mv])[:, 1] + s1_cb_weight * c2.predict_proba(Xm[mv])[:, 1]
        oof[mv] = logit(np.clip(p_val, 0.05, 0.95))

    c1_full, c2_full = _fit_pair(Xm, y_day, dw)
    bundle = _DayGuideBundle(
        cols=cols, med=med, std=std, lgb_model=c1_full, cb_model=c2_full, s1_cb_weight=s1_cb_weight,
    )
    return pd.Series(oof, index=day_tr['date']), bundle


# ---------------------------------------------------------------------------
# 4. Stage-2 PureFlowCAPM + Bear-Vulnerability 4-Engine Model (`V7HorizonModel`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class V7MemberConfig:
    """Configuration for a single V7 Pyramid Member."""
    name: str
    horizon: int = 30
    macro_cols: tuple[str, ...] = MKT_CYCLE_COLS
    sub_horizons: tuple[int, ...] = (5, 10, 30)
    cdf3: bool = False
    use_zeff: bool = False
    train_days: int = 2520
    half_life_days: float = 1825.0
    s1_cb_weight: float = 0.50
    hurdle_col: str | None = None  # defaults to f'f_stat_hurdle_{horizon}'
    engines: tuple[str, ...] = ('et', 'cb', 'hgb', 'reg')
    engine_weights: tuple[float, ...] = (0.45, 0.25, 0.15, 0.15)
    seed: int = SEED


@dataclass
class V7HorizonModel:
    """Fitted single-member V7 model (strictly trained on Fixed-10 matured rows)."""
    config: V7MemberConfig
    as_of: pd.Timestamp
    guides: dict[str, _DayGuideBundle] = field(default_factory=dict)
    s2_cols: list[str] = field(default_factory=list)
    s2_med: pd.Series = field(default_factory=pd.Series)
    s2_std: pd.Series = field(default_factory=pd.Series)
    et_models: list[lgb.LGBMClassifier] = field(default_factory=list)
    cb_models: list[CatBoostClassifier] = field(default_factory=list)
    hgb_models: list[HistGradientBoostingClassifier] = field(default_factory=list)
    reg_et_models: list[lgb.LGBMRegressor] = field(default_factory=list)
    reg_cb_models: list[CatBoostRegressor] = field(default_factory=list)
    reg_platt: tuple[float, float] = (0.0, 1.0)
    train_row_count: int = 0

    def _build_stage2_frame(self, df: pd.DataFrame, guide_vals: dict[str, np.ndarray]) -> pd.DataFrame:
        cfg = self.config
        h = cfg.horizon
        h_col = cfg.hurdle_col or f'f_stat_hurdle_{h}'
        sig0 = np.maximum(horizon_vol_scale(df, h), 1e-4)

        if h == 1:
            present = [c for c in T1_DIRECT_COLS if c in df.columns]
            out = df[present].copy()
            out['_zh'] = (df[h_col].fillna(0.0).to_numpy(dtype=float) if h_col in df.columns else np.zeros(len(df))) / sig0
            out['_zt'] = (df['f_tick_pct'].fillna(0.002).to_numpy(dtype=float) if 'f_tick_pct' in df.columns else np.full(len(df), 0.002)) / sig0
            fut = (
                df['f_fut_evening_open'].fillna(0.0).to_numpy(dtype=float)
                if 'f_fut_evening_open' in df.columns
                else np.zeros(len(df))
            ) + (
                df['f_fut_day_lead'].fillna(0.0).to_numpy(dtype=float)
                if 'f_fut_day_lead' in df.columns
                else np.zeros(len(df))
            )
            beta_ov = df['f_beta_overnight'].fillna(1.0).clip(0.2, 2.5).to_numpy(dtype=float) if 'f_beta_overnight' in df.columns else np.ones(len(df))
            out['_beta_x_fut'] = beta_ov * fut
            return out

        present_stk = [c for c in STK_PURE_FLOW_COLS if c in df.columns and (h == 30 or c != 'f_causal_exdiv_season30')]
        out = df[present_stk].copy()
        out['_zh'] = (df[h_col].fillna(0.0).to_numpy(dtype=float) if h_col in df.columns else np.zeros(len(df))) / sig0
        out['_zt'] = (df['f_tick_pct'].fillna(0.002).to_numpy(dtype=float) if 'f_tick_pct' in df.columns else np.full(len(df), 0.002)) / sig0

        for k, v in guide_vals.items():
            out[k] = v

        pm_key = f'_p_mkt_h{h}' if f'_p_mkt_h{h}' in guide_vals else '_p_mkt_h30'
        pb_key = f'_p_brd50_h{h}' if f'_p_brd50_h{h}' in guide_vals else '_p_brd50_h30'
        zm = (0.5 * guide_vals[pm_key] + 0.5 * guide_vals[pb_key]) if (cfg.use_zeff and pb_key in guide_vals) else guide_vals[pm_key]

        # Pure Conditional Systematic Risk Interactions (NEVER raw un-interacted beta/vol!)
        beta_s = df['f_beta_shrunk'].fillna(1.0).clip(0.2, 2.2).to_numpy(dtype=float) if 'f_beta_shrunk' in df.columns else np.ones(len(df))
        beta_d = df['f_beta_dn'].fillna(1.0).clip(0.2, 2.5).to_numpy(dtype=float) if 'f_beta_dn' in df.columns else np.ones(len(df))
        beta_o = df['f_beta_overnight'].fillna(1.0).clip(0.2, 2.5).to_numpy(dtype=float) if 'f_beta_overnight' in df.columns else np.ones(len(df))
        vol60 = df['f_volatility_60'].fillna(0.02).clip(0.005, 0.08).to_numpy(dtype=float) if 'f_volatility_60' in df.columns else np.full(len(df), 0.02)

        out['_beta_x_pmkt'] = beta_s * zm
        out['_betadn_x_pmkt'] = beta_d * zm
        out['_betaov_x_pmkt'] = beta_o * zm
        out['_vol60_x_pmkt'] = (vol60 / 0.02) * zm

        if 'f_emb_aff_techfin' in df.columns:
            out['_techfin_x_pmkt'] = df['f_emb_aff_techfin'].fillna(0.0).clip(-2.0, 2.0).to_numpy(dtype=float) * zm
        if 'f_intraday_vol_20' in df.columns:
            out['_ivol20_x_pmkt'] = (df['f_intraday_vol_20'].fillna(0.02).clip(0.005, 0.08).to_numpy(dtype=float) / 0.02) * zm
        if 'f_overnight_vol_60' in df.columns:
            out['_ovol60_x_pmkt'] = (df['f_overnight_vol_60'].fillna(0.015).clip(0.003, 0.06).to_numpy(dtype=float) / 0.015) * zm

        # Strictly non-positive Bear-Vulnerability Penalty (<= 0, +1 monotonic)
        neg_zm = np.maximum(0.0, -zm)
        dy_z = df['f_xsz_v7_dy_t1'].fillna(0.0).to_numpy(dtype=float) if 'f_xsz_v7_dy_t1' in df.columns else np.zeros(len(df))
        pbr_z = df['f_xsz_v7_pbr_t1'].fillna(0.0).to_numpy(dtype=float) if 'f_xsz_v7_pbr_t1' in df.columns else np.zeros(len(df))
        fshr_z = df['f_xsz_v7_fshr_t1'].fillna(0.0).to_numpy(dtype=float) if 'f_xsz_v7_fshr_t1' in df.columns else np.zeros(len(df))
        val_def = 0.45 * dy_z - 0.35 * pbr_z - 0.20 * fshr_z
        out['_val_bear_vuln'] = -np.maximum(0.0, -val_def) * neg_zm

        # Clean multi-horizon institutional flow composite
        def _col(c: str) -> np.ndarray:
            return df[c].fillna(0.0).to_numpy(dtype=float) if c in df.columns else np.zeros(len(df))

        out['_flow_composite'] = (
            0.35 * _col('f_xsz_inst_foreign_60d')
            + 0.15 * _col('f_xsz_inst_foreign_20d')
            + 0.20 * _col('f_xsz_inst_total_20d')
            + 0.10 * _col('f_xsz_inst_trust_20d')
            - 0.10 * _col('f_xsz_inst_dealer_20d')
            - 0.10 * _col('f_xsz_sbl_net_flow_5d')
        )
        return out

    @classmethod
    def fit(
        cls,
        panel: pd.DataFrame,
        calendar: pd.DatetimeIndex,
        as_of: pd.Timestamp,
        config: V7MemberConfig,
    ) -> 'V7HorizonModel':
        """Fit strictly on `TRAINING_TICKERS` rows matured before `as_of`."""
        ts = pd.Timestamp(as_of)
        cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]')).sort_values()
        pos = int(cal.searchsorted(ts, side='left'))
        h = config.horizon

        # STRICT FIXED-10 ISOLATION: external stocks are dropped BEFORE any computation
        core_f10 = fixed_rows(panel).copy()
        core_f10['date'] = pd.to_datetime(core_f10['date']).astype('datetime64[ns]')

        ret_col = f'return_{h}'
        td_col = f'target_date_{h}'
        avail_col = f'label_available_at_{h}'
        fm_h = core_f10.assign(
            actual_return=core_f10[ret_col],
            target_date=core_f10[td_col],
            label_available_at=core_f10[avail_col],
        )
        win_dates = cal[max(0, pos - h - config.train_days): max(0, pos - h)]
        tr = core_f10.loc[core_f10['date'].isin(win_dates) & mature_before(fm_h, ts)].dropna(subset=[ret_col]).copy()
        if tr.empty:
            raise ValueError(f'No matured Fixed-10 training rows before {ts} for horizon T+{h}')

        model = cls(config=config, as_of=ts, train_row_count=len(tr))
        tr_guides: dict[str, np.ndarray] = {}

        # Stage-1 Multi-Horizon Macro Pyramid (skipped for H=1 where overnight/evening futures dominate)
        if h > 1:
            for hs in config.sub_horizons:
                if f'return_{hs}' not in core_f10.columns:
                    continue
                fm_s = core_f10.assign(
                    actual_return=core_f10[f'return_{hs}'],
                    target_date=core_f10[f'target_date_{hs}'],
                    label_available_at=core_f10[f'label_available_at_{hs}'],
                )
                sub_dates = cal[max(0, pos - hs - config.train_days): max(0, pos - hs)]
                tsub = core_f10.loc[core_f10['date'].isin(sub_dates) & mature_before(fm_s, ts)].dropna(subset=[f'return_{hs}']).copy()
                if tsub.empty:
                    continue
                oof_m, bundle_m = _fit_single_day_guide(
                    tsub, config.macro_cols, hs, ts, cal,
                    target_mode='mean', half_life_days=config.half_life_days,
                    s1_cb_weight=config.s1_cb_weight, seed=config.seed,
                )
                tr_guides[f'_p_mkt_h{hs}'] = tr['date'].map(oof_m).fillna(0.0).to_numpy(dtype=float)
                model.guides[f'_p_mkt_h{hs}'] = bundle_m

                if hs == 10 or (hs == h and hs != 30):
                    oof_b, bundle_b = _fit_single_day_guide(
                        tsub, config.macro_cols, hs, ts, cal,
                        target_mode='breadth', breadth_threshold=0.50,
                        half_life_days=config.half_life_days, s1_cb_weight=config.s1_cb_weight, seed=config.seed,
                    )
                    tr_guides[f'_p_brd50_h{hs}'] = tr['date'].map(oof_b).fillna(0.0).to_numpy(dtype=float)
                    model.guides[f'_p_brd50_h{hs}'] = bundle_b

                if hs == 30:
                    thrs = ((30, 0.30), (50, 0.50), (70, 0.70)) if config.cdf3 else ((50, 0.50),)
                    for qk, qv in thrs:
                        oof_b, bundle_b = _fit_single_day_guide(
                            tsub, config.macro_cols, 30, ts, cal,
                            target_mode='breadth', breadth_threshold=qv,
                            half_life_days=config.half_life_days, s1_cb_weight=config.s1_cb_weight, seed=config.seed,
                        )
                        tr_guides[f'_p_brd{qk}_h30'] = tr['date'].map(oof_b).fillna(0.0).to_numpy(dtype=float)
                        model.guides[f'_p_brd{qk}_h30'] = bundle_b

        Xtr_df = model._build_stage2_frame(tr, tr_guides)
        model.s2_cols = list(Xtr_df.columns)
        model.s2_med = Xtr_df.median().fillna(0.0)
        model.s2_std = Xtr_df.std().replace(0.0, 1.0).fillna(1.0)
        Xtr = ((Xtr_df.fillna(model.s2_med) - model.s2_med) / model.s2_std).fillna(0.0).clip(-4.0, 4.0).to_numpy(dtype=float)
        ytr = (tr[ret_col].to_numpy(dtype=float) > 0.0).astype(int)

        su = np.asarray(
            uniqueness(tr[['date', 'ticker', td_col]].rename(columns={td_col: 'target_date'}), cal),
            dtype=float,
        )
        sw = su * _time_decay_weights(tr['date'], ts, config.half_life_days)
        sw = sw / max(float(sw.mean()), 1e-8)
        s_mono = [MONO_MAP.get(c, 0) for c in model.s2_cols]

        if 'et' in config.engines:
            model.et_models = [
                lgb.LGBMClassifier(
                    n_estimators=160, learning_rate=0.025, max_depth=3, num_leaves=8,
                    min_child_samples=min(100, max(20, len(Xtr) // 25)), subsample=0.75, subsample_freq=1,
                    colsample_bytree=0.75, reg_alpha=5.0, reg_lambda=40.0, extra_trees=True,
                    monotone_constraints=s_mono, random_state=config.seed + i * 23, n_jobs=1, verbose=-1,
                ).fit(Xtr, ytr, sample_weight=sw)
                for i in range(5)
            ]

        if 'cb' in config.engines:
            model.cb_models = [
                CatBoostClassifier(
                    iterations=260, learning_rate=0.025, depth=3, l2_leaf_reg=100.0,
                    monotone_constraints=s_mono, random_seed=config.seed + i * 37, verbose=0, thread_count=1,
                    allow_writing_files=False,
                ).fit(Xtr, ytr, sample_weight=sw)
                for i in range(2)
            ]

        if 'hgb' in config.engines:
            model.hgb_models = [
                HistGradientBoostingClassifier(
                    max_iter=180, learning_rate=0.025, max_depth=3, max_leaf_nodes=8,
                    min_samples_leaf=min(100, max(20, len(Xtr) // 25)), l2_regularization=40.0,
                    monotonic_cst=s_mono, random_state=config.seed + i * 19,
                ).fit(Xtr, ytr, sample_weight=sw)
                for i in range(3)
            ]

        if 'reg' in config.engines:
            sig_tr = np.maximum(horizon_vol_scale(tr, h), 1e-4)
            y_reg = np.clip(tr[ret_col].to_numpy(dtype=float) / sig_tr, -3.5, 3.5)
            dates_u = np.sort(tr['date'].unique())
            n_d = len(dates_u)
            oof_mu = np.zeros(len(tr), dtype=float)
            min_cs = min(100, max(20, len(Xtr) // 30))
            for b in range(5):
                s_i, e_i = int(n_d * b / 5), int(n_d * (b + 1) / 5)
                vd = set(dates_u[s_i:e_i])
                bd = set(dates_u[max(0, s_i - h): min(n_d, e_i + h)])
                mv = tr['date'].isin(vd).to_numpy()
                mf = ~tr['date'].isin(bd).to_numpy()
                if mf.sum() < 200:
                    continue
                m1 = lgb.LGBMRegressor(
                    objective='huber', n_estimators=160, learning_rate=0.025, max_depth=3, num_leaves=8,
                    min_child_samples=min_cs, subsample=0.75, subsample_freq=1, colsample_bytree=0.75,
                    reg_alpha=5.0, reg_lambda=40.0, extra_trees=True, monotone_constraints=s_mono,
                    random_state=config.seed, n_jobs=1, verbose=-1,
                ).fit(Xtr[mf], y_reg[mf], sample_weight=sw[mf])
                m2 = CatBoostRegressor(
                    loss_function='RMSE', iterations=260, learning_rate=0.025, depth=3, l2_leaf_reg=100.0,
                    monotone_constraints=s_mono, random_seed=config.seed, verbose=0, thread_count=1,
                    allow_writing_files=False,
                ).fit(Xtr[mf], y_reg[mf], sample_weight=sw[mf])
                oof_mu[mv] = 0.70 * m1.predict(Xtr[mv]) + 0.30 * m2.predict(Xtr[mv])

            model.reg_platt = _fit_mono_platt_1d(oof_mu, ytr.astype(float), sw)
            model.reg_et_models = [
                lgb.LGBMRegressor(
                    objective='huber', n_estimators=160, learning_rate=0.025, max_depth=3, num_leaves=8,
                    min_child_samples=min_cs, subsample=0.75, subsample_freq=1, colsample_bytree=0.75,
                    reg_alpha=5.0, reg_lambda=40.0, extra_trees=True, monotone_constraints=s_mono,
                    random_state=config.seed + i * 23, n_jobs=1, verbose=-1,
                ).fit(Xtr, y_reg, sample_weight=sw)
                for i in range(5)
            ]
            model.reg_cb_models = [
                CatBoostRegressor(
                    loss_function='RMSE', iterations=260, learning_rate=0.025, depth=3, l2_leaf_reg=100.0,
                    monotone_constraints=s_mono, random_seed=config.seed + i * 37, verbose=0, thread_count=1,
                    allow_writing_files=False,
                ).fit(Xtr, y_reg, sample_weight=sw)
                for i in range(2)
            ]

        return model

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict P(open(T+H) > raw_close(T)) for any evaluation DataFrame."""
        ev_guides = {k: b.predict_logit(df) for k, b in self.guides.items()}
        Xev_df = self._build_stage2_frame(df, ev_guides).reindex(columns=self.s2_cols)
        Xe = ((Xev_df.fillna(self.s2_med) - self.s2_med) / self.s2_std).fillna(0.0).clip(-4.0, 4.0).to_numpy(dtype=float)

        comp: dict[str, np.ndarray] = {}
        if self.et_models:
            comp['et'] = np.clip(np.mean([m.predict_proba(Xe)[:, 1] for m in self.et_models], axis=0), 1e-5, 1.0 - 1e-5)
        if self.cb_models:
            comp['cb'] = np.clip(np.mean([m.predict_proba(Xe)[:, 1] for m in self.cb_models], axis=0), 1e-5, 1.0 - 1e-5)
        if self.hgb_models:
            comp['hgb'] = np.clip(np.mean([m.predict_proba(Xe)[:, 1] for m in self.hgb_models], axis=0), 1e-5, 1.0 - 1e-5)
        if self.reg_et_models and self.reg_cb_models:
            mu = 0.70 * np.mean([m.predict(Xe) for m in self.reg_et_models], axis=0) + 0.30 * np.mean([m.predict(Xe) for m in self.reg_cb_models], axis=0)
            b0, b1 = self.reg_platt
            comp['reg'] = np.clip(expit(b0 + b1 * mu), 1e-5, 1.0 - 1e-5)

        z = np.zeros(len(df), dtype=float)
        w_sum = 0.0
        weights = (
            self.config.engine_weights
            if len(self.config.engine_weights) == len(self.config.engines)
            else tuple(1.0 / max(len(self.config.engines), 1) for _ in self.config.engines)
        )
        for e, w in zip(self.config.engines, weights, strict=True):
            if e in comp:
                z += float(w) * logit(comp[e])
                w_sum += float(w)
        if w_sum <= 0.0:
            return np.full(len(df), 0.5, dtype=float)
        return np.clip(expit(z / w_sum), 1e-5, 1.0 - 1e-5)


# ---------------------------------------------------------------------------
# 5. Multi-View V7 Pyramid Ensemble (`V7PyramidEnsemble`)
# ---------------------------------------------------------------------------

def default_v7_member_configs(
    horizon: int,
    *,
    hurdle_col: str | None = None,
) -> list[V7MemberConfig]:
    """Canonical V7 member roster for any horizon H in {1, 5, 10, 30}."""
    if horizon == 1:
        return [
            V7MemberConfig(
                name='V7_T1_4Eng',
                horizon=1,
                macro_cols=(),
                sub_horizons=(),
                hurdle_col=hurdle_col,
                engines=('et', 'cb', 'hgb', 'reg'),
                engine_weights=(0.40, 0.25, 0.15, 0.20),
            ),
        ]
    return [
        V7MemberConfig(
            name=f'V7_H{horizon}_M1_Cycle_DualBrd',
            horizon=horizon,
            macro_cols=MKT_CYCLE_COLS,
            sub_horizons=(5, 10, 30),
            cdf3=False,
            use_zeff=False,
            hurdle_col=hurdle_col,
        ),
        V7MemberConfig(
            name=f'V7_H{horizon}_M2_Spreads_DualBrd',
            horizon=horizon,
            macro_cols=MKT_SPREADS_COLS,
            sub_horizons=(5, 10, 30),
            cdf3=False,
            use_zeff=False,
            hurdle_col=hurdle_col,
        ),
        V7MemberConfig(
            name=f'V7_H{horizon}_M3_Spreads_CDF3',
            horizon=horizon,
            macro_cols=MKT_SPREADS_COLS,
            sub_horizons=(5, 10, 30),
            cdf3=True,
            use_zeff=True,
            hurdle_col=hurdle_col,
        ),
    ]


@dataclass
class V7PyramidEnsemble:
    """Multi-view log-odds ensemble combining M1 (Cycle), M2 (Spreads), and M3 (Spreads CDF3)."""
    horizon: int
    as_of: pd.Timestamp
    members: list[V7HorizonModel]
    member_weights: list[float]

    @classmethod
    def fit(
        cls,
        panel: pd.DataFrame,
        calendar: pd.DatetimeIndex,
        as_of: pd.Timestamp,
        horizon: int = 30,
        *,
        configs: Sequence[V7MemberConfig] | None = None,
        member_weights: Sequence[float] | None = None,
        hurdle_col: str | None = None,
    ) -> 'V7PyramidEnsemble':
        cfgs = list(configs) if configs is not None else default_v7_member_configs(horizon, hurdle_col=hurdle_col)
        models = [V7HorizonModel.fit(panel, calendar, as_of, cfg) for cfg in cfgs]
        weights = list(member_weights) if member_weights is not None else [1.0 / len(models)] * len(models)
        return cls(horizon=horizon, as_of=pd.Timestamp(as_of), members=models, member_weights=weights)

    def predict_member_probas(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        return {m.config.name: m.predict_proba(df) for m in self.members}

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        z = np.zeros(len(df), dtype=float)
        w_sum = 0.0
        for m, w in zip(self.members, self.member_weights, strict=True):
            z += float(w) * logit(np.clip(m.predict_proba(df), 1e-5, 1.0 - 1e-5))
            w_sum += float(w)
        return np.clip(expit(z / max(w_sum, 1e-8)), 1e-5, 1.0 - 1e-5)
