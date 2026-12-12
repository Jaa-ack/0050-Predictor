"""Unified V4 multi-architecture strategy for the 20:00 four-horizon opening forecast.

Combines horizon-specialized, strictly causal, Fixed-10-isolated diverse model
families via dev-fitted BIN log-odds pooling without touching frozen V1/V2/V3:
  - T+1:  Lean TX+TE structural anchors (V3 ST__B & B ordered 3-class) +
          Lean-B Residual MLP + Lean-B CatBoost (with GenAI US 7-sector vector)
          + optional 19:50 multi-contract TAIFEX evening update.
  - T+5:  Spline-GAM + Decoupled CatBoost + CatBoost MultiQuantile + 3-Factor PhysFloor.
  - T+10: Bagged Residual MLP + Spline-GAM + CatBoost MultiQuantile + Decoupled CatBoost.
  - T+30: Spline-GAM + Decoupled LightGBM + CatBoost MultiQuantile + V3 ST__B+E.

All horizons support zero-parameter full statutory TWSE corporate-action hurdles
(息 + 權 + 權息 via statutory 開盤競價基準 / 除權息前收盤價).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .horizon_structural import (
    EVENING_MARKET_COLS,
    MARKET_BASE_COLS,
    STOCK_CROSS_SECTIONAL_COLS,
    apply_log_odds_pool,
    bin_log_odds_pool,
    horizon_vol_scale,
)
from .horizon_structural_combo import (
    ComboConfig,
    ComboSuite,
    FUTURES_STRUCT_COLS,
    fit_combo_suite,
    predict_combo_suite,
)
import twquant.horizon_v4_lab as v4lab
from .horizon_v4_lab import (
    TF_FUTURES_COLS,
    V4StrategyConfig,
    V4Suite,
    build_v4_strategy_catalog,
    fit_v4_suite,
    predict_v4_suite,
)
from .opening_horizons import HORIZONS
from .universe import TRAINING_TICKERS


V4_TASK = '2000_future_open_above_anchor_close_v4'


def _lean_t1_mkt_cols(cfg: V4StrategyConfig, horizon: int):
    cols = list(MARKET_BASE_COLS) + list(EVENING_MARKET_COLS) + list(FUTURES_STRUCT_COLS)
    if cfg.use_tf_futures:
        cols.extend(TF_FUTURES_COLS)
    return tuple(dict.fromkeys(cols))


def _lean_t1_stk_cols(cfg: V4StrategyConfig, horizon: int):
    cols = list(STOCK_CROSS_SECTIONAL_COLS)
    if cfg.use_genai_features:
        cols.extend(('f_us_sector_align_1d', 'f_overhead_supply_20'))
    return tuple(dict.fromkeys(cols))


def v4_member_specs() -> dict[int, list[tuple[str, str, object]]]:
    """Return horizon-specialized diverse member specs: (name, kind, config).

    Kinds:
      - 'combo': twquant.horizon_structural_combo.ComboConfig
      - 'v4_lean_t1': twquant.horizon_v4_lab.V4StrategyConfig (with Lean-B T+1 selectors)
      - 'v4_full': twquant.horizon_v4_lab.V4StrategyConfig (full V4 feature panel)
    """
    cat = build_v4_strategy_catalog()
    st_b = ComboConfig(
        use_futures_struct=True,
        formulation='student_t_hurdle',
        use_evening=True,
        use_tick_hurdle=True,
        fit_mu_shift=False,
        reconciliation='path_reconciled',
        calibration='temp_climatology',
    )
    ord_b = ComboConfig(
        use_futures_struct=True,
        formulation='ordered_three_class',
        use_evening=True,
        use_tick_hurdle=True,
        fit_mu_shift=False,
        reconciliation='path_reconciled',
        calibration='temp_climatology',
    )
    st_be = ComboConfig(
        use_futures_struct=True,
        use_hetero_weak=True,
        formulation='student_t_hurdle',
        use_evening=True,
        use_tick_hurdle=True,
        fit_mu_shift=False,
        reconciliation='path_reconciled',
        calibration='temp_climatology',
    )
    lean_mlp = V4StrategyConfig(
        name='LeanB_ResidualMLP',
        family='mlp',
        use_tf_futures=False,  # Keep TX+TE clean on Layer-1!
        use_slow_macro=False,
        use_genai_features=True,
        use_downside_regime=False,
        gamma_floor=0.35,
    )
    lean_cb = V4StrategyConfig(
        name='LeanB_CatBoost',
        family='catboost',
        use_tf_futures=False,  # Keep TX+TE clean on Layer-1!
        use_slow_macro=False,
        use_genai_features=True,
        use_downside_regime=False,
        gamma_floor=0.35,
    )

    return {
        1: [
            ('V3_ST_B', 'combo', st_b),
            ('V3_ORD_B', 'combo', ord_b),
            ('LeanB_ResidualMLP', 'v4_lean_t1', lean_mlp),
            ('LeanB_CatBoost', 'v4_lean_t1', lean_cb),
        ],
        5: [
            ('S5_Spline_GAM_Hurdle', 'v4_full', cat['S5_Spline_GAM_Hurdle']),
            ('S3_Decoupled_CatBoost', 'v4_full', cat['S3_Decoupled_CatBoost']),
            ('S7_CatBoost_MultiQuantile', 'v4_full', cat['S7_CatBoost_MultiQuantile']),
            ('S1_3Factor_PhysFloor', 'v4_full', cat['S1_3Factor_PhysFloor']),
        ],
        10: [
            ('S4_Residual_MLP_Bag', 'v4_full', cat['S4_Residual_MLP_Bag']),
            ('S5_Spline_GAM_Hurdle', 'v4_full', cat['S5_Spline_GAM_Hurdle']),
            ('S7_CatBoost_MultiQuantile', 'v4_full', cat['S7_CatBoost_MultiQuantile']),
            ('S3_Decoupled_CatBoost', 'v4_full', cat['S3_Decoupled_CatBoost']),
        ],
        30: [
            ('S5_Spline_GAM_Hurdle', 'v4_full', cat['S5_Spline_GAM_Hurdle']),
            ('S2_Decoupled_LightGBM', 'v4_full', cat['S2_Decoupled_LightGBM']),
            ('S7_CatBoost_MultiQuantile', 'v4_full', cat['S7_CatBoost_MultiQuantile']),
            ('V3_ST_BE', 'combo', st_be),
        ],
    }


def _fit_member_one_horizon(
    kind: str,
    cfg,
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    test_start: pd.Timestamp,
    horizon: int,
):
    if kind == 'combo':
        return fit_combo_suite(frame, calendar, test_start, cfg)
    if kind == 'v4_lean_t1':
        orig_m, orig_s = v4lab._v4_market_cols, v4lab._v4_stock_cols
        try:
            v4lab._v4_market_cols = _lean_t1_mkt_cols
            v4lab._v4_stock_cols = _lean_t1_stk_cols
            tr, cal_df, lh = v4lab._split_fixed_ten_v4(frame, calendar, test_start, horizon, cfg)
            fit_h = v4lab._fit_one_v4_horizon(tr, cal_df, lh, calendar, horizon, cfg)
            return V4Suite(config=cfg, horizons={horizon: fit_h}, calendar=pd.DatetimeIndex(calendar))
        finally:
            v4lab._v4_market_cols, v4lab._v4_stock_cols = orig_m, orig_s
    tr, cal_df, lh = v4lab._split_fixed_ten_v4(frame, calendar, test_start, horizon, cfg)
    fit_h = v4lab._fit_one_v4_horizon(tr, cal_df, lh, calendar, horizon, cfg)
    return V4Suite(config=cfg, horizons={horizon: fit_h}, calendar=pd.DatetimeIndex(calendar))


def _predict_member_one_horizon(
    kind: str,
    fitted,
    rows: pd.DataFrame,
    horizon: int,
    hurdle_map: dict | None = None,
) -> pd.DataFrame:
    if kind == 'combo':
        return predict_combo_suite(fitted, rows, cash_yields=hurdle_map, horizons=(horizon,))
    return predict_v4_suite(fitted, rows, hurdle_map=hurdle_map, horizons=(horizon,))


@dataclass
class V4UnifiedModel:
    """Frozen-ready unified V4 multi-family BIN ensemble model (Fixed-10 fitted)."""

    trained_prior_to: str
    trained_on: tuple[str, ...]
    members_by_horizon: dict[int, list[tuple[str, str, object, float]]]  # (name, kind, fitted, weight)
    bin_weights: dict[str, dict[str, float]]
    dev_member_briers: dict[str, dict[str, float]]
    dev_ensemble_brier: dict[str, float]


def fit_v4_unified(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    dev_folds: list[pd.DatetimeIndex],
    test_start: pd.Timestamp,
) -> tuple[V4UnifiedModel, pd.DataFrame]:
    """Fit BIN weights strictly on Fixed-10 dev folds, then fit final experts prior to test_start."""
    specs = v4_member_specs()
    bin_weights: dict[str, dict[str, float]] = {}
    dev_member_briers: dict[str, dict[str, float]] = {}
    dev_ensemble_brier: dict[str, float] = {}
    members_by_horizon: dict[int, list[tuple[str, str, object, float]]] = {}
    dev_ens_parts = []

    for h in HORIZONS:
        hs = str(h)
        h_specs = specs[h]
        # 1. Collect out-of-fold Fixed-10 dev predictions for each member
        member_dev_dfs: dict[str, pd.DataFrame] = {}
        dev_member_briers[hs] = {}
        for name, kind, cfg in h_specs:
            fold_parts = []
            for days in dev_folds:
                fitted_f = _fit_member_one_horizon(kind, cfg, frame, calendar, days[0], h)
                dev_in = frame.loc[frame['date'].isin(days) & frame['ticker'].isin(TRAINING_TICKERS)].copy()
                p_d = _predict_member_one_horizon(kind, fitted_f, dev_in, h)
                fold_parts.append(p_d)
            df_m = pd.concat(fold_parts, ignore_index=True).sort_values(['date', 'ticker']).reset_index(drop=True)
            member_dev_dfs[name] = df_m
            y_m = df_m['actual_return'].gt(0.0).to_numpy(dtype=float)
            p_m = df_m['probability_up'].to_numpy(dtype=float)
            dev_member_briers[hs][name] = round(float(np.mean((p_m - y_m) ** 2)), 6)

        # 2. Fit correlation-penalized BIN log-odds weights strictly on Fixed-10 dev folds!
        names = [n for n, _, _ in h_specs]
        ref0 = member_dev_dfs[names[0]]
        mat_dev = np.column_stack([member_dev_dfs[n]['probability_up'].to_numpy(dtype=float) for n in names])
        y_dev = ref0['actual_return'].gt(0.0).to_numpy(dtype=float)
        w_h = bin_log_odds_pool(mat_dev, y_dev, corr_penalty=0.22, l2_penalty=0.05)
        bin_weights[hs] = dict(zip(names, [round(float(x), 4) for x in w_h], strict=True))

        p_dev_ens = apply_log_odds_pool(mat_dev, w_h)
        dev_ensemble_brier[hs] = round(float(np.mean((p_dev_ens - y_dev) ** 2)), 6)
        dev_ens_parts.append(
            ref0[['date', 'ticker', 'horizon', 'actual_return']].assign(probability_up=p_dev_ens, threshold=0.5)
        )

        # 3. Fit final experts strictly prior to test_start
        fitted_members = []
        for (name, kind, cfg), w in zip(h_specs, w_h, strict=True):
            fitted_final = _fit_member_one_horizon(kind, cfg, frame, calendar, test_start, h)
            fitted_members.append((name, kind, fitted_final, float(w)))
        members_by_horizon[h] = fitted_members

    model = V4UnifiedModel(
        trained_prior_to=str(pd.Timestamp(test_start).date()),
        trained_on=tuple(TRAINING_TICKERS),
        members_by_horizon=members_by_horizon,
        bin_weights=bin_weights,
        dev_member_briers=dev_member_briers,
        dev_ensemble_brier=dev_ensemble_brier,
    )
    return model, pd.concat(dev_ens_parts, ignore_index=True)


def apply_1950_evening_overlay(
    t1_df: pd.DataFrame,
    rows: pd.DataFrame,
    night_1950_by_date: dict[pd.Timestamp, dict[str, float]],
) -> pd.DataFrame:
    """Apply strictly pre-19:50 multi-contract TAIFEX evening update to T+1 probabilities.

    Expects ``night_1950_by_date[anchor_date]`` with keys:
      - ``ret_tx_intra_night``: TX return from 15:00 open to 19:50 (required)
      - ``ret_tx``: TX return from 13:45 regular close to 19:50
      - ``ret_zef``: Electronics futures return to 19:50 (optional, falls back to ret_tx)
      - ``ret_qff``: TSMC single-stock futures return to 19:50 (optional)
      - ``ret_sxf``, ``ret_unf``: US SOX/Nasdaq TAIFEX night futures (optional)
    """
    if not night_1950_by_date:
        return t1_df.copy()
    meta_cols = [c for c in ('date', 'ticker', 'f_beta_overnight_stab', 'f_beta_overnight', 'f_beta_sector', 'f_overnight_vol_20', 'f_volatility_20') if c in rows.columns]
    merged = t1_df.merge(rows[meta_cols].drop_duplicates(['date', 'ticker']), on=['date', 'ticker'], how='left', validate='one_to_one')
    sig1 = horizon_vol_scale(merged, 1)
    b_col = 'f_beta_overnight_stab' if 'f_beta_overnight_stab' in merged.columns else 'f_beta_overnight'
    beta_on = merged.get(b_col, pd.Series(1.0, index=merged.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    beta_sec = merged.get('f_beta_sector', pd.Series(0.0, index=merged.index)).fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)
    is_2330 = merged['ticker'].eq('2330').to_numpy()

    p_out = merged['probability_up'].to_numpy(dtype=float).copy()
    base_odds = logit(np.clip(p_out, 1e-6, 1.0 - 1e-6))

    for idx, d in enumerate(merged['date']):
        info = night_1950_by_date.get(pd.Timestamp(d))
        if not info:
            continue
        r_intra = info.get('ret_tx_intra_night')
        if r_intra is None or not np.isfinite(r_intra):
            continue
        r_tx = info.get('ret_tx', r_intra)
        r_zef = info.get('ret_zef')
        r_zef = r_tx if (r_zef is None or not np.isfinite(r_zef)) else r_zef
        r_qff = info.get('ret_qff')
        r_qff = r_tx if (r_qff is None or not np.isfinite(r_qff)) else r_qff
        r_sxf = info.get('ret_sxf', 0.0)
        r_unf = info.get('ret_unf', 0.0)
        r_sxf = 0.0 if (r_sxf is None or not np.isfinite(r_sxf)) else r_sxf
        r_unf = 0.0 if (r_unf is None or not np.isfinite(r_unf)) else r_unf
        r_us_semi = 0.5 * r_sxf + 0.5 * r_unf

        delta = (
            beta_on[idx] * r_intra
            + 0.45 * beta_sec[idx] * (r_zef - r_tx)
            + 0.25 * beta_on[idx] * r_us_semi
            + (0.55 * (r_qff - r_tx) if is_2330[idx] else 0.0)
        )
        p_out[idx] = float(expit(base_odds[idx] + np.clip(delta / max(float(sig1[idx]), 0.004), -2.5, 2.5) * 1.15))

    return t1_df.assign(probability_up=np.clip(p_out, 1e-6, 1.0 - 1e-6))


def predict_v4_unified(
    model: V4UnifiedModel,
    rows: pd.DataFrame,
    *,
    hurdle_map: dict | None = None,
    night_1950_by_date: dict[pd.Timestamp, dict[str, float]] | None = None,
    horizons=HORIZONS,
) -> pd.DataFrame:
    """Run unified V4 multi-family inference across all four 20:00 horizons."""
    parts = []
    for h in horizons:
        entries = model.members_by_horizon[h]
        weights = np.asarray([w for _, _, _, w in entries], dtype=float)
        member_dfs = [
            _predict_member_one_horizon(kind, fitted, rows, h, hurdle_map=hurdle_map).sort_values(['date', 'ticker']).reset_index(drop=True)
            for _, kind, fitted, _ in entries
        ]
        mat = np.column_stack([df['probability_up'].to_numpy(dtype=float) for df in member_dfs])
        p_ens = apply_log_odds_pool(mat, weights)
        df_h = member_dfs[0].assign(probability_up=np.clip(p_ens, 1e-6, 1.0 - 1e-6), threshold=0.5)
        if h == 1 and night_1950_by_date:
            df_h = apply_1950_evening_overlay(df_h, rows, night_1950_by_date)
        parts.append(df_h)
    return pd.concat(parts, ignore_index=True)
