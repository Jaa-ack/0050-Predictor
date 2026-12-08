"""V6 Domain-Decoupled Fixed-10 Specialist Engine (`specialist_decoupled.py`).

Combines the two empirical breakthroughs discovered in V5 & Specialist Run-01:
  1. Low-variance 10-stock Fixed-10 Decoupled Layer-1 (Market + Dedicated Financial/Tech
     Sector Expectation) + Layer-2 (Cross-Sectional Economic Residual, target-sector upweighted).
  2. Full 2015-2026 statutory ex-dividend/ex-rights physical hurdles applied uniformly during
     training (economic total return r_econ = r_raw + hurdle), multi-regime 504d calibration,
     dev folds, and out-of-sample inference, plus newly acquired UTC-gated Global Bond/Yield/FX/
     Insurer/AI-Chain macro, T-1 Valuation (PBR/DY/PER), T-1 Foreign Shareholding, TXO Skew,
     SBL T-1, and Statutory M+1 11th Monthly Revenue.

Strictly Fixed-10 isolated (all scalers, embedders, Layer-1/2 models, calibrators, and BIN
ensemble weights are fitted ONLY on TRAINING_TICKERS).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, ndtr, stdtr
from sklearn.linear_model import Ridge

from .horizon_next.validation import SEED, fixed_rows, mature_before, uniqueness
from .horizon_structural import (
    EVENING_MARKET_COLS,
    FIXED_FIN,
    FIXED_TECH,
    MARKET_BASE_COLS,
    STOCK_CROSS_SECTIONAL_COLS,
    _Scaler,
    _eligible_cols,
    _fixed_ten_groups,
    _student_t_up_prob,
    horizon_vol_scale,
)
from .horizon_structural_combo import (
    DOWNSIDE_MARKET_COLS,
    FUTURES_STRUCT_COLS,
    HETERO_STOCK_COLS,
    MICRO_PLUS_COLS,
    SLOW_MARKET_COLS,
    SLOW_STOCK_COLS,
    _fit_huber_or_ridge,
    _mild_group_dro_fit,
)
from .horizon_v4_lab import GENAI_STOCK_COLS, REGIME_EXTRA_MARKET_COLS, TF_FUTURES_COLS, _SplineGAM
from .horizon_v5 import V5_GOAL_MARKET_COLS, V5_GOAL_MONO_MARKET, V5_GOAL_MONO_STOCK, V5_GOAL_STOCK_COLS
from .horizon_v5_opt import (
    V5_AFFINITY_EMB_COLS,
    V5_ASIA_NVDA_MACRO_COLS,
    V5_FLOW_MICRO_COLS,
    V5_FUTURES_TERM_COLS,
    V5CausalEmbedder,
    _MonoCatBoost,
    _MonoLGBM,
)
from .horizon_v5_sources import REV_MARKET_COLS, REV_STOCK_COLS, SBL_MARKET_COLS, SBL_STOCK_COLS, TXO_MARKET_COLS
from .specialist_75 import SPEC_MONO_SIGNS, build_horizon_hurdle_series
from .universe import TRAINING_TICKERS


FIN_DOMAIN_MKT_COLS = (
    'f_spec_fin_r5', 'f_spec_fin_r10', 'f_spec_fin_r20',
    'f_spec_fin_ma20', 'f_spec_fin_ma60', 'f_spec_fin_ma120',
    'f_spec_fin_fast5_ewm', 'f_spec_fin_fast10_ewm', 'f_spec_fin_fast10_up',
    'f_dom_tlt_r5', 'f_dom_tlt_r20', 'f_dom_tlt_ma60',
    'f_dom_lqd_r20', 'f_dom_credit_spread_r20',
    'f_dom_us10y_lvl', 'f_dom_us10y_chg5', 'f_dom_us10y_chg20',
    'f_dom_yc_10_3m', 'f_dom_yc_10_3m_chg20', 'f_dom_yc_30_5',
    'f_dom_usdtwd_r5', 'f_dom_usdtwd_r20', 'f_dom_usdtwd_ma60', 'f_dom_usdtwd_vol20',
    'f_dom_insurer_oci_5d', 'f_dom_insurer_oci_20d',
    'f_dom_us_ins_r5', 'f_dom_us_ins_r10', 'f_dom_us_ins_r20', 'f_dom_us_ins_ma60',
    'f_dom_us_bank_r5', 'f_dom_us_bank_r10', 'f_dom_us_bank_r20',
    'f_dom_jp_ins_r5', 'f_dom_jp_ins_r20', 'f_dom_jp_ins_ma60',
    'f_spec_cal_sin', 'f_spec_cal_cos',
)

TECH_DOMAIN_MKT_COLS = (
    'f_dom_ai_chain_r5', 'f_dom_ai_chain_r10', 'f_dom_ai_chain_r20', 'f_dom_ai_chain_ma60',
    'f_dom_avgo_r10', 'f_dom_avgo_ma60', 'f_dom_anet_r10', 'f_dom_anet_ma60',
    'f_dom_sox_r10', 'f_dom_sox_ma60', 'f_dom_us10y_chg20', 'f_dom_usdtwd_r20',
    'f_spec_cal_sin', 'f_spec_cal_cos',
)

DOMAIN_STOCK_EXTRA_COLS = (
    'f_val_pbr', 'f_val_pbr_z60', 'f_val_pbr_z252', 'f_val_pbr_chg20',
    'f_val_dy', 'f_val_dy_z252', 'f_val_ey_z252',
    'f_fshare_ratio', 'f_fshare_chg5', 'f_fshare_chg20', 'f_fshare_chg60', 'f_fshare_z60',
    'f_spec_ma20_dist', 'f_spec_ma120_dist', 'f_spec_ma_stack',
    'f_spec_macd_hist', 'f_spec_rsi14', 'f_spec_don60', 'f_spec_er20',
    'f_spec_obv20', 'f_spec_own_mat5_ewm', 'f_spec_own_mat10_ewm', 'f_spec_own_mat10_up',
    'f_spec_rel_fin_10', 'f_spec_rel_fin_20',
)

DECOUPLED_MONO_MKT = {
    **V5_GOAL_MONO_MARKET,
    **{k: v for k, v in SPEC_MONO_SIGNS.items() if k.startswith(('f_spec_fin_', 'f_dom_', 'f_txo_', 'f_mkt_', 'f_v5_'))},
    'f_dom_us_ins_r10': 1,
    'f_dom_us_ins_r20': 1,
    'f_dom_us_bank_r10': 1,
    'f_dom_us_bank_r20': 1,
    'f_dom_jp_ins_r20': 1,
    'f_dom_ai_chain_r20': 1,
}

DECOUPLED_MONO_STK = {
    **V5_GOAL_MONO_STOCK,
    **{k: v for k, v in SPEC_MONO_SIGNS.items() if k.startswith(('f_spec_', 'f_fshare_', 'f_val_', 'f_sbl_', 'f_rev_'))},
}


@dataclass(frozen=True)
class DecoupledSpecConfig:
    name: str
    family: str  # mono_lgbm | mono_catboost | spline_gam | emb_knn | direct_cat_fin | huber_dro
    domain_mode: str = 'financial'  # financial | tech
    training_days: int = 1512
    calibration_days: int = 504
    min_feature_days: int = 63
    use_domain_features: bool = True
    target_upweight: float = 2.5
    sector_upweight: float = 1.6
    calibrate_on_target_sector: bool = True
    regime_balanced: bool = True
    clim_cap: float = 0.25


def build_decoupled_specialist_catalog(domain_mode: str = 'financial') -> dict[str, DecoupledSpecConfig]:
    """Return 6 complementary Fixed-10 Decoupled Domain Specialist architectures."""
    return {
        'D1_Decoupled_MonoLGBM_1512': DecoupledSpecConfig(
            name='D1_Decoupled_MonoLGBM_1512', family='mono_lgbm', domain_mode=domain_mode,
            training_days=1512, calibration_days=504, use_domain_features=True,
            target_upweight=2.8, sector_upweight=1.8, calibrate_on_target_sector=True,
        ),
        'D2_Decoupled_MonoLGBM_2520': DecoupledSpecConfig(
            name='D2_Decoupled_MonoLGBM_2520', family='mono_lgbm', domain_mode=domain_mode,
            training_days=2520, calibration_days=504, use_domain_features=True,
            target_upweight=2.5, sector_upweight=1.6, calibrate_on_target_sector=True,
        ),
        'D3_Decoupled_SplineGAM_DRO': DecoupledSpecConfig(
            name='D3_Decoupled_SplineGAM_DRO', family='spline_gam', domain_mode=domain_mode,
            training_days=1512, calibration_days=504, use_domain_features=True,
            target_upweight=2.5, sector_upweight=1.6, calibrate_on_target_sector=True,
        ),
        'D4_Decoupled_MonoCatBoost': DecoupledSpecConfig(
            name='D4_Decoupled_MonoCatBoost', family='mono_catboost', domain_mode=domain_mode,
            training_days=1512, calibration_days=504, use_domain_features=True,
            target_upweight=2.8, sector_upweight=1.8, calibrate_on_target_sector=True,
        ),
        'D5_Decoupled_EmbKNN_Domain': DecoupledSpecConfig(
            name='D5_Decoupled_EmbKNN_Domain', family='emb_knn', domain_mode=domain_mode,
            training_days=1512, calibration_days=504, use_domain_features=True,
            calibrate_on_target_sector=True,
        ),
        'D6_Decoupled_Huber_DRO': DecoupledSpecConfig(
            name='D6_Decoupled_Huber_DRO', family='huber_dro', domain_mode=domain_mode,
            training_days=1512, calibration_days=504, use_domain_features=True,
            target_upweight=3.0, sector_upweight=1.8, calibrate_on_target_sector=True,
        ),
    }


def _dec_mkt_cols(cfg: DecoupledSpecConfig, horizon: int) -> tuple[str, ...]:
    use_sbl = horizon in (5, 10)
    cols = (
        list(MARKET_BASE_COLS) + list(EVENING_MARKET_COLS) + list(FUTURES_STRUCT_COLS)
        + list(TF_FUTURES_COLS) + list(V5_FUTURES_TERM_COLS) + list(V5_ASIA_NVDA_MACRO_COLS)
        + list(SLOW_MARKET_COLS) + list(DOWNSIDE_MARKET_COLS) + list(REGIME_EXTRA_MARKET_COLS)
        + ['f_f10_dealer_hedge_5d'] + list(V5_GOAL_MARKET_COLS) + list(TXO_MARKET_COLS) + list(REV_MARKET_COLS)
    )
    if use_sbl:
        cols.extend(SBL_MARKET_COLS)
    if cfg.use_domain_features:
        cols.extend(FIN_DOMAIN_MKT_COLS if cfg.domain_mode == 'financial' else TECH_DOMAIN_MKT_COLS)
    return tuple(dict.fromkeys(cols))


def _dec_stk_cols(cfg: DecoupledSpecConfig, horizon: int) -> tuple[str, ...]:
    use_sbl = horizon in (5, 10)
    cols = (
        list(STOCK_CROSS_SECTIONAL_COLS) + list(MICRO_PLUS_COLS) + list(HETERO_STOCK_COLS)
        + list(SLOW_STOCK_COLS) + list(GENAI_STOCK_COLS) + list(V5_FLOW_MICRO_COLS[:4])
        + list(V5_AFFINITY_EMB_COLS) + list(V5_GOAL_STOCK_COLS[:5]) + list(REV_STOCK_COLS)
    )
    if use_sbl:
        cols.extend(SBL_STOCK_COLS)
    if cfg.use_domain_features:
        cols.extend(DOMAIN_STOCK_EXTRA_COLS)
    return tuple(dict.fromkeys(cols))


def _dec_regime_weights(df: pd.DataFrame, base_w: np.ndarray, y_bin: np.ndarray, domain_mode: str) -> np.ndarray:
    col = 'f_spec_fin_ma60' if (domain_mode == 'financial' and 'f_spec_fin_ma60' in df.columns) else 'f_mkt_ma60_dist'
    ma60 = df.get(col, pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy(dtype=float)
    is_bear = (ma60 < -0.01).astype(int)
    y_i = (y_bin > 0.5).astype(int)
    strata = is_bear * 2 + y_i
    w = base_w.copy()
    tot = float(np.sum(w))
    for s in (0, 1, 2, 3):
        mask = strata == s
        if mask.sum() < 20:
            continue
        frac = float(np.sum(w[mask])) / max(tot, 1e-8)
        w[mask] *= np.clip(math.sqrt(0.25 / max(frac, 0.025)), 0.65, 1.90)
    return w / max(float(np.mean(w)), 1e-8)


@dataclass
class DecoupledSpecFit:
    target_ticker: str
    horizon: int
    config: DecoupledSpecConfig
    prior: float
    bull_clim_mu: float
    bear_clim_mu: float
    embedder: V5CausalEmbedder
    mkt_scaler: _Scaler | None = None
    mkt_cols: tuple[str, ...] = ()
    mkt_model: object = None
    fin_model: object = None  # Dedicated Financial-Sector Layer-1 model!
    sec_model: object = None
    mkt_scale: float = 0.02
    fin_scale: float = 0.02
    sec_scale: float = 0.01
    mkt_sigma: float = 0.02
    fin_sigma: float = 0.02
    sec_sigma: float = 0.01
    mkt_vol_med: float = 0.01
    stock_scaler: _Scaler | None = None
    stock_cols: tuple[str, ...] = ()
    stock_model: object = None
    stock_sigma: float = 1.0
    # kNN memory
    knn_vectors: np.ndarray | None = None
    knn_econ_returns: np.ndarray | None = None
    knn_sigma0: np.ndarray | None = None
    knn_temp: float = 0.15
    # Target-sector calibration parameters
    fin_blend_w: float = 0.65  # How much dedicated Financial-Layer1 vs General Market-Layer1!
    gamma_up: float = 0.5
    scale_mult: float = 1.0
    nu: float = 8.0
    bear_regime_shift: float = 0.0
    fast_drift_w: float = 0.0
    climatology_w: float = 0.0
    temperature: float = 1.0
    platt_b: float = 0.0
    cal_brier: float = np.nan


def _dec_knn_vec(embedder: V5CausalEmbedder, rows: pd.DataFrame, domain_mode: str) -> np.ndarray:
    gmm_p, kpca = embedder.transform_market(rows)
    seq_e = embedder.transform_sequence(rows)
    f_cols = ['f_v5_fast5_ret', 'f_v5_stock_ma60_dist', 'f_txo_skew_z20']
    if domain_mode == 'financial':
        f_cols += ['f_spec_fin_ma60', 'f_spec_fin_fast10_ewm', 'f_dom_yc_30_5', 'f_dom_us_ins_r20', 'f_val_pbr_z60', 'f_fshare_chg20']
    else:
        f_cols += ['f_dom_ai_chain_r20', 'f_dom_ai_chain_ma60', 'f_rev_yoy', 'f_val_pbr_z60', 'f_fshare_chg20']
    extra = np.column_stack([
        np.clip(rows.get(c, pd.Series(0.0, index=rows.index)).fillna(0.0).to_numpy(dtype=float), -4.0, 4.0)
        for c in f_cols
    ])
    mat = np.hstack([1.5 * gmm_p[:, :4], 0.7 * kpca, 0.7 * seq_e, 0.9 * extra])
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-6)


def _dec_assemble_mkt(fit: DecoupledSpecFit, rows: pd.DataFrame) -> np.ndarray:
    xm = fit.mkt_scaler.transform(rows)
    gmm_p, kpca = fit.embedder.transform_market(rows)
    return np.hstack([xm, gmm_p, kpca])


def _dec_assemble_stk(fit: DecoupledSpecFit, rows: pd.DataFrame) -> np.ndarray:
    xs = fit.stock_scaler.transform(rows)
    seq_e = fit.embedder.transform_sequence(rows)
    gmm_p, _ = fit.embedder.transform_market(rows)
    return np.hstack([xs, seq_e, gmm_p[:, :2]])


def _dec_bear_signal(fit: DecoupledSpecFit, rows: pd.DataFrame) -> np.ndarray:
    gmm_p, _ = fit.embedder.transform_market(rows)
    p_bear = gmm_p[:, 0]
    ma_col = 'f_spec_fin_ma60' if (fit.config.domain_mode == 'financial' and 'f_spec_fin_ma60' in rows.columns) else 'f_mkt_ma60_dist'
    f_col = 'f_spec_fin_fast10_ewm' if (fit.config.domain_mode == 'financial' and 'f_spec_fin_fast10_ewm' in rows.columns) else 'f_v5_fast5_ret'
    ma_neg = (-rows.get(ma_col, pd.Series(0.0, index=rows.index)).fillna(0.0)).clip(0.0, 0.25).to_numpy(dtype=float) / 0.05
    f_neg = (-rows.get(f_col, pd.Series(0.0, index=rows.index)).fillna(0.0)).clip(0.0, 0.15).to_numpy(dtype=float) / 0.03
    skew_z = rows.get('f_txo_skew_z20', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 3.0).to_numpy(dtype=float) * 0.25
    return p_bear + 0.50 * ma_neg + 0.50 * f_neg + 0.20 * skew_z


def _dec_raw_moments(fit: DecoupledSpecFit, rows: pd.DataFrame, fin_blend_w: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    h = fit.horizon
    fw = fit.fin_blend_w if fin_blend_w is None else fin_blend_w
    sigma0 = horizon_vol_scale(rows, h)
    beta_m = rows.get('f_beta_shrunk', pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    beta_s = rows.get('f_beta_sector', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)

    xm = _dec_assemble_mkt(fit, rows)
    mu_m = fit.mkt_model.predict(xm) * fit.mkt_scale
    mu_s = fit.sec_model.predict(xm) * fit.sec_scale
    if fit.config.domain_mode == 'financial' and fit.fin_model is not None:
        mu_fin = fit.fin_model.predict(xm) * fit.fin_scale
        layer1_mu = fw * mu_fin + (1.0 - fw) * (beta_m * mu_m + beta_s * mu_s)
        base_l1_sig = fw * fit.fin_sigma + (1.0 - fw) * math.hypot(fit.mkt_sigma, 0.5 * fit.sec_sigma)
    else:
        layer1_mu = beta_m * mu_m + beta_s * mu_s
        base_l1_sig = math.hypot(fit.mkt_sigma, 0.5 * fit.sec_sigma)

    bear_sig = _dec_bear_signal(fit, rows)
    if fit.bear_regime_shift > 0.0:
        layer1_mu = layer1_mu - fit.bear_regime_shift * bear_sig * (0.75 * base_l1_sig)

    mkt_vol_now = rows.get('f_market_vol_20', pd.Series(fit.mkt_vol_med, index=rows.index)).fillna(fit.mkt_vol_med).to_numpy(dtype=float)
    vol_ratio = np.clip(mkt_vol_now / max(fit.mkt_vol_med, 1e-4), 0.55, 2.2)
    sig_l1 = base_l1_sig * vol_ratio

    xs = _dec_assemble_stk(fit, rows)
    mu_z = fit.stock_model.predict(xs)
    mu = layer1_mu + sigma0 * mu_z
    sig = np.sqrt(sig_l1 ** 2 + (sigma0 * fit.stock_sigma) ** 2)
    return mu, np.maximum(sig, 1e-4)


def _dec_predict_prob(fit: DecoupledSpecFit, rows: pd.DataFrame, hurdle: np.ndarray) -> np.ndarray:
    tick = rows.get('f_tick_pct', pd.Series(0.002, index=rows.index)).fillna(0.002).to_numpy(dtype=float)
    total_h = hurdle + fit.gamma_up * tick

    if fit.config.family == 'emb_knn' and fit.knn_vectors is not None and fit.knn_econ_returns is not None:
        q_vecs = _dec_knn_vec(fit.embedder, rows, fit.config.domain_mode)
        sigma0 = horizon_vol_scale(rows, fit.horizon)
        k_top = min(75, len(fit.knn_vectors))
        p_raw = np.empty(len(rows), dtype=float)
        mem_v = fit.knn_vectors.T
        mem_z = fit.knn_econ_returns / np.maximum(fit.knn_sigma0, 1e-4)
        for start in range(0, len(rows), 512):
            end = min(len(rows), start + 512)
            sims = q_vecs[start:end] @ mem_v
            top_idx = np.argpartition(sims, -k_top, axis=1)[:, -k_top:]
            top_sim = np.take_along_axis(sims, top_idx, axis=1)
            w = np.exp((top_sim - np.max(top_sim, axis=1, keepdims=True)) / max(fit.knn_temp, 0.04))
            w = w / np.sum(w, axis=1, keepdims=True)
            nbr_econ = mem_z[top_idx] * sigma0[start:end, None]
            hits = (nbr_econ > total_h[start:end, None]).astype(float)
            p_raw[start:end] = np.sum(w * hits, axis=1)
        p_raw = np.clip(p_raw, 1e-4, 1.0 - 1e-4)
        p_t = expit(logit(p_raw) / fit.temperature + fit.platt_b)
        return np.clip((1.0 - fit.climatology_w) * p_t + fit.climatology_w * fit.prior, 1e-6, 1.0 - 1e-6)

    mu_raw, sig = _dec_raw_moments(fit, rows)
    gmm_p, _ = fit.embedder.transform_market(rows)
    p_bear = np.clip(gmm_p[:, 0], 0.0, 1.0)
    reg_clim = (1.0 - p_bear) * fit.bull_clim_mu + p_bear * fit.bear_clim_mu
    f_col = 'f_spec_fin_fast10_ewm' if (fit.config.domain_mode == 'financial' and 'f_spec_fin_fast10_ewm' in rows.columns) else 'f_v5_fast5_ret'
    if fit.fast_drift_w > 0.0 and f_col in rows.columns:
        scale_f = 1.0 if 'fast10' in f_col else math.sqrt(fit.horizon / 5.0)
        f_val = rows[f_col].fillna(0.0).to_numpy(dtype=float) * scale_f
        reg_clim = (1.0 - fit.fast_drift_w) * reg_clim + fit.fast_drift_w * f_val
    mu = (1.0 - fit.climatology_w) * mu_raw + fit.climatology_w * reg_clim
    p0 = _student_t_up_prob(mu, sig, total_h, fit.scale_mult * fit.temperature, fit.nu, 1.0)
    return np.clip(expit(logit(np.clip(p0, 1e-6, 1.0 - 1e-6)) + fit.platt_b), 1e-6, 1.0 - 1e-6)


def fit_decoupled_specialist(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    target_ticker: str,
    horizon: int,
    test_start: pd.Timestamp,
    cfg: DecoupledSpecConfig,
    actions_df: pd.DataFrame,
) -> DecoupledSpecFit:
    """Fit a strictly Fixed-10 Decoupled Domain Specialist targeting ``target_ticker`` at ``horizon``."""
    if target_ticker not in TRAINING_TICKERS:
        raise ValueError(f'Target ticker {target_ticker} must belong to immutable TRAINING_TICKERS!')

    cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]'))
    pos = cal.get_loc(pd.Timestamp(test_start))
    core = fixed_rows(frame).copy()
    core['actual_return'] = core[f'return_{horizon}']
    core['target_date'] = core[f'target_date_{horizon}']
    core['label_available_at'] = core[f'label_available_at_{horizon}']
    core = core.dropna(subset=['actual_return', 'target_date']).copy()

    # Exact 2015-2026 statutory hurdles for ALL Fixed-10 stocks (economic total return!)
    hurdle_all = np.zeros(len(core), dtype=float)
    for tk in TRAINING_TICKERS:
        m = core['ticker'].eq(tk).to_numpy()
        if m.any():
            hurdle_all[m] = build_horizon_hurdle_series(core.loc[m, 'date'], core.loc[m, 'target_date'], tk, actions_df)
    core['f_spec_hurdle'] = hurdle_all
    core['econ_return'] = core['actual_return'] + hurdle_all

    def _win(boundary_idx: int, count: int):
        stop = boundary_idx - horizon
        start = max(0, stop - count)
        days = cal[start:stop]
        ok = core['date'].isin(days) & mature_before(core, cal[boundary_idx])
        return start, core.loc[ok].sort_values(['date', 'ticker']).copy()

    cal_days = min(cfg.calibration_days, max(126, (pos - horizon) // 3))
    cal_start, cal_all = _win(pos, cal_days)
    _, train = _win(cal_start, cfg.training_days)

    # Calibration subset: target sector (2881+2891 for financial, target+tech for tech) with target upweighted 2:1!
    sector_tks = FIXED_FIN if cfg.domain_mode == 'financial' else FIXED_TECH
    cal_df = cal_all.loc[cal_all['ticker'].isin(sector_tks)].copy() if cfg.calibrate_on_target_sector else cal_all.copy()
    if len(cal_df) < 100:
        cal_df = cal_all.copy()

    u_w = np.asarray(uniqueness(train[['date', 'ticker', 'target_date']], cal), dtype=float)
    t_mult = np.where(
        train['ticker'].eq(target_ticker).to_numpy(), cfg.target_upweight,
        np.where(train['ticker'].isin(sector_tks).to_numpy(), cfg.sector_upweight, 1.0),
    )
    base_sw = u_w * t_mult
    base_sw = base_sw / max(float(np.mean(base_sw)), 1e-8)

    r_econ = train['econ_return'].to_numpy(dtype=float)
    y_bin = train['actual_return'].gt(0.0).to_numpy(dtype=float)
    sw = _dec_regime_weights(train, base_sw, y_bin, cfg.domain_mode) if cfg.regime_balanced else base_sw
    prior = float((np.dot(base_sw, y_bin) + 1.0) / (base_sw.sum() + 2.0))

    # Bull vs Bear economic climatology strictly on target sector of train!
    sec_tr = train.loc[train['ticker'].isin(sector_tks)]
    ma_c = 'f_spec_fin_ma60' if (cfg.domain_mode == 'financial' and 'f_spec_fin_ma60' in sec_tr.columns) else 'f_mkt_ma60_dist'
    ma_v = sec_tr.get(ma_c, pd.Series(0.0, index=sec_tr.index)).fillna(0.0).to_numpy(dtype=float)
    r_sc = np.clip(sec_tr['econ_return'].to_numpy(dtype=float), -0.25, 0.25)
    b_mask = ma_v < -0.015
    bull_clim = float(np.mean(r_sc[~b_mask])) if (~b_mask).sum() >= 30 else float(np.mean(r_sc))
    bear_clim = min(float(np.mean(r_sc[b_mask])) if b_mask.sum() >= 30 else 0.0, min(0.0, bull_clim))

    embedder = V5CausalEmbedder.fit(
        train, min_feature_days=cfg.min_feature_days,
        use_txo=True, use_sbl=(horizon in (5, 10)), use_rev=True,
    )
    fit = DecoupledSpecFit(
        target_ticker=target_ticker, horizon=horizon, config=cfg,
        prior=prior, bull_clim_mu=bull_clim, bear_clim_mu=bear_clim, embedder=embedder,
    )

    y_cal = cal_df['actual_return'].gt(0.0).to_numpy(dtype=float)
    h_cal = cal_df['f_spec_hurdle'].to_numpy(dtype=float)
    cal_u = np.asarray(uniqueness(cal_df[['date', 'ticker', 'target_date']], cal), dtype=float)
    cal_tw = np.where(cal_df['ticker'].eq(target_ticker).to_numpy(), 2.5, 1.0)
    cal_w = cal_u * cal_tw
    cal_w = cal_w / max(float(np.mean(cal_w)), 1e-8)

    # Special case: Multi-Regime Domain Embedding kNN
    if cfg.family == 'emb_knn':
        mem_df = train.loc[train['ticker'].isin(sector_tks)].copy() if len(train.loc[train['ticker'].isin(sector_tks)]) >= 400 else train
        fit.knn_vectors = _dec_knn_vec(embedder, mem_df, cfg.domain_mode)
        fit.knn_econ_returns = mem_df['econ_return'].to_numpy(dtype=float)
        fit.knn_sigma0 = horizon_vol_scale(mem_df, horizon)
        best_k = (np.inf, 0.15, 1.0, 0.0, 0.0)
        for kt in (0.08, 0.15, 0.28):
            fit.knn_temp, fit.temperature, fit.climatology_w, fit.platt_b = kt, 1.0, 0.0, 0.0
            p0 = _dec_predict_prob(fit, cal_df, h_cal)
            odds = logit(np.clip(p0, 1e-5, 1.0 - 1e-5))
            def obj_k(params):
                lt, pb = params
                pt = expit(odds / math.exp(lt) + pb)
                return float(np.average((pt - y_cal) ** 2, weights=cal_w)) + 0.01 * (lt ** 2 + pb ** 2)
            rk = minimize(obj_k, [0.0, 0.0], method='L-BFGS-B', bounds=[(-0.6, 1.2), (-0.5, 0.5)])
            if rk.fun < best_k[0]:
                best_k = (float(rk.fun), kt, float(math.exp(rk.x[0])), 0.0, float(rk.x[1]))
        fit.knn_temp, fit.temperature, fit.climatology_w, fit.platt_b = best_k[1], best_k[2], best_k[3], best_k[4]
        fit.cal_brier = float(np.mean((_dec_predict_prob(fit, cal_df, h_cal) - y_cal) ** 2))
        return fit

    # --- Layer 1: Day-Level Market + Dedicated Financial Sector Economic Return ---
    day_df = train.drop_duplicates('date').sort_values('date').copy()
    mkt_cols = _eligible_cols(day_df, _dec_mkt_cols(cfg, horizon), cfg.min_feature_days)
    mkt_t = train.groupby('date')['econ_return'].mean().reindex(day_df['date']).to_numpy(dtype=float)
    tech_t = train.loc[train['ticker'].isin(FIXED_TECH)].groupby('date')['econ_return'].mean()
    fin_t = train.loc[train['ticker'].isin(FIXED_FIN)].groupby('date')['econ_return'].mean()
    fin_arr = fin_t.reindex(day_df['date']).fillna(pd.Series(mkt_t, index=day_df['date'])).to_numpy(dtype=float)
    sec_t = (tech_t - fin_t).reindex(day_df['date']).fillna(0.0).to_numpy(dtype=float)

    day_u = np.asarray(uniqueness(day_df[['date', 'ticker', 'target_date']], cal), dtype=float)
    day_w = day_u / max(float(np.mean(day_u)), 1e-8)
    if cfg.regime_balanced:
        day_w = _dec_regime_weights(day_df, day_w, (fin_arr > 0.0 if cfg.domain_mode == 'financial' else mkt_t > 0.0).astype(float), cfg.domain_mode)

    mkt_vol_med = float(np.nanmedian(day_df['f_market_vol_20'].to_numpy(dtype=float)))
    fit.mkt_vol_med = mkt_vol_med if np.isfinite(mkt_vol_med) and mkt_vol_med > 1e-4 else 0.01

    m_scaler = _Scaler.fit(day_df, mkt_cols)
    fit.mkt_scaler, fit.mkt_cols = m_scaler, mkt_cols
    xm = _dec_assemble_mkt(fit, day_df)
    alpha_m = max(30.0, 40.0 * float(horizon) * max(1.0, xm.shape[1] / 12.0))

    fit.mkt_scale = max(float(np.sqrt(np.average(mkt_t ** 2, weights=day_w))), 0.002)
    fit.fin_scale = max(float(np.sqrt(np.average(fin_arr ** 2, weights=day_w))), 0.002)
    fit.sec_scale = max(float(np.sqrt(np.average(sec_t ** 2, weights=day_w))), 0.001)
    ym_std = np.clip(mkt_t / fit.mkt_scale, -5.0, 5.0)
    yf_std = np.clip(fin_arr / fit.fin_scale, -5.0, 5.0)
    ys_std = np.clip(sec_t / fit.sec_scale, -5.0, 5.0)

    mono_m = [DECOUPLED_MONO_MKT.get(c, 0) for c in mkt_cols] + [-1, 0, 0, 1, 0] + [0] * 6

    def _fit_l1(y_s):
        if cfg.family == 'mono_lgbm':
            return _MonoLGBM.fit(xm, y_s, day_w, mono_m, max_depth=2, n_est=100)
        if cfg.family == 'mono_catboost':
            return _MonoCatBoost.fit(xm, y_s, day_w, mono_m, depth=3, iters=120)
        if cfg.family == 'spline_gam':
            return _SplineGAM.fit(xm, y_s, day_w, alpha_m)
        return _fit_huber_or_ridge(xm, y_s, day_w, alpha_m)

    fit.mkt_model = _fit_l1(ym_std)
    fit.fin_model = _fit_l1(yf_std) if cfg.domain_mode == 'financial' else None
    fit.sec_model = Ridge(alpha=alpha_m * 1.5, fit_intercept=False).fit(xm, ys_std, sample_weight=day_w)

    res_m = mkt_t - fit.mkt_model.predict(xm) * fit.mkt_scale
    fit.mkt_sigma = max(float(np.sqrt(np.average(res_m ** 2, weights=day_w))), 0.002 * math.sqrt(horizon))
    if fit.fin_model is not None:
        res_f = fin_arr - fit.fin_model.predict(xm) * fit.fin_scale
        fit.fin_sigma = max(float(np.sqrt(np.average(res_f ** 2, weights=day_w))), 0.002 * math.sqrt(horizon))
    res_s = sec_t - fit.sec_model.predict(xm) * fit.sec_scale
    fit.sec_sigma = max(float(np.sqrt(np.average(res_s ** 2, weights=day_w))), 0.001 * math.sqrt(horizon))

    # --- Layer 2: Cross-Sectional Economic Residual on All Fixed-10 Stocks ---
    day_m_map = pd.Series(mkt_t, index=day_df['date'])
    day_f_map = pd.Series(fin_arr, index=day_df['date'])
    day_s_map = pd.Series(sec_t, index=day_df['date'])
    bm = train['f_beta_shrunk'].fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    bs = train['f_beta_sector'].fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)
    if cfg.domain_mode == 'financial':
        is_f = train['ticker'].isin(FIXED_FIN).to_numpy()
        l1_tr = np.where(is_f, train['date'].map(day_f_map).to_numpy(dtype=float), bm * train['date'].map(day_m_map).to_numpy(dtype=float) + bs * train['date'].map(day_s_map).to_numpy(dtype=float))
    else:
        l1_tr = bm * train['date'].map(day_m_map).to_numpy(dtype=float) + bs * train['date'].map(day_s_map).to_numpy(dtype=float)
    sigma0_tr = horizon_vol_scale(train, horizon)
    z_target = np.clip((r_econ - l1_tr) / sigma0_tr, -6.0, 6.0)

    stock_cols = _eligible_cols(train, _dec_stk_cols(cfg, horizon), cfg.min_feature_days)
    s_scaler = _Scaler.fit(train, stock_cols)
    fit.stock_scaler, fit.stock_cols = s_scaler, stock_cols
    xs = _dec_assemble_stk(fit, train)
    alpha_s = max(40.0, 55.0 * math.sqrt(float(horizon)) * max(1.0, xs.shape[1] / 24.0))
    mono_s = [DECOUPLED_MONO_STK.get(c, 0) for c in stock_cols] + [0] * 8

    if cfg.family == 'mono_lgbm':
        s_model = _MonoLGBM.fit(xs, z_target, sw, mono_s, max_depth=3, n_est=120)
    elif cfg.family == 'mono_catboost':
        s_model = _MonoCatBoost.fit(xs, z_target, sw, mono_s, depth=4, iters=150)
    elif cfg.family == 'spline_gam':
        s_model = _SplineGAM.fit(xs, z_target, sw, alpha_s)
    else:
        s_model, _ = _mild_group_dro_fit(xs, z_target, sw, _fixed_ten_groups(train), alpha_s)

    fit.stock_model = s_model
    res_z = z_target - s_model.predict(xs)
    fit.stock_sigma = max(float(np.sqrt(np.average(res_z ** 2, weights=sw))), 0.25)

    # --- Multi-Regime 504d Target-Sector Calibration ---
    tick_cal = cal_df.get('f_tick_pct', pd.Series(0.002, index=cal_df.index)).fillna(0.002).to_numpy(dtype=float)
    gmm_cal, _ = embedder.transform_market(cal_df)
    p_bear_cal = np.clip(gmm_cal[:, 0], 0.0, 1.0)
    reg_clim_base = (1.0 - p_bear_cal) * bull_clim + p_bear_cal * bear_clim
    f_col = 'f_spec_fin_fast10_ewm' if (cfg.domain_mode == 'financial' and 'f_spec_fin_fast10_ewm' in cal_df.columns) else 'f_v5_fast5_ret'
    scale_f = 1.0 if 'fast10' in f_col else math.sqrt(horizon / 5.0)
    f_cal = cal_df.get(f_col, pd.Series(0.0, index=cal_df.index)).fillna(0.0).to_numpy(dtype=float) * scale_f
    bear_sig_cal = _dec_bear_signal(fit, cal_df)

    fw_grid = (0.35, 0.70, 1.0) if cfg.domain_mode == 'financial' else (0.0,)
    best = (np.inf, 0.65, 1.0, 8.0, 0.0, 0.0, 0.0, 0.0)
    for fw in fw_grid:
        fit.bear_regime_shift = 0.0
        mu_c0, sig_c0 = _dec_raw_moments(fit, cal_df, fin_blend_w=fw)
        base_sig_l1 = fw * fit.fin_sigma + (1.0 - fw) * fit.mkt_sigma if cfg.domain_mode == 'financial' else fit.mkt_sigma
        for nu in (6.0, 100.0):
            for cw in tuple(w for w in (0.0, 0.15, 0.25) if w <= cfg.clim_cap + 1e-9):
                for fdw in (0.0, 0.50, 1.0) if cw > 0.0 else (0.0,):
                    rc = (1.0 - fdw) * reg_clim_base + fdw * f_cal
                    def obj(params):
                        log_s, br, pb = params
                        mu_e = (1.0 - cw) * (mu_c0 - br * bear_sig_cal * (0.75 * base_sig_l1)) + cw * rc
                        p0 = _student_t_up_prob(mu_e, sig_c0, h_cal + 0.5 * tick_cal, math.exp(log_s), nu, 1.0)
                        p = expit(logit(np.clip(p0, 1e-6, 1.0 - 1e-6)) + pb)
                        return float(np.average((p - y_cal) ** 2, weights=cal_w)) + 0.01 * (log_s ** 2 + br ** 2 + pb ** 2) + 0.0003 * cw
                    rr = minimize(obj, [0.0, 0.0, 0.0], method='L-BFGS-B', bounds=[(-0.55, 0.75), (0.0, 1.6), (-0.45, 0.45)])
                    if rr.fun < best[0]:
                        best = (float(rr.fun), fw, float(math.exp(rr.x[0])), nu, float(rr.x[1]), float(cw), float(fdw), float(rr.x[2]))

    _, fit.fin_blend_w, fit.scale_mult, fit.nu, fit.bear_regime_shift, fit.climatology_w, fit.fast_drift_w, fit.platt_b = best
    fit.cal_brier = float(np.mean((_dec_predict_prob(fit, cal_df, h_cal) - y_cal) ** 2))
    return fit


def predict_decoupled_specialist(
    fit: DecoupledSpecFit,
    rows: pd.DataFrame,
    actions_df: pd.DataFrame,
    *,
    ticker_override: str | None = None,
) -> pd.DataFrame:
    tk = ticker_override or fit.target_ticker
    h = fit.horizon
    td_col = f'target_date_{h}'
    hurdle = build_horizon_hurdle_series(rows['date'], rows[td_col], tk, actions_df) if td_col in rows.columns else np.zeros(len(rows))
    p = _dec_predict_prob(fit, rows, hurdle)
    out = pd.DataFrame(
        dict(
            date=rows['date'].to_numpy(),
            ticker=rows['ticker'].to_numpy(),
            horizon=int(h),
            probability_up=np.clip(np.where(np.isfinite(p), p, fit.prior), 1e-6, 1.0 - 1e-6),
            threshold=0.5,
            hurdle=hurdle,
        )
    )
    ret_col = f'return_{h}'
    if ret_col in rows.columns:
        out['actual_return'] = rows[ret_col].to_numpy(dtype=float)
    if td_col in rows.columns:
        out['target_date'] = rows[td_col].to_numpy()
    return out
