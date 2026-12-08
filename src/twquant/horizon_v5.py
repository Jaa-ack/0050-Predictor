"""V5-Goal Production Engine: Per-Horizon Optimal PIT Routing (TXO Options Skew,
SBL T-1 Short-Sale Balances, Statutory M+1 11th Monthly Revenue), Fast-Settling
Causal Online Drift, Beta x Regime Interactions, Multi-Regime 504d Calibration,
Direct Regime-Balanced Monotonic Classifiers, and Fixed-10 Dev-Fitted BIN Synthesis.

Strictly Fixed-10 isolated (all scalers, embedders, classifiers, regressors,
calibrators, and BIN ensemble weights are fitted ONLY on TRAINING_TICKERS).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, ndtr, stdtr
from sklearn.linear_model import LogisticRegression, Ridge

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
)
from .horizon_v5_opt import (
    MONOTONE_SIGNS_MARKET,
    MONOTONE_SIGNS_STOCK,
    V5_AFFINITY_EMB_COLS,
    V5_ASIA_NVDA_MACRO_COLS,
    V5_FLOW_MICRO_COLS,
    V5_FUTURES_TERM_COLS,
    V5CausalEmbedder,
    _MonoLGBM,
)
from .horizon_v5_sources import (
    REV_MARKET_COLS,
    REV_STOCK_COLS,
    SBL_MARKET_COLS,
    SBL_STOCK_COLS,
    TXO_MARKET_COLS,
)
from .opening_horizons import HORIZONS
from .universe import TRAINING_TICKERS


# ---------------------------------------------------------------------------
# Strictly Causal Fast-Settling Online Drift & Beta x Regime Interaction Layer
# ---------------------------------------------------------------------------

V5_GOAL_MARKET_COLS = (
    'f_v5_fast1_up',
    'f_v5_fast5_up',
    'f_v5_fast5_ret',
    'f_v5_fast10_up',
    'f_v5_fast10_ret',
)

V5_GOAL_STOCK_COLS = (
    'f_v5_stock_ma60_dist',
    'f_v5_beta_x_ma60',
    'f_v5_beta_x_fast5',
    'f_v5_beta_x_skew',
    'f_v5_rev_x_trend',
    'f_v5_beta_x_ev_tx',
    'f_v5_beta_x_ev_te',
)

V5_GOAL_MONO_MARKET = {
    **MONOTONE_SIGNS_MARKET,
    'f_v5_fast5_up': 1,
    'f_v5_fast5_ret': 1,
    'f_v5_fast10_up': 1,
    'f_v5_fast10_ret': 1,
}

V5_GOAL_MONO_STOCK = {
    **MONOTONE_SIGNS_STOCK,
    'f_v5_stock_ma60_dist': 1,
    'f_v5_beta_x_ma60': 1,
    'f_v5_beta_x_fast5': 1,
    'f_v5_beta_x_skew': -1,
}


def add_v5_goal_interactions(
    panel: pd.DataFrame,
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Append strictly causal fast-settling Fixed-10 matured drift and stock-regime interactions.

    At anchor date T (20:00), ``open(T) / close(T - k) - 1`` was observed at T 09:00
    (strictly before T 20:00!), so it depends ONLY on prices up to date T and is
    100% prefix-invariant and Fixed-10 isolated.
    """
    cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]')).sort_values()
    out = panel.copy()
    out['date'] = pd.to_datetime(out['date']).astype('datetime64[ns]')

    p = prices[['date', 'ticker', 'open', 'close']].copy()
    p['date'] = pd.to_datetime(p['date']).astype('datetime64[ns]')
    p = p.drop_duplicates(['date', 'ticker'], keep='last')

    # 1. Strictly Fixed-10 fast-settling matured drift (observed at T 09:00 <= T 20:00)
    core = p.loc[p['ticker'].isin(TRAINING_TICKERS)]
    o_f10 = core.pivot(index='date', columns='ticker', values='open').reindex(index=cal, columns=TRAINING_TICKERS)
    c_f10 = core.pivot(index='date', columns='ticker', values='close').reindex(index=cal, columns=TRAINING_TICKERS)

    r1_mat = o_f10 / c_f10.shift(1) - 1.0
    r5_mat = o_f10 / c_f10.shift(5) - 1.0
    r10_mat = o_f10 / c_f10.shift(10) - 1.0

    up1_day = r1_mat.gt(0.0).where(r1_mat.notna()).mean(axis=1)
    up5_day = r5_mat.gt(0.0).where(r5_mat.notna()).mean(axis=1)
    ret5_day = r5_mat.clip(-0.25, 0.25).mean(axis=1)
    up10_day = r10_mat.gt(0.0).where(r10_mat.notna()).mean(axis=1)
    ret10_day = r10_mat.clip(-0.35, 0.35).mean(axis=1)

    fast_df = pd.DataFrame(
        dict(
            date=cal,
            f_v5_fast1_up=up1_day.ewm(halflife=10.0, min_periods=5, ignore_na=True).mean().to_numpy(dtype=float),
            f_v5_fast5_up=up5_day.ewm(halflife=10.0, min_periods=5, ignore_na=True).mean().to_numpy(dtype=float),
            f_v5_fast5_ret=ret5_day.ewm(halflife=10.0, min_periods=5, ignore_na=True).mean().clip(-0.15, 0.15).to_numpy(dtype=float),
            f_v5_fast10_up=up10_day.ewm(halflife=15.0, min_periods=5, ignore_na=True).mean().to_numpy(dtype=float),
            f_v5_fast10_ret=ret10_day.ewm(halflife=15.0, min_periods=5, ignore_na=True).mean().clip(-0.20, 0.20).to_numpy(dtype=float),
        )
    )
    out = out.drop(columns=[c for c in V5_GOAL_MARKET_COLS if c in out.columns]).merge(
        fast_df, on='date', how='left', validate='many_to_one'
    )

    # 2. Strictly per-stock causal close-vs-MA60 trend
    all_tks = sorted(out['ticker'].unique())
    c_all = p.pivot(index='date', columns='ticker', values='close').reindex(index=cal, columns=all_tks)
    ma60_all = c_all.rolling(60, min_periods=20).mean()
    dist60 = ((c_all / ma60_all) - 1.0).clip(-0.40, 0.40)
    ma_parts = [pd.DataFrame(dict(date=cal, ticker=tk, f_v5_stock_ma60_dist=dist60[tk].to_numpy(dtype=float))) for tk in all_tks]
    ma_df = pd.concat(ma_parts, ignore_index=True)
    out = out.drop(columns=[c for c in ('f_v5_stock_ma60_dist',) if c in out.columns]).merge(
        ma_df, on=['date', 'ticker'], how='left', validate='one_to_one'
    )

    # 3. Beta x Regime & Fundamental x Trend interactions (strictly per-row causal!)
    beta = out.get('f_beta_shrunk', pd.Series(1.0, index=out.index)).fillna(1.0).clip(0.0, 2.2)
    beta_ov = out.get('f_beta_overnight_stab', pd.Series(1.0, index=out.index)).fillna(1.0).clip(0.0, 2.2)
    ma60_m = out.get('f_mkt_ma60_dist', pd.Series(0.0, index=out.index)).fillna(0.0).clip(-0.30, 0.30)
    fast5 = out['f_v5_fast5_ret'].fillna(0.0).clip(-0.15, 0.15)
    skew_z = out.get('f_txo_skew_z20', pd.Series(0.0, index=out.index)).fillna(0.0).clip(-4.0, 4.0)
    rev_yoy = out.get('f_rev_yoy', pd.Series(np.nan, index=out.index))
    ev_tx = out.get('f_evening_tx_open', pd.Series(np.nan, index=out.index))
    ev_te = out.get('f_evening_te_open', pd.Series(np.nan, index=out.index))

    out['f_v5_beta_x_ma60'] = (beta * ma60_m).clip(-0.60, 0.60)
    out['f_v5_beta_x_fast5'] = (beta * fast5).clip(-0.30, 0.30)
    out['f_v5_beta_x_skew'] = (beta * skew_z).where(out.get('f_txo_skew_z20', pd.Series(np.nan, index=out.index)).notna()).clip(-8.0, 8.0)
    out['f_v5_rev_x_trend'] = (rev_yoy * np.tanh(out['f_v5_stock_ma60_dist'].fillna(0.0) * 6.0)).where(rev_yoy.notna()).clip(-1.5, 1.5)
    out['f_v5_beta_x_ev_tx'] = (beta_ov * ev_tx).where(ev_tx.notna()).clip(-0.20, 0.20)
    out['f_v5_beta_x_ev_te'] = (beta_ov * ev_te).where(ev_te.notna()).clip(-0.20, 0.20)
    return out.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# Per-Horizon Source Routing & Model Configurations
# ---------------------------------------------------------------------------

DEFAULT_HORIZON_SOURCES: dict[int, tuple[bool, bool, bool]] = {
    # (use_txo, use_sbl, use_rev) strictly derived from Stage-3 Fixed-10 Dev Brier main effects:
    1: (True, False, False),   # H=1: concise TXO only; drop SBL (+0.00065) & REV (+0.00050)
    5: (True, True, True),     # H=5: TXO (-0.00033) + SBL (-0.00012) + REV (-0.00021)
    10: (True, True, True),    # H=10: TXO + SBL + REV (strongest 175d + bear coverage)
    30: (True, False, True),   # H=30: TXO (-0.00084, 4/4) + REV (-0.00232, 4/4); drop SBL (+0.00527, 0/4!)
}


@dataclass(frozen=True)
class V5GoalConfig:
    name: str
    family: str  # lean_t1_txo | regclim_gam | regclim_mono_lgbm | direct_prob_lgbm | direct_prob_logit | emb_knn_multi
    horizon_sources: dict[int, tuple[bool, bool, bool]] | None = None
    training_days: int = 2520
    calibration_days: int = 504
    min_feature_days: int = 63
    regime_balanced: bool = True
    use_group_dro: bool = True
    use_embeddings: bool = True
    use_v6_domain: bool = False
    clim_cap: float = 0.35
    gamma_floor: float = 0.35

    def source_flags(self, horizon: int) -> tuple[bool, bool, bool]:
        src = self.horizon_sources or DEFAULT_HORIZON_SOURCES
        return src.get(horizon, (True, False, True))


def build_v5_goal_catalog() -> dict[str, V5GoalConfig]:
    """Return the 7 diverse V5-Goal architectures complementing V4_Anchor."""
    no_sbl_h10 = {**DEFAULT_HORIZON_SOURCES, 10: (True, False, True)}
    return {
        'G1_LeanT1_TXO_Huber': V5GoalConfig(
            name='G1_LeanT1_TXO_Huber',
            family='lean_t1_txo',
            horizon_sources=DEFAULT_HORIZON_SOURCES,
            training_days=1008,
            calibration_days=126,
            regime_balanced=False,
            use_group_dro=True,
            use_embeddings=False,
            clim_cap=0.25,
        ),
        'G2_FullCycle_RegClim_GAM': V5GoalConfig(
            name='G2_FullCycle_RegClim_GAM',
            family='regclim_gam',
            horizon_sources=DEFAULT_HORIZON_SOURCES,
            training_days=1512,
            calibration_days=504,
            regime_balanced=True,
            use_group_dro=True,
            use_embeddings=True,
            clim_cap=0.30,
        ),
        'G3_FullCycle_RegClim_MonoLGBM': V5GoalConfig(
            name='G3_FullCycle_RegClim_MonoLGBM',
            family='regclim_mono_lgbm',
            horizon_sources=DEFAULT_HORIZON_SOURCES,
            training_days=2520,
            calibration_days=504,
            regime_balanced=True,
            use_group_dro=False,
            use_embeddings=True,
            clim_cap=0.30,
        ),
        'G7_Modern1512_RegClim_MonoLGBM': V5GoalConfig(
            name='G7_Modern1512_RegClim_MonoLGBM',
            family='regclim_mono_lgbm',
            horizon_sources=DEFAULT_HORIZON_SOURCES,
            training_days=1512,
            calibration_days=504,
            regime_balanced=True,
            use_group_dro=False,
            use_embeddings=True,
            clim_cap=0.30,
        ),
        'G4_Direct_Prob_MonoLGBM': V5GoalConfig(
            name='G4_Direct_Prob_MonoLGBM',
            family='direct_prob_lgbm',
            horizon_sources=DEFAULT_HORIZON_SOURCES,
            training_days=1512,
            calibration_days=504,
            regime_balanced=True,
            use_group_dro=False,
            use_embeddings=True,
        ),
        'G5_Direct_Prob_Logit_DRO': V5GoalConfig(
            name='G5_Direct_Prob_Logit_DRO',
            family='direct_prob_logit',
            horizon_sources=no_sbl_h10,
            training_days=1512,
            calibration_days=504,
            regime_balanced=True,
            use_group_dro=True,
            use_embeddings=True,
        ),
        'G6_EmbKNN_MultiCycle': V5GoalConfig(
            name='G6_EmbKNN_MultiCycle',
            family='emb_knn_multi',
            horizon_sources=DEFAULT_HORIZON_SOURCES,
            training_days=1512,
            calibration_days=504,
            regime_balanced=False,
            use_group_dro=False,
            use_embeddings=True,
        ),
    }


def _goal_mkt_cols(cfg: V5GoalConfig, horizon: int) -> tuple[str, ...]:
    use_txo, use_sbl, use_rev = cfg.source_flags(horizon)
    if horizon == 1 and cfg.family == 'lean_t1_txo':
        cols = (
            list(MARKET_BASE_COLS) + list(EVENING_MARKET_COLS) + list(FUTURES_STRUCT_COLS)
            + list(TF_FUTURES_COLS) + ['f_tx_term_spread', 'f_us_nvda_ret1', 'f_asia_n225_ret1', 'f_v5_fast1_up']
        )
        if use_txo:
            cols.extend(('f_txo_skew_25d', 'f_txo_skew_z20', 'f_txo_pc_oi_chg5', 'f_txo_vrp'))
        return tuple(dict.fromkeys(cols))

    if horizon == 1:
        cols = (
            list(MARKET_BASE_COLS) + list(EVENING_MARKET_COLS) + list(FUTURES_STRUCT_COLS)
            + list(TF_FUTURES_COLS) + ['f_tx_term_spread', 'f_us_nvda_ret1', 'f_asia_n225_ret1', 'f_mkt_stress_index', 'f_v5_fast1_up', 'f_v5_fast5_ret']
        )
        if use_txo:
            cols.extend(('f_txo_skew_25d', 'f_txo_skew_z20', 'f_txo_pc_oi_chg5', 'f_txo_vrp', 'f_txo_iv_term_slope'))
        return tuple(dict.fromkeys(cols))

    cols = (
        list(MARKET_BASE_COLS) + list(EVENING_MARKET_COLS) + list(FUTURES_STRUCT_COLS)
        + list(TF_FUTURES_COLS) + list(V5_FUTURES_TERM_COLS) + list(V5_ASIA_NVDA_MACRO_COLS)
        + list(SLOW_MARKET_COLS) + list(DOWNSIDE_MARKET_COLS) + list(REGIME_EXTRA_MARKET_COLS)
        + ['f_f10_dealer_hedge_5d'] + list(V5_GOAL_MARKET_COLS)
    )
    if use_txo:
        cols.extend(TXO_MARKET_COLS)
    if use_sbl:
        cols.extend(SBL_MARKET_COLS)
    if use_rev:
        cols.extend(REV_MARKET_COLS)
    if cfg.use_v6_domain:
        cols.extend((
            'f_dom_yc_30_5',
            'f_dom_insurer_oci_20d',
            'f_dom_us_ins_r20',
            'f_dom_us_bank_r20',
            'f_dom_ai_chain_r20',
        ))
    return tuple(dict.fromkeys(cols))


def _goal_stk_cols(cfg: V5GoalConfig, horizon: int) -> tuple[str, ...]:
    use_txo, use_sbl, use_rev = cfg.source_flags(horizon)
    if horizon == 1 and cfg.family == 'lean_t1_txo':
        cols = (
            list(STOCK_CROSS_SECTIONAL_COLS) + list(MICRO_PLUS_COLS)
            + ['f_us_sector_align_1d', 'f_overhead_supply_20', 'f_v5_beta_x_ev_tx', 'f_v5_beta_x_ev_te']
        )
        return tuple(dict.fromkeys(cols))

    cols = (
        list(STOCK_CROSS_SECTIONAL_COLS) + list(MICRO_PLUS_COLS) + list(HETERO_STOCK_COLS)
        + list(SLOW_STOCK_COLS) + list(GENAI_STOCK_COLS) + list(V5_FLOW_MICRO_COLS[:4])
        + list(V5_AFFINITY_EMB_COLS) + ['f_v5_stock_ma60_dist', 'f_v5_beta_x_ma60', 'f_v5_beta_x_fast5']
    )
    if horizon == 1:
        cols.extend(('f_v5_beta_x_ev_tx', 'f_v5_beta_x_ev_te'))
    if use_txo:
        cols.append('f_v5_beta_x_skew')
    if use_sbl:
        cols.extend(SBL_STOCK_COLS)
    if use_rev:
        cols.extend(REV_STOCK_COLS)
        cols.append('f_v5_rev_x_trend')
    if cfg.use_v6_domain:
        cols.extend((
            'f_val_pbr_z252',
            'f_val_dy_z252',
            'f_fshare_chg20',
            'f_spec_own_mat10_ewm',
        ))
    return tuple(dict.fromkeys(cols))


def _regime_balanced_weights(df: pd.DataFrame, base_w: np.ndarray, y_bin: np.ndarray) -> np.ndarray:
    """Strictly causal inverse-frequency weighting across (Bear/Bull state x Outcome) cells."""
    ma60 = df.get('f_mkt_ma60_dist', pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy(dtype=float)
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
        mult = np.clip(math.sqrt(0.25 / max(frac, 0.02)), 0.65, 1.90)
        w[mask] *= mult
    return w / max(float(np.mean(w)), 1e-8)


@dataclass
class _V5GoalHorizonFit:
    horizon: int
    config: V5GoalConfig
    prior: float
    bull_clim_mu: float
    bear_clim_mu: float
    embedder: V5CausalEmbedder
    # Structural Layer 1 / 2
    mkt_scaler: _Scaler | None = None
    mkt_cols: tuple[str, ...] = ()
    mkt_model: object = None
    sec_model: object = None
    mkt_target_scale: float = 1.0
    sec_target_scale: float = 1.0
    mkt_sigma: float = 0.01
    sec_sigma: float = 0.005
    mkt_vol_med: float = 0.01
    stock_scaler: _Scaler | None = None
    stock_cols: tuple[str, ...] = ()
    stock_model: object = None
    scale_scaler: _Scaler | None = None
    stock_scale_model: object = None
    stock_sigma: float = 1.0
    # Direct Classifier
    cls_scaler: _Scaler | None = None
    cls_cols: tuple[str, ...] = ()
    cls_model: object = None
    cls_a: float = 1.0
    cls_b: float = 0.0
    # kNN MultiCycle
    knn_vectors: np.ndarray | None = None
    knn_returns: np.ndarray | None = None
    knn_sigma0: np.ndarray | None = None
    knn_temp: float = 0.15
    # Calibration
    gamma_up: float = 0.5
    gamma_dn: float = 0.5
    scale_mult: float = 1.0
    nu: float = 8.0
    downside_kappa: float = 0.0
    bear_regime_shift: float = 0.0
    fast_drift_w: float = 0.0
    climatology_w: float = 0.0
    temperature: float = 1.0
    threshold: float = 0.5
    cal_brier: float = np.nan


@dataclass
class V5GoalSuite:
    config: V5GoalConfig
    horizons: dict[int, _V5GoalHorizonFit]
    calendar: pd.DatetimeIndex


def _goal_knn_vec(embedder: V5CausalEmbedder, rows: pd.DataFrame, horizon: int) -> np.ndarray:
    gmm_p, kpca = embedder.transform_market(rows)
    seq_e = embedder.transform_sequence(rows)
    aff_cols = [c for c in V5_AFFINITY_EMB_COLS if c in rows.columns]
    aff = rows[aff_cols].fillna(0.0).to_numpy(dtype=float) if aff_cols else np.zeros((len(rows), 1))
    ev = rows.get('f_evening_tx_z', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-4.0, 4.0).to_numpy(dtype=float)[:, None]
    f5 = rows.get('f_v5_fast5_ret', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-0.15, 0.15).to_numpy(dtype=float)[:, None] * 18.0
    sma = rows.get('f_v5_stock_ma60_dist', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-0.4, 0.4).to_numpy(dtype=float)[:, None] * 4.0
    w_ev = 1.4 if horizon == 1 else 0.4
    w_f5 = 0.4 if horizon == 1 else 1.4
    mat = np.hstack([1.5 * gmm_p[:, :4], 0.7 * kpca, 0.7 * seq_e, 0.6 * aff, w_ev * ev, w_f5 * f5, 0.8 * sma])
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-6)


def _goal_assemble_mkt(fit: _V5GoalHorizonFit, rows: pd.DataFrame) -> np.ndarray:
    xm = fit.mkt_scaler.transform(rows)
    if fit.config.use_embeddings:
        gmm_p, kpca = fit.embedder.transform_market(rows)
        return np.hstack([xm, gmm_p, kpca])
    return xm


def _goal_assemble_stk(fit: _V5GoalHorizonFit, rows: pd.DataFrame) -> np.ndarray:
    xs = fit.stock_scaler.transform(rows)
    if fit.config.use_embeddings:
        seq_e = fit.embedder.transform_sequence(rows)
        gmm_p, _ = fit.embedder.transform_market(rows)
        return np.hstack([xs, seq_e, gmm_p[:, :2]])
    return xs


def _goal_assemble_cls(fit: _V5GoalHorizonFit, rows: pd.DataFrame) -> np.ndarray:
    xc = fit.cls_scaler.transform(rows)
    if fit.config.use_embeddings:
        gmm_p, kpca = fit.embedder.transform_market(rows)
        seq_e = fit.embedder.transform_sequence(rows)
        return np.hstack([xc, gmm_p, kpca[:, :4], seq_e[:, :4]])
    return xc


def _goal_bear_signal(fit: _V5GoalHorizonFit, rows: pd.DataFrame) -> np.ndarray:
    use_txo, use_sbl, _ = fit.config.source_flags(fit.horizon)
    gmm_p, _ = fit.embedder.transform_market(rows)
    p_bear = gmm_p[:, 0]
    ma60_neg = (-rows.get('f_mkt_ma60_dist', pd.Series(0.0, index=rows.index)).fillna(0.0)).clip(0.0, 0.25).to_numpy(dtype=float) / 0.05
    f5_neg = (-rows.get('f_v5_fast5_ret', pd.Series(0.0, index=rows.index)).fillna(0.0)).clip(0.0, 0.12).to_numpy(dtype=float) / 0.03
    skew_z = rows.get('f_txo_skew_z20', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 3.0).to_numpy(dtype=float) * 0.25 if use_txo else 0.0
    sbl_p = rows.get('f_f10_sbl_chg20', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 2.0).to_numpy(dtype=float) * 0.30 if use_sbl else 0.0
    return p_bear + 0.45 * ma60_neg + 0.40 * f5_neg + 0.25 * skew_z + 0.20 * sbl_p


def _goal_raw_moments(fit: _V5GoalHorizonFit, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    h = fit.horizon
    sigma0 = horizon_vol_scale(rows, h)
    beta_col = 'f_beta_overnight_stab' if h == 1 else 'f_beta_shrunk'
    beta_m = rows.get(beta_col, pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    beta_s = rows.get('f_beta_sector', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)

    stress = rows.get('f_mkt_stress_index', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 4.0).to_numpy(dtype=float)
    bear_sig = _goal_bear_signal(fit, rows)

    if fit.mkt_scaler is not None and fit.mkt_model is not None:
        xm = _goal_assemble_mkt(fit, rows)
        mu_m = fit.mkt_model.predict(xm) * fit.mkt_target_scale
        mu_s = (fit.sec_model.predict(xm) * fit.sec_target_scale) if fit.sec_model is not None else np.zeros(len(rows))
    else:
        mu_m = np.zeros(len(rows))
        mu_s = np.zeros(len(rows))

    mkt_vol_now = rows.get('f_market_vol_20', pd.Series(fit.mkt_vol_med, index=rows.index)).fillna(fit.mkt_vol_med).to_numpy(dtype=float)
    vol_ratio = np.clip(mkt_vol_now / max(fit.mkt_vol_med, 1e-4), 0.55, 2.2)
    sig_m = fit.mkt_sigma * vol_ratio
    sig_s = fit.sec_sigma * vol_ratio

    if fit.downside_kappa > 0.0:
        mu_m = mu_m - fit.downside_kappa * stress * (0.40 * fit.mkt_sigma)
    if fit.bear_regime_shift > 0.0:
        mu_m = mu_m - fit.bear_regime_shift * bear_sig * (0.75 * fit.mkt_sigma)

    if fit.stock_scaler is not None and fit.stock_model is not None:
        xs = _goal_assemble_stk(fit, rows)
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


def _goal_predict_prob(fit: _V5GoalHorizonFit, rows: pd.DataFrame, hurdle_extra: np.ndarray) -> np.ndarray:
    tick = rows.get('f_tick_pct', pd.Series(0.002, index=rows.index)).fillna(0.002).to_numpy(dtype=float)
    hurdle = hurdle_extra + fit.gamma_up * tick
    h = fit.horizon

    # 1. Direct Binary Probability Classifiers (LGBM / Logit-DRO)
    if fit.config.family in ('direct_prob_lgbm', 'direct_prob_logit'):
        xc = _goal_assemble_cls(fit, rows)
        p_raw = np.clip(fit.cls_model.predict_proba(xc)[:, 1], 1e-5, 1.0 - 1e-5)
        raw_odds = logit(p_raw)
        # Apply statutory ex-rights/ex-dividend hurdle shift in standardized volatility units!
        sigma0 = horizon_vol_scale(rows, h)
        hurdle_shift = -1.75 * (hurdle_extra / np.maximum(sigma0, 1e-4))
        cal_odds = fit.cls_a * raw_odds + fit.cls_b + hurdle_shift
        return np.clip(expit(cal_odds), 1e-6, 1.0 - 1e-6)

    # 2. Multi-Cycle Embedding kNN Analog Retrieval
    if fit.config.family == 'emb_knn_multi' and fit.knn_vectors is not None and fit.knn_returns is not None:
        q_vecs = _goal_knn_vec(fit.embedder, rows, h)
        sigma0 = horizon_vol_scale(rows, h)
        k_top = min(75, len(fit.knn_vectors))
        p_raw = np.empty(len(rows), dtype=float)
        mem_v = fit.knn_vectors.T
        mem_z = fit.knn_returns / np.maximum(fit.knn_sigma0, 1e-4)
        for start in range(0, len(rows), 512):
            end = min(len(rows), start + 512)
            sims = q_vecs[start:end] @ mem_v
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

    # 3. Structural Return-Moment Models with Regime-Conditional Climatology & Fast-5 Drift
    mu_raw, sig = _goal_raw_moments(fit, rows)
    gmm_p, _ = fit.embedder.transform_market(rows)
    p_bear = np.clip(gmm_p[:, 0], 0.0, 1.0)
    # Regime-conditional climatology (Bull hist mean vs Bear hist mean, strictly from Fixed-10 train!)
    reg_clim = (1.0 - p_bear) * fit.bull_clim_mu + p_bear * fit.bear_clim_mu
    if fit.fast_drift_w > 0.0 and 'f_v5_fast5_ret' in rows.columns and h >= 5:
        f5_scaled = rows['f_v5_fast5_ret'].fillna(0.0).to_numpy(dtype=float) * math.sqrt(h / 5.0)
        reg_clim = (1.0 - fit.fast_drift_w) * reg_clim + fit.fast_drift_w * f5_scaled
    mu = (1.0 - fit.climatology_w) * mu_raw + fit.climatology_w * reg_clim
    return _student_t_up_prob(mu, sig, hurdle, fit.scale_mult * fit.temperature, fit.nu, 1.0)


def _fit_one_goal_horizon(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    test_start: pd.Timestamp,
    horizon: int,
    cfg: V5GoalConfig,
    *,
    hurdle_map: dict | None = None,
) -> _V5GoalHorizonFit:
    cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]'))
    pos = cal.get_loc(pd.Timestamp(test_start))
    core = fixed_rows(frame).copy()
    core['actual_return'] = core[f'return_{horizon}']
    core['target_date'] = core[f'target_date_{horizon}']
    core['label_available_at'] = core[f'label_available_at_{horizon}']
    if hurdle_map:
        h_vec = np.array(
            [hurdle_map.get((d, t, horizon), 0.0) for d, t in zip(core['date'], core['ticker'], strict=True)],
            dtype=float,
        )
    else:
        h_vec = np.zeros(len(core), dtype=float)
    core['_hurdle_known'] = h_vec
    core['econ_return'] = core['actual_return'] + h_vec

    def window_before(boundary_idx: int, count: int, allow_shorter: bool = False):
        stop = boundary_idx - horizon
        start = max(0, stop - count) if allow_shorter else max(0, stop - count)
        days = cal[start:stop]
        ok = core['date'].isin(days) & mature_before(core, cal[boundary_idx])
        return start, core.loc[ok].copy()

    # Multi-regime calibration window (504d = ~2 years before test_start, includes past bear/correction regimes!)
    cal_days = min(cfg.calibration_days, max(126, (pos - horizon) // 3))
    cal_start, calibration = window_before(pos, cal_days, allow_shorter=True)
    _, train = window_before(cal_start, cfg.training_days, allow_shorter=True)

    u_w = np.asarray(uniqueness(train[['date', 'ticker', 'target_date']], cal), dtype=float)
    pos_map = pd.Series(np.arange(len(cal), dtype=float), index=cal)
    age = float(pos_map.reindex(train['date']).max()) - pos_map.reindex(train['date']).to_numpy(dtype=float)
    # Zero recency decay for H>=5 full-cycle regime models so 2018/2020/2022 bear markets are NEVER forgotten!
    decay = np.power(0.5, np.maximum(age, 0.0) / 504.0) if (horizon == 1 or not cfg.regime_balanced) else np.ones_like(age)
    base_sw = u_w * decay
    base_sw = base_sw / max(float(np.mean(base_sw)), 1e-8)

    r_tr = train['econ_return'].to_numpy(dtype=float) if hurdle_map else train['actual_return'].to_numpy(dtype=float)
    y_train = (train['actual_return'].to_numpy(dtype=float) > 0.0).astype(float)
    sw = _regime_balanced_weights(train, base_sw, y_train) if (cfg.regime_balanced and horizon >= 5) else base_sw
    prior = float((np.dot(base_sw, y_train) + 1.0) / (base_sw.sum() + 2.0))

    # Strictly causal Fixed-10 Bull vs Bear historical climatology (computed strictly on train!)
    ma60_tr = train.get('f_mkt_ma60_dist', pd.Series(0.0, index=train.index)).fillna(0.0).to_numpy(dtype=float)
    f5_tr = train.get('f_v5_fast5_ret', pd.Series(0.0, index=train.index)).fillna(0.0).to_numpy(dtype=float)
    bear_mask_tr = (ma60_tr < -0.015) & (f5_tr < -0.008)
    r_clip = np.clip(r_tr, -0.25, 0.25)
    bull_clim_mu = float(np.mean(r_clip[~bear_mask_tr])) if (~bear_mask_tr).sum() >= 50 else float(np.mean(r_clip))
    bear_clim_mu = float(np.mean(r_clip[bear_mask_tr])) if bear_mask_tr.sum() >= 50 else 0.0
    # Guardrail: bear_clim_mu cannot exceed bull_clim_mu
    bear_clim_mu = min(bear_clim_mu, min(0.0, bull_clim_mu))

    use_txo, use_sbl, use_rev = cfg.source_flags(horizon)
    embedder = V5CausalEmbedder.fit(
        train,
        min_feature_days=cfg.min_feature_days,
        use_txo=use_txo,
        use_sbl=use_sbl,
        use_rev=use_rev,
    )
    fit = _V5GoalHorizonFit(
        horizon=horizon,
        config=cfg,
        prior=prior,
        bull_clim_mu=bull_clim_mu,
        bear_clim_mu=bear_clim_mu,
        embedder=embedder,
    )

    y_cal = calibration['actual_return'].gt(0.0).to_numpy(dtype=float)
    tick_cal = calibration['f_tick_pct'].fillna(0.002).to_numpy(dtype=float)
    c_cal = calibration['_hurdle_known'].to_numpy(dtype=float) if hurdle_map else np.zeros(len(calibration), dtype=float)

    # ------------------------------------------------------------------
    # FAMILY A: Direct Binary Regime-Balanced Probability Classifiers
    # ------------------------------------------------------------------
    if cfg.family in ('direct_prob_lgbm', 'direct_prob_logit'):
        all_cols = tuple(dict.fromkeys(list(_goal_mkt_cols(cfg, horizon)) + list(_goal_stk_cols(cfg, horizon))))
        cls_cols = _eligible_cols(train, all_cols, cfg.min_feature_days)
        c_scaler = _Scaler.fit(train, cls_cols)
        fit.cls_scaler = c_scaler
        fit.cls_cols = cls_cols
        xc_tr = _goal_assemble_cls(fit, train)
        xc_cal = _goal_assemble_cls(fit, calibration)

        if cfg.family == 'direct_prob_lgbm':
            import lightgbm as lgb

            mono_c = [
                V5_GOAL_MONO_MARKET.get(c, V5_GOAL_MONO_STOCK.get(c, 0)) if horizon >= 5 else 0
                for c in cls_cols
            ]
            if cfg.use_embeddings:
                gmm_m = [-1, 0, 0, 1, 0] if horizon >= 5 else [0, 0, 0, 0, 0]
                mono_c.extend(gmm_m + [0] * 8)

            clf = lgb.LGBMClassifier(
                objective='binary',
                n_estimators=140,
                learning_rate=0.03,
                max_depth=3,
                num_leaves=7,
                min_child_samples=max(40, len(xc_tr) // 80),
                subsample=0.75,
                subsample_freq=1,
                colsample_bytree=0.65,
                reg_alpha=3.0,
                reg_lambda=25.0,
                monotone_constraints=mono_c,
                random_state=SEED,
                n_jobs=1,
                verbose=-1,
            )
            clf.fit(xc_tr, y_train.astype(int), sample_weight=sw)
        else:
            # Group-DRO iteratively reweighted L2 Logistic Regression (directly lifts weakest Fixed-10 stocks!)
            sw_use = sw.copy()
            if cfg.use_group_dro:
                groups = _fixed_ten_groups(train)
                uniq_g = np.unique(groups)
                gw = {g: 1.0 for g in uniq_g}
                for _ in range(2):
                    w_iter = sw_use * np.array([gw[g] for g in groups], dtype=float)
                    clf_tmp = LogisticRegression(C=0.025, max_iter=800, tol=1e-3, random_state=SEED)
                    clf_tmp.fit(xc_tr, y_train.astype(int), sample_weight=w_iter)
                    p_tmp = np.clip(clf_tmp.predict_proba(xc_tr)[:, 1], 1e-5, 1.0 - 1e-5)
                    loss_i = (p_tmp - y_train) ** 2
                    for g in uniq_g:
                        m = groups == g
                        gw[g] *= math.exp(1.2 * float(np.mean(loss_i[m])))
                    m_g = float(np.mean(list(gw.values())))
                    gw = {g: float(np.clip(v / m_g, 0.5, 2.2)) for g, v in gw.items()}
                sw_use = sw_use * np.array([gw[g] for g in groups], dtype=float)
            clf = LogisticRegression(C=0.025, max_iter=1000, tol=1e-3, random_state=SEED)
            clf.fit(xc_tr, y_train.astype(int), sample_weight=sw_use)

        fit.cls_model = clf
        # Multi-regime 504d Platt + Temperature Calibration (strictly Fixed-10!)
        p_cal_raw = np.clip(clf.predict_proba(xc_cal)[:, 1], 1e-5, 1.0 - 1e-5)
        raw_odds_cal = logit(p_cal_raw)
        # Mildly regime-balanced calibration weights so calibration never collapses into 100%-bull intercept!
        cal_u = np.asarray(uniqueness(calibration[['date', 'ticker', 'target_date']], cal), dtype=float)
        cal_w = cal_u / max(float(np.mean(cal_u)), 1e-8)

        def obj_platt(params):
            a, b = params
            p = expit(a * raw_odds_cal + b)
            brier = float(np.average((p - y_cal) ** 2, weights=cal_w))
            reg = 0.008 * ((a - 0.85) ** 2) + 0.008 * (b ** 2)
            return brier + reg

        res_p = minimize(obj_platt, [0.85, 0.0], method='L-BFGS-B', bounds=[(0.25, 2.0), (-0.75, 0.75)])
        fit.cls_a, fit.cls_b = float(res_p.x[0]), float(res_p.x[1])
        fit.cal_brier = float(np.mean((_goal_predict_prob(fit, calibration, c_cal) - y_cal) ** 2))
        return fit

    # ------------------------------------------------------------------
    # FAMILY B: Multi-Cycle Embedding kNN Analog Retrieval
    # ------------------------------------------------------------------
    if cfg.family == 'emb_knn_multi':
        fit.knn_vectors = _goal_knn_vec(embedder, train, horizon)
        fit.knn_returns = r_tr
        fit.knn_sigma0 = horizon_vol_scale(train, horizon)
        fit.gamma_up = 0.5
        best_knn = (np.inf, 0.15, 1.0, 0.0)
        for kt in (0.08, 0.15, 0.28):
            fit.knn_temp = kt
            fit.temperature = 1.0
            fit.climatology_w = 0.0
            p0 = _goal_predict_prob(fit, calibration, c_cal)
            odds = logit(np.clip(p0, 1e-5, 1.0 - 1e-5))
            lt = float(minimize_scalar(
                lambda x: float(np.mean(np.logaddexp(0.0, odds / math.exp(x)) - y_cal * (odds / math.exp(x))) + 0.02 * x * x),
                bounds=(-0.6, 1.4), method='bounded'
            ).x)
            temp = math.exp(lt)
            pt = expit(odds / temp)
            for cw in (0.0, 0.15, 0.30):
                loss = float(np.mean(((1.0 - cw) * pt + cw * prior - y_cal) ** 2)) + 0.0004 * cw
                if loss < best_knn[0]:
                    best_knn = (loss, kt, temp, cw)
        fit.knn_temp, fit.temperature, fit.climatology_w = best_knn[1], best_knn[2], best_knn[3]
        fit.cal_brier = best_knn[0]
        return fit

    # ------------------------------------------------------------------
    # FAMILY C: Full-Cycle Structural Models (Lean-T1 / RegClim-GAM / RegClim-MonoLGBM)
    # ------------------------------------------------------------------
    neff_scale = float(horizon)
    day_df = train.drop_duplicates('date').sort_values('date').copy()
    mkt_cols = _eligible_cols(day_df, _goal_mkt_cols(cfg, horizon), cfg.min_feature_days)
    mkt_targets = train.assign(_r=r_tr).groupby('date')['_r'].mean().reindex(day_df['date']).to_numpy(dtype=float)
    tech_t = train.loc[train['ticker'].isin(FIXED_TECH)].assign(_r=r_tr[train['ticker'].isin(FIXED_TECH)]).groupby('date')['_r'].mean()
    fin_t = train.loc[train['ticker'].isin(FIXED_FIN)].assign(_r=r_tr[train['ticker'].isin(FIXED_FIN)]).groupby('date')['_r'].mean()
    sec_targets = (tech_t - fin_t).reindex(day_df['date']).fillna(0.0).to_numpy(dtype=float)
    day_u = np.asarray(uniqueness(day_df[['date', 'ticker', 'target_date']], cal), dtype=float)
    day_w = day_u / max(float(np.mean(day_u)), 1e-8)
    if cfg.regime_balanced and horizon >= 5:
        day_w = _regime_balanced_weights(day_df, day_w, (mkt_targets > 0.0).astype(float))

    mkt_vol_med = float(np.nanmedian(day_df['f_market_vol_20'].to_numpy(dtype=float)))
    fit.mkt_vol_med = mkt_vol_med if np.isfinite(mkt_vol_med) and mkt_vol_med > 1e-4 else 0.01

    if mkt_cols:
        m_scaler = _Scaler.fit(day_df, mkt_cols)
        fit.mkt_scaler = m_scaler
        fit.mkt_cols = mkt_cols
        xm = _goal_assemble_mkt(fit, day_df)
        alpha_m = max(25.0, 35.0 * neff_scale * max(1.0, xm.shape[1] / 10.0))
        m_scale = max(float(np.sqrt(np.average(mkt_targets ** 2, weights=day_w))), 0.002)
        s_scale = max(float(np.sqrt(np.average(sec_targets ** 2, weights=day_w))), 0.001)
        fit.mkt_target_scale = m_scale
        fit.sec_target_scale = s_scale
        y_m_std = np.clip(mkt_targets / m_scale, -5.0, 5.0)
        y_s_std = np.clip(sec_targets / s_scale, -5.0, 5.0)

        mono_m = [V5_GOAL_MONO_MARKET.get(c, 0) if horizon >= 5 else 0 for c in mkt_cols]
        if cfg.use_embeddings:
            gmm_mono = [-1, 0, 0, 1, 0] if horizon >= 5 else [0, 0, 0, 0, 0]
            mono_m.extend(gmm_mono + [0] * 6)

        if cfg.family == 'regclim_mono_lgbm':
            mkt_model = _MonoLGBM.fit(xm, y_m_std, day_w, mono_m, max_depth=2, n_est=100)
        elif cfg.family == 'regclim_gam':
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

    # Layer 2 Cross-Sectional Pure Residual Model
    day_m_map = pd.Series(mkt_targets, index=day_df['date'])
    day_s_map = pd.Series(sec_targets, index=day_df['date'])
    beta_col = 'f_beta_overnight_stab' if horizon == 1 else 'f_beta_shrunk'
    bm = train[beta_col].fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    bs = train['f_beta_sector'].fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)
    resid_target = r_tr - bm * train['date'].map(day_m_map).to_numpy(dtype=float) - bs * train['date'].map(day_s_map).to_numpy(dtype=float)
    sigma0_tr = horizon_vol_scale(train, horizon)
    z_target = np.clip(resid_target / sigma0_tr, -6.0, 6.0)

    stock_cols = _eligible_cols(train, _goal_stk_cols(cfg, horizon), cfg.min_feature_days)
    if stock_cols:
        s_scaler = _Scaler.fit(train, stock_cols)
        fit.stock_scaler = s_scaler
        fit.stock_cols = stock_cols
        xs = _goal_assemble_stk(fit, train)
        alpha_s = max(35.0, 50.0 * math.sqrt(neff_scale) * max(1.0, xs.shape[1] / 24.0))

        mono_s = [V5_GOAL_MONO_STOCK.get(c, 0) if horizon >= 5 else 0 for c in stock_cols]
        if cfg.use_embeddings:
            mono_s.extend([0] * 8)

        if cfg.family == 'regclim_mono_lgbm':
            s_model = _MonoLGBM.fit(xs, z_target, sw, mono_s, max_depth=3, n_est=120)
        elif cfg.family == 'regclim_gam':
            if cfg.use_group_dro:
                # Blend SplineGAM non-linear alpha with Group-DRO weakest-stock defender!
                gam_m = _SplineGAM.fit(xs, z_target, sw, alpha_s)
                dro_m, _ = _mild_group_dro_fit(xs, z_target, sw, _fixed_ten_groups(train), alpha_s)
                s_model = _AvgModel(gam_m, dro_m, w1=0.60)
            else:
                s_model = _SplineGAM.fit(xs, z_target, sw, alpha_s)
        elif cfg.use_group_dro:
            s_model, _ = _mild_group_dro_fit(xs, z_target, sw, _fixed_ten_groups(train), alpha_s)
        else:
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

    # Multi-Regime 504d Calibration (Hurdle + Bear Shift + Regime-Conditional Climatology + Fast-5 Drift)
    mu_cal, sig_cal = _goal_raw_moments(fit, calibration)
    stress_cal = calibration.get('f_mkt_stress_index', pd.Series(0.0, index=calibration.index)).fillna(0.0).clip(0.0, 4.0).to_numpy(dtype=float)
    bear_sig_cal = _goal_bear_signal(fit, calibration)
    beta_m_cal = calibration.get(beta_col, pd.Series(1.0, index=calibration.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    is_up = calibration['actual_return'].gt(0.0).to_numpy()
    is_dn = calibration['actual_return'].lt(0.0).to_numpy()

    best = (np.inf, 0.5, 0.5, 1.0, 8.0, 0.0, 0.0)
    for nu in (5.0, 10.0, 100.0):
        def obj_ord(params):
            g_up, g_dn, log_s, dk, br = params
            mu_eff = mu_cal - beta_m_cal * (dk * stress_cal * (0.40 * fit.mkt_sigma) + br * bear_sig_cal * (0.75 * fit.mkt_sigma))
            s_eff = sig_cal * math.exp(log_s)
            h_u = c_cal + g_up * tick_cal
            h_d = c_cal - g_dn * tick_cal
            cdf_u = ndtr((h_u - mu_eff) / s_eff) if nu >= 80.0 else stdtr(nu, (h_u - mu_eff) / s_eff)
            cdf_d = ndtr((h_d - mu_eff) / s_eff) if nu >= 80.0 else stdtr(nu, (h_d - mu_eff) / s_eff)
            p_up = np.clip(1.0 - cdf_u, 1e-6, 1.0 - 1e-6)
            p_dn = np.clip(cdf_d, 1e-6, 1.0 - 1e-6)
            p_ti = np.clip(cdf_u - cdf_d, 1e-6, 1.0 - 1e-6)
            nll = -np.mean(np.where(is_up, np.log(p_up), np.where(is_dn, np.log(p_dn), np.log(p_ti))))
            reg = 0.02 * ((g_up - 0.5) ** 2 + (g_dn - 0.5) ** 2) + 0.04 * (log_s ** 2) + 0.02 * (dk ** 2) + 0.015 * (br ** 2)
            return float(nll + reg)

        g_b = (cfg.gamma_floor, 1.25)
        br_b = (0.0, 2.0) if horizon >= 5 else ((0.0, 0.0) if cfg.family == 'lean_t1_txo' else (0.0, 0.4))
        res = minimize(obj_ord, [0.5, 0.5, 0.0, 0.0, 0.0], method='L-BFGS-B', bounds=[g_b, g_b, (-0.7, 0.9), (0.0, 1.5), br_b])
        if res.fun < best[0]:
            best = (float(res.fun), float(res.x[0]), float(res.x[1]), float(math.exp(res.x[2])), nu, float(res.x[3]), float(res.x[4]))

    _, fit.gamma_up, fit.gamma_dn, fit.scale_mult, fit.nu, fit.downside_kappa, fit.bear_regime_shift = best

    if len(np.unique(y_cal)) == 2:
        mu_c2, sig_c2 = _goal_raw_moments(fit, calibration)
        hurdle_c = c_cal + fit.gamma_up * tick_cal
        gmm_cal, _ = embedder.transform_market(calibration)
        p_bear_cal = np.clip(gmm_cal[:, 0], 0.0, 1.0)
        reg_clim_base = (1.0 - p_bear_cal) * fit.bull_clim_mu + p_bear_cal * fit.bear_clim_mu
        f5_cal = calibration.get('f_v5_fast5_ret', pd.Series(0.0, index=calibration.index)).fillna(0.0).to_numpy(dtype=float) * math.sqrt(horizon / 5.0)
        cw_grid = tuple(w for w in (0.0, 0.15, 0.30, 0.45) if w <= cfg.clim_cap + 1e-9)
        fw_grid = (0.0, 0.35, 0.70, 1.0) if horizon >= 5 else (0.0,)
        best_c = (np.inf, 0.0, 0.0, 1.0)
        for cw in cw_grid:
            for fw in fw_grid:
                rc = (1.0 - fw) * reg_clim_base + fw * f5_cal
                mu_w = (1.0 - cw) * mu_c2 + cw * rc
                def obj_t(lt):
                    p = _student_t_up_prob(mu_w, sig_c2, hurdle_c, fit.scale_mult * math.exp(lt), fit.nu, 1.0)
                    return float(np.mean((p - y_cal) ** 2)) + 0.005 * (lt ** 2)
                rt = minimize_scalar(obj_t, bounds=(-0.45, 0.65), method='bounded')
                sc = float(rt.fun) + 0.0002 * cw
                if sc < best_c[0]:
                    best_c = (sc, float(cw), float(fw), float(math.exp(rt.x)))
        fit.climatology_w, fit.fast_drift_w, fit.temperature = best_c[1], best_c[2], best_c[3]

    fit.cal_brier = float(np.mean((_goal_predict_prob(fit, calibration, c_cal) - y_cal) ** 2))
    return fit


class _AvgModel:
    def __init__(self, m1, m2, w1: float = 0.60):
        self.m1 = m1
        self.m2 = m2
        self.w1 = w1

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.w1 * self.m1.predict(x) + (1.0 - self.w1) * self.m2.predict(x)


def fit_v5_goal_suite(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    test_start: pd.Timestamp,
    cfg: V5GoalConfig,
    *,
    hurdle_map: dict | None = None,
    horizons=HORIZONS,
) -> V5GoalSuite:
    fits = {h: _fit_one_goal_horizon(frame, calendar, test_start, h, cfg, hurdle_map=hurdle_map) for h in horizons}
    return V5GoalSuite(config=cfg, horizons=fits, calendar=pd.DatetimeIndex(calendar))


def predict_v5_goal_suite(
    suite: V5GoalSuite,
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
        p = _goal_predict_prob(fit, rows, extra)
        p = np.clip(np.where(np.isfinite(p), p, fit.prior), 1e-6, 1.0 - 1e-6)
        df_h = pd.DataFrame(
            dict(
                date=rows['date'].to_numpy(),
                ticker=rows['ticker'].to_numpy(),
                horizon=int(h),
                probability_up=p,
                threshold=float(fit.threshold),
            )
        )
        ret_col = f'return_{h}'
        td_col = f'target_date_{h}'
        if ret_col in rows.columns:
            df_h['actual_return'] = rows[ret_col].to_numpy(dtype=float)
        if td_col in rows.columns:
            df_h['target_date'] = rows[td_col].to_numpy()
        out.append(df_h)
    return pd.concat(out, ignore_index=True)
