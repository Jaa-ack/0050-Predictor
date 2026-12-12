"""Unit tests for V5-Goal production engine (causal fast drift, interactions, hermetic routing, and fits)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from twquant.horizon_v5 import (
    V5_GOAL_MARKET_COLS,
    V5_GOAL_STOCK_COLS,
    V5GoalConfig,
    add_v5_goal_interactions,
    fit_v5_goal_suite,
    predict_v5_goal_suite,
)
from twquant.horizon_v5_opt import add_v5_features
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.universe import TRAINING_TICKERS


def _synthetic_v5_goal_data(n_days: int = 380):
    rng = np.random.default_rng(123)
    cal = pd.bdate_range('2024-01-02', periods=n_days)
    tickers = list(TRAINING_TICKERS) + ['9999']
    rows = []
    mkt_ret = rng.normal(0.0005, 0.011, size=n_days)
    # Inject a synthetic bear regime in the middle
    mkt_ret[160:210] -= 0.006
    for tk in tickers:
        beta = 1.1 if tk in TRAINING_TICKERS[:5] else 0.7
        r = beta * mkt_ret + rng.normal(0.0, 0.012, size=n_days)
        close = 100.0 * np.exp(np.cumsum(r))
        open_p = close * np.exp(rng.normal(0.0, 0.004, size=n_days))
        high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.001, 0.015, size=n_days))
        low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.001, 0.015, size=n_days))
        vol = rng.uniform(2e6, 2e7, size=n_days)
        rows.append(
            pd.DataFrame(
                dict(
                    date=cal,
                    ticker=tk,
                    open=open_p,
                    high=high,
                    low=low,
                    close=close,
                    adj_close=close,
                    volume=vol,
                    available_at=cal.tz_localize('Asia/Taipei') + pd.Timedelta(hours=16, minutes=30),
                )
            )
        )
    prices = pd.concat(rows, ignore_index=True)
    txo = pd.DataFrame(
        dict(
            date=cal,
            f_txo_skew_25d=rng.normal(0.04, 0.02, size=n_days),
            f_txo_skew_z20=rng.normal(0.0, 1.0, size=n_days),
            f_txo_pc_oi_chg5=rng.normal(0.0, 0.1, size=n_days),
            f_txo_vrp=rng.normal(0.02, 0.03, size=n_days),
            f_txo_iv_term_slope=rng.normal(0.01, 0.02, size=n_days),
        )
    )
    return prices, cal, txo


def test_v5_goal_interactions_prefix_invariant_and_fixed10_isolated():
    prices, cal, txo = _synthetic_v5_goal_data(160)
    full_p = add_v5_goal_interactions(add_v5_features(prices, cal, txo_market=txo), prices, cal)
    new_cols = list(V5_GOAL_MARKET_COLS) + list(V5_GOAL_STOCK_COLS)

    # 1. Strict causal prefix invariance at midpoint
    cut = cal[110]
    p_cut = prices.loc[prices['date'] <= cut].copy()
    cal_cut = cal[cal <= cut]
    txo_cut = txo.loc[txo['date'] <= cut].copy()
    pref_p = add_v5_goal_interactions(add_v5_features(p_cut, cal_cut, txo_market=txo_cut), p_cut, cal_cut)

    a = full_p.loc[full_p['date'] <= cut].set_index(['date', 'ticker']).sort_index()[new_cols].to_numpy(dtype=float)
    b = pref_p.set_index(['date', 'ticker']).sort_index()[new_cols].to_numpy(dtype=float)
    assert np.isclose(a, b, atol=1e-12, rtol=1e-10, equal_nan=True).all()

    # 2. Strict Fixed-10 isolation under 19.7x external-stock price perturbation
    pert = prices.copy()
    pert.loc[pert['ticker'].eq('9999'), ['open', 'high', 'low', 'close']] *= 19.7
    pert_p = add_v5_goal_interactions(add_v5_features(pert, cal, txo_market=txo), pert, cal)
    fa = full_p.loc[full_p['ticker'].isin(TRAINING_TICKERS)].set_index(['date', 'ticker']).sort_index()[new_cols].to_numpy(dtype=float)
    fb = pert_p.loc[pert_p['ticker'].isin(TRAINING_TICKERS)].set_index(['date', 'ticker']).sort_index()[new_cols].to_numpy(dtype=float)
    assert float(np.nanmax(np.abs(np.nan_to_num(fa - fb, nan=0.0)))) <= 1e-12


def test_v5_goal_hermetic_source_gating_and_end_to_end_families():
    prices, cal, txo = _synthetic_v5_goal_data(360)
    panel = add_v5_goal_interactions(add_v5_features(prices, cal, txo_market=txo), prices, cal)
    targets = build_targets(prices, cal, sorted(prices['ticker'].unique()))
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

    test_start = cal[320]
    test_rows = frame.loc[frame['date'].ge(test_start)].copy()

    for fam in ('lean_t1_txo', 'regclim_gam', 'direct_prob_logit', 'emb_knn_multi'):
        cfg = V5GoalConfig(
            name=f'test_{fam}',
            family=fam,
            horizon_sources={h: (True, False, False) for h in HORIZONS},
            training_days=220,
            calibration_days=80,
            min_feature_days=30,
        )
        suite = fit_v5_goal_suite(frame, cal, test_start, cfg)
        preds = predict_v5_goal_suite(suite, test_rows)
        assert len(preds) == len(test_rows) * len(HORIZONS)
        assert preds['probability_up'].notna().all()
        assert preds['probability_up'].between(1e-6, 1.0 - 1e-6).all()

    try:
        import lightgbm  # noqa: F401
        has_lgb = True
    except ImportError:
        has_lgb = False
    if has_lgb:
        for fam in ('regclim_mono_lgbm', 'direct_prob_lgbm'):
            cfg = V5GoalConfig(
                name=f'test_{fam}',
                family=fam,
                horizon_sources={h: (True, False, False) for h in HORIZONS},
                training_days=220,
                calibration_days=80,
                min_feature_days=30,
            )
            suite = fit_v5_goal_suite(frame, cal, test_start, cfg)
            preds = predict_v5_goal_suite(suite, test_rows)
            assert len(preds) == len(test_rows) * len(HORIZONS)
            assert preds['probability_up'].notna().all()
            assert preds['probability_up'].between(1e-6, 1.0 - 1e-6).all()

    # Hermetic gating check: turning TXO off means perturbing TXO 99x gives identical predictions
    no_txo_cfg = V5GoalConfig(
        name='no_txo',
        family='direct_prob_logit',
        horizon_sources={h: (False, False, False) for h in HORIZONS},
        training_days=220,
        calibration_days=80,
        min_feature_days=30,
    )
    txo_pert = txo.copy()
    for c in txo.columns:
        if c != 'date':
            txo_pert[c] = txo_pert[c] * 99.0 + 5.0
    panel2 = add_v5_goal_interactions(add_v5_features(prices, cal, txo_market=txo_pert), prices, cal)
    frame2 = targets.merge(panel2, on=['date', 'ticker'], how='left', suffixes=('', '_p'))
    frame2 = frame2.drop(columns=[c for c in frame2.columns if c.endswith('_p')])

    s1 = fit_v5_goal_suite(frame, cal, test_start, no_txo_cfg)
    s2 = fit_v5_goal_suite(frame2, cal, test_start, no_txo_cfg)
    p1 = predict_v5_goal_suite(s1, frame.loc[frame['date'].ge(test_start)])['probability_up'].to_numpy()
    p2 = predict_v5_goal_suite(s2, frame2.loc[frame2['date'].ge(test_start)])['probability_up'].to_numpy()
    assert np.allclose(p1, p2, atol=1e-12, rtol=1e-10)
