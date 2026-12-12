"""Unit tests for V5 data upgrades, multi-view causal embeddings, and causal online prior."""

import numpy as np
import pandas as pd

from twquant.horizon_v5_opt import (
    V5CausalEmbedder,
    add_v5_features,
    build_causal_online_prior_series,
    build_v5_strategy_catalog,
    prefix_audit_v5,
)
from twquant.universe import TRAINING_TICKERS


def _synth_v5_panel(n_days: int = 120):
    rng = np.random.default_rng(19)
    cal = pd.bdate_range('2025-01-02', periods=n_days)
    tickers = list(TRAINING_TICKERS) + ['0050', '2412']
    rows = []
    for tk in tickers:
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, size=n_days)))
        op = px * (1.0 + rng.normal(0.0, 0.005, size=n_days))
        hi = np.maximum(op, px) * (1.0 + np.abs(rng.normal(0.0, 0.006, size=n_days)))
        lo = np.minimum(op, px) * (1.0 - np.abs(rng.normal(0.0, 0.006, size=n_days)))
        vol = rng.integers(500_000, 5_000_000, size=n_days).astype(float)
        avail = cal.tz_localize('Asia/Taipei').tz_convert('UTC') + pd.Timedelta(hours=18)
        rows.append(
            pd.DataFrame(
                dict(
                    date=cal,
                    ticker=tk,
                    open=op,
                    high=hi,
                    low=lo,
                    close=px,
                    adj_close=px,
                    volume=vol,
                    available_at=avail,
                )
            )
        )
    return pd.concat(rows, ignore_index=True), cal


def test_v5_prefix_audit_and_embedder():
    prices, cal = _synth_v5_panel(115)
    audit = prefix_audit_v5(prices, cal, cutoffs=(cal[80], cal[100]))
    assert audit['passed'] is True
    assert audit['compared_cells'] > 0

    panel = add_v5_features(prices, cal)
    core_tr = panel.loc[panel['ticker'].isin(TRAINING_TICKERS) & panel['date'].le(cal[90])].copy()
    emb = V5CausalEmbedder.fit(core_tr, min_feature_days=20)
    gmm_p, kpca = emb.transform_market(panel.loc[panel['date'].gt(cal[90])])
    seq_e = emb.transform_sequence(panel.loc[panel['date'].gt(cal[90])])
    assert gmm_p.shape[1] == 5
    assert kpca.shape[1] == 6
    assert seq_e.shape[1] == 6
    assert np.all(np.isfinite(gmm_p)) and np.all(np.isfinite(kpca)) and np.all(np.isfinite(seq_e))


def test_causal_online_prior_no_future_leakage():
    cal = pd.bdate_range('2025-01-02', periods=40)
    # Build two frames identical through day 25, drastically different after day 25
    def _mk(tail_ret: float):
        rows = []
        for idx, d in enumerate(cal[:-5]):
            td = cal[idx + 5]
            ret = 0.01 if idx < 20 else tail_ret
            for tk in TRAINING_TICKERS:
                rows.append(dict(date=d, ticker=tk, target_date_5=td, return_5=ret))
        return pd.DataFrame(rows)

    p1 = build_causal_online_prior_series(_mk(0.05), cal, horizon=5)
    p2 = build_causal_online_prior_series(_mk(-0.20), cal, horizon=5)
    # For dates strictly before cal[25] (when idx=20's target_date_5 matures!), both series MUST be identical!
    mask = p1['date'] < cal[25]
    assert np.allclose(p1.loc[mask, 'f_online_mat_ret'], p2.loc[mask, 'f_online_mat_ret'], equal_nan=True, atol=1e-12)


def test_v5_catalog():
    cat = build_v5_strategy_catalog()
    assert len(cat) == 5
    assert {'mono_lgbm', 'mono_catboost', 'emb_knn', 'deep_resnet_mlp', 'online_regime_cure'} == {c.family for c in cat.values()}
