"""Unit tests for standalone V4 multi-architecture strategy lab."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from twquant.horizon_v4_lab import (
    add_v4_features,
    build_statutory_hurdle_map,
    build_v4_strategy_catalog,
    historical_statutory_actions,
    prefix_audit_v4,
)
from twquant.universe import TRAINING_TICKERS


def _synthetic_prices(n_days: int = 120):
    rng = np.random.default_rng(7)
    cal = pd.bdate_range('2025-01-02', periods=n_days)
    tickers = list(TRAINING_TICKERS) + ['0050', '2412']
    rows = []
    for tk in tickers:
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=n_days)))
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


def test_v4_prefix_audit_and_external_isolation():
    prices, cal = _synthetic_prices(110)
    cutoffs = (cal[75], cal[95])
    audit = prefix_audit_v4(prices, cal, cutoffs=cutoffs)
    assert audit['passed'] is True
    assert audit['compared_cells'] > 0
    assert audit['feature_count'] >= 40

    # External-stock perturbation must leave Fixed-10 features bit-for-bit identical
    clean = add_v4_features(prices, cal)
    pert = prices.copy()
    ext = ~pert['ticker'].isin(TRAINING_TICKERS)
    pert.loc[ext, ['open', 'high', 'low', 'close']] *= 17.3
    pert_df = add_v4_features(pert, cal)

    fcols = [c for c in clean.columns if c.startswith('f_')]
    a = clean.loc[clean['ticker'].isin(TRAINING_TICKERS), fcols].to_numpy(dtype=float)
    b = pert_df.loc[pert_df['ticker'].isin(TRAINING_TICKERS), fcols].to_numpy(dtype=float)
    assert np.allclose(a, b, atol=1e-12, rtol=1e-10, equal_nan=True)


def test_statutory_corporate_action_hurdle(tmp_path: Path):
    sample = dict(
        stat='OK',
        fields=['資料日期', '股票代號', '股票名稱', '除權息前收盤價', '除權息參考價', '權值+息值', '權/息', '開盤競價基準'],
        data=[
            ['115年07月02日', '2330', '台積電', '1000.0', '995.0', '5.0', '息', '995.0'],
            ['115年07月03日', '2881', '富邦金', '100.0', '90.0', '10.0', '權息', '90.0'],
        ],
    )
    fp = tmp_path / '20260701-20260731.json'
    fp.write_text(json.dumps(sample), encoding='utf-8')
    df, meta = historical_statutory_actions([fp])
    assert meta['count'] == 2
    held = pd.DataFrame(
        [
            dict(date=pd.Timestamp('2026-07-01'), ticker='2330', horizon=1, target_date=pd.Timestamp('2026-07-02')),
            dict(date=pd.Timestamp('2026-07-01'), ticker='2881', horizon=5, target_date=pd.Timestamp('2026-07-08')),
        ]
    )
    hmap = build_statutory_hurdle_map(held, df, horizons=(1, 5, 10))
    assert np.isclose(hmap[(pd.Timestamp('2026-07-01'), '2330', 1)], 0.005, atol=1e-9)
    assert np.isclose(hmap[(pd.Timestamp('2026-07-01'), '2881', 5)], 0.10, atol=1e-9)


def test_v4_catalog_diversity():
    cat = build_v4_strategy_catalog()
    assert len(cat) == 8
    families = {c.family for c in cat.values()}
    assert {'phys_floor', 'lgbm', 'catboost', 'mlp', 'spline_gam', 'regime_long', 'cb_multiquantile', 'genai_cdin'} == families


def test_v4_unified_specs_and_1950_overlay():
    from twquant.horizon_v4 import V4_TASK, apply_1950_evening_overlay, v4_member_specs

    assert V4_TASK == '2000_future_open_above_anchor_close_v4'
    specs = v4_member_specs()
    assert set(specs.keys()) == {1, 5, 10, 30}
    for h, members in specs.items():
        assert len(members) == 4, f'Expected 4 diverse experts for horizon {h}'

    d = pd.Timestamp('2026-12-07')
    t1 = pd.DataFrame([
        dict(date=d, ticker='2330', horizon=1, probability_up=0.50, threshold=0.5),
        dict(date=d, ticker='2881', horizon=1, probability_up=0.50, threshold=0.5),
    ])
    rows = pd.DataFrame([
        dict(date=d, ticker='2330', f_beta_overnight_stab=1.1, f_beta_sector=0.6, f_overnight_vol_20=0.012, f_volatility_20=0.018),
        dict(date=d, ticker='2881', f_beta_overnight_stab=0.7, f_beta_sector=-0.4, f_overnight_vol_20=0.008, f_volatility_20=0.012),
    ])
    up_overlay = apply_1950_evening_overlay(t1, rows, {d: dict(ret_tx_intra_night=0.012, ret_tx=0.012, ret_zef=0.018, ret_qff=0.020)})
    assert up_overlay.loc[up_overlay['ticker'].eq('2330'), 'probability_up'].iloc[0] > 0.65
    assert up_overlay.loc[up_overlay['ticker'].eq('2881'), 'probability_up'].iloc[0] > 0.50
    # Missing date leaves probabilities bit-for-bit unchanged
    no_overlay = apply_1950_evening_overlay(t1, rows, {})
    assert np.allclose(no_overlay['probability_up'].to_numpy(), t1['probability_up'].to_numpy())
