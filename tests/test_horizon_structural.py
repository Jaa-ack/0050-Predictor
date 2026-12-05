"""Tests for the standalone structural multi-horizon opening forecast strategy."""

import numpy as np
import pandas as pd
import pytest

from twquant.horizon_next.actions import Action
from twquant.horizon_structural import (
    StructuralConfig,
    add_structural_features,
    best_structural_configs,
    bin_log_odds_pool,
    fit_structural_suite,
    predict_structural_suite,
    prefix_audit_structural,
    twse_tick_size,
)
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.universe import TRAINING_TICKERS


def _synthetic_market(days=460, seed=20261205, extra_tickers=('3045', '2412', '0050', '1216')):
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range('2024-01-02', periods=days)
    tickers = (*TRAINING_TICKERS, *extra_tickers)
    market_close = rng.normal(0.0005, 0.011, size=days)
    market_gap = rng.normal(0.0003, 0.007, size=days)
    tech_fin = rng.normal(0.0, 0.006, size=days)
    # Evening session on anchor day i predicts the NEXT morning's gap (i + 1)
    next_gap = np.r_[market_gap[1:], 0.0]
    next_tf = np.r_[tech_fin[1:], 0.0]
    evening_tx = 0.75 * next_gap + rng.normal(0.0, 0.003, size=days)
    evening_te = evening_tx + 0.60 * next_tf + rng.normal(0.0, 0.003, size=days)
    tech_set = {'2330', '2454', '2317', '2308', '3711', '2383', '3037'}

    rows = []
    for idx, ticker in enumerate(tickers):
        if ticker in {'3045', '2412'}:
            base_price = 115.0 if ticker == '3045' else 125.0
            beta_m, beta_s, idio_gap, idio_day = 0.10, -0.15, 0.0025, 0.0035
        elif ticker in {'2881', '2891'}:
            base_price = 42.0 if ticker == '2891' else 88.0
            beta_m, beta_s, idio_gap, idio_day = 0.65, -0.55, 0.0055, 0.0085
        elif ticker == '1303':
            base_price = 55.0
            beta_m, beta_s, idio_gap, idio_day = 0.75, -0.25, 0.0070, 0.0110
        else:
            base_price = 120.0 + 90.0 * (idx % 6)
            beta_m = 1.15 if ticker in tech_set else 0.90
            beta_s = 0.45 if ticker in tech_set else 0.0
            idio_gap, idio_day = 0.011, 0.016

        close_prev = base_price
        prev_loc = 0.5
        for i, day in enumerate(calendar):
            tick = float(twse_tick_size(np.array([close_prev]), pd.DatetimeIndex([day]))[0])
            raw_gap = (
                beta_m * market_gap[i]
                + beta_s * tech_fin[i] * 0.5
                - 0.0045 * (prev_loc - 0.5)
                + rng.normal(0.0, idio_gap)
            )
            opened = max(tick, round((close_prev * (1.0 + raw_gap)) / tick) * tick)
            intraday = beta_m * market_close[i] + beta_s * tech_fin[i] + rng.normal(0.0, idio_day)
            closed = max(tick, round((opened * (1.0 + intraday)) / tick) * tick)
            spread = max(tick, abs(closed - opened) + abs(rng.normal(0.0, idio_day * close_prev * 0.8)))
            high = max(opened, closed) + round((spread * rng.uniform(0.1, 0.6)) / tick) * tick
            low = max(tick, min(opened, closed) - round((spread * rng.uniform(0.1, 0.6)) / tick) * tick)
            prev_loc = (closed - low) / (high - low) if high > low else 0.5
            vol = float(rng.integers(500_000, 15_000_000))
            avail = pd.Timestamp(day, tz='Asia/Taipei').tz_convert('UTC') + pd.Timedelta(hours=19, minutes=30)
            rows.append(
                dict(
                    date=day,
                    ticker=ticker,
                    open=opened,
                    high=high,
                    low=low,
                    close=closed,
                    adj_close=closed,
                    volume=vol,
                    available_at=avail,
                )
            )
            close_prev = closed
    prices = pd.DataFrame(rows)
    evening = pd.DataFrame(
        dict(
            date=calendar,
            f_evening_tx_open=evening_tx,
            f_evening_te_open=evening_te,
            f_evening_te_minus_tx=evening_te - evening_tx,
        )
    )
    return prices, calendar, evening


def test_twse_tick_size_statutory_schedule_and_2027_change():
    prices = np.array([9.5, 10.0, 49.95, 50.0, 99.9, 100.0, 499.5, 500.0, 999.0, 1000.0, 1500.0])
    before = pd.DatetimeIndex(['2026-12-05'] * len(prices))
    after = pd.DatetimeIndex(['2027-07-05'] * len(prices))
    np.testing.assert_allclose(
        twse_tick_size(prices, before),
        [0.01, 0.05, 0.05, 0.1, 0.1, 0.5, 0.5, 1.0, 1.0, 5.0, 5.0],
    )
    np.testing.assert_allclose(
        twse_tick_size(prices, after),
        [0.01, 0.05, 0.05, 0.1, 0.1, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0],
    )


def test_structural_features_pass_causal_prefix_audit_and_reject_leak():
    prices, calendar, evening = _synthetic_market(days=180, seed=11)
    cutoffs = (calendar[90], calendar[140], calendar[-1])
    audit = prefix_audit_structural(prices, calendar, evening=evening, cutoffs=cutoffs)
    assert audit['passed'] is True
    assert audit['compared_cells'] > 0

    def leaky_builder(sub_prices, sub_cal, sub_ev):
        panel = add_structural_features(sub_prices, sub_cal, evening=sub_ev)
        panel['f_leaky_future'] = panel.groupby('ticker')['reference_close'].shift(-1)
        return panel

    bad = prefix_audit_structural(prices, calendar, evening=evening, cutoffs=cutoffs, builder=leaky_builder)
    assert bad['passed'] is False


def test_fixed_ten_isolation_under_external_perturbation():
    prices, calendar, evening = _synthetic_market(days=360, seed=21)
    panel = add_structural_features(prices, calendar, evening=evening)
    targets = build_targets(prices, calendar, sorted(prices.ticker.unique()))
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

    perturbed_prices = prices.copy()
    ext_mask = ~perturbed_prices.ticker.isin(TRAINING_TICKERS)
    perturbed_prices.loc[ext_mask, ['open', 'high', 'low', 'close', 'adj_close']] *= 17.3
    perturbed_prices.loc[ext_mask, 'volume'] *= 9.0
    panel2 = add_structural_features(perturbed_prices, calendar, evening=evening)
    targets2 = build_targets(perturbed_prices, calendar, sorted(perturbed_prices.ticker.unique()))
    frame2 = targets2.merge(panel2, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame2 = frame2.drop(columns=[c for c in frame2.columns if c.endswith('_p')])

    test_start = calendar[300]
    cfg = StructuralConfig(
        formulation='student_t_hurdle',
        structure='decoupled',
        learner='rff_ridge',
        weighting='group_dro',
        reconciliation='path_reconciled',
        calibration='causal_prior_shift',
        use_evening=True,
        training_days=140,
        calibration_days=50,
    )
    suite1 = fit_structural_suite(frame, calendar, test_start, cfg)
    suite2 = fit_structural_suite(frame2, calendar, test_start, cfg)

    test_core1 = frame.loc[frame.date.ge(test_start) & frame.ticker.isin(TRAINING_TICKERS)].copy()
    test_core2 = frame2.loc[frame2.date.ge(test_start) & frame2.ticker.isin(TRAINING_TICKERS)].copy()
    pred1 = predict_structural_suite(suite1, test_core1)
    pred2 = predict_structural_suite(suite2, test_core2)
    np.testing.assert_allclose(pred1['probability_up'].to_numpy(), pred2['probability_up'].to_numpy(), atol=1e-12)


def test_zero_shot_tick_hurdle_extrapolates_to_low_vol_external_stock():
    prices, calendar, evening = _synthetic_market(days=360, seed=31)
    panel = add_structural_features(prices, calendar, evening=evening)
    targets = build_targets(prices, calendar, sorted(prices.ticker.unique()))
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

    test_start = calendar[300]
    cfg = StructuralConfig(
        formulation='student_t_hurdle',
        structure='decoupled',
        learner='ridge_huber',
        weighting='neff_decay',
        reconciliation='independent',
        calibration='raw_half',
        training_days=140,
        calibration_days=50,
    )
    suite = fit_structural_suite(frame, calendar, test_start, cfg)
    sample = frame.loc[frame.date.eq(test_start) & frame.ticker.isin(['3045', '2454'])].copy()
    # Set identical neutral features except tick-size / overnight volatility physics
    p_neutral = sample.copy()
    for col in p_neutral.columns:
        if col.startswith('f_') and col not in {
            'f_tick_pct', 'f_overnight_vol_20', 'f_overnight_vol_60', 'f_volatility_20',
            'f_volatility_60', 'f_tick_to_overnight_vol', 'f_tie_rate_60',
        }:
            p_neutral[col] = 0.0
    p_neutral.loc[p_neutral.ticker.eq('3045'), 'f_tick_pct'] = 0.0045
    p_neutral.loc[p_neutral.ticker.eq('3045'), ['f_overnight_vol_20', 'f_overnight_vol_60', 'f_volatility_20']] = 0.0025
    p_neutral.loc[p_neutral.ticker.eq('2454'), 'f_tick_pct'] = 0.0012
    p_neutral.loc[p_neutral.ticker.eq('2454'), ['f_overnight_vol_20', 'f_overnight_vol_60', 'f_volatility_20']] = 0.0250

    out = predict_structural_suite(suite, p_neutral)
    h1 = out.loc[out.horizon.eq(1)].set_index('ticker')['probability_up']
    assert h1['3045'] < h1['2454'] - 0.12
    assert h1['3045'] < 0.42


def test_decoupled_evening_signal_flips_high_beta_direction_and_propagates_to_h5():
    prices, calendar, evening = _synthetic_market(days=360, seed=41)
    panel = add_structural_features(prices, calendar, evening=evening)
    targets = build_targets(prices, calendar, sorted(prices.ticker.unique()))
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

    test_start = calendar[300]
    cfg = StructuralConfig(
        formulation='student_t_hurdle',
        structure='decoupled',
        learner='ridge_huber',
        weighting='neff_decay',
        reconciliation='path_reconciled',
        calibration='raw_half',
        use_evening=True,
        training_days=140,
        calibration_days=50,
    )
    suite = fit_structural_suite(frame, calendar, test_start, cfg)
    day_rows = frame.loc[frame.date.eq(test_start) & frame.ticker.isin(['2454', '3045'])].copy()
    up_rows = day_rows.assign(f_evening_tx_open=0.025, f_evening_te_open=0.030, f_evening_te_minus_tx=0.005)
    dn_rows = day_rows.assign(f_evening_tx_open=-0.025, f_evening_te_open=-0.030, f_evening_te_minus_tx=-0.005)

    p_up = predict_structural_suite(suite, up_rows)
    p_dn = predict_structural_suite(suite, dn_rows)
    for h in (1, 5):
        u = p_up.loc[p_up.horizon.eq(h)].set_index('ticker')['probability_up']
        d = p_dn.loc[p_dn.horizon.eq(h)].set_index('ticker')['probability_up']
        assert u['2454'] > d['2454']
        assert (u['2454'] - d['2454']) > (u['3045'] - d['3045'])


def test_physical_cash_hurdle_reduces_up_probability_monotonically():
    prices, calendar, evening = _synthetic_market(days=360, seed=51)
    panel = add_structural_features(prices, calendar, evening=evening)
    targets = build_targets(prices, calendar, sorted(prices.ticker.unique()))
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

    test_start = calendar[300]
    cfg = StructuralConfig(
        formulation='student_t_hurdle',
        structure='decoupled',
        learner='ridge_huber',
        reconciliation='independent',
        calibration='temp_climatology',
        training_days=140,
        calibration_days=50,
    )
    suite = fit_structural_suite(frame, calendar, test_start, cfg)
    row = frame.loc[frame.date.eq(test_start) & frame.ticker.eq('2330')].copy()
    p0 = predict_structural_suite(suite, row, cash_yields={(test_start, '2330', 10): 0.0})
    p5 = predict_structural_suite(suite, row, cash_yields={(test_start, '2330', 10): 0.05})
    v0 = float(p0.loc[p0.horizon.eq(10), 'probability_up'].iloc[0])
    v5 = float(p5.loc[p5.horizon.eq(10), 'probability_up'].iloc[0])
    assert v5 < v0 - 0.08


def test_all_formulations_and_learners_produce_bounded_complete_predictions():
    prices, calendar, evening = _synthetic_market(days=340, seed=61)
    panel = add_structural_features(prices, calendar, evening=evening)
    targets = build_targets(prices, calendar, sorted(prices.ticker.unique()))
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])
    test_start = calendar[285]
    test_rows = frame.loc[frame.date.ge(test_start)].copy()
    # Inject a completely NaN row to test graceful fallback
    test_rows.loc[test_rows.index[0], [c for c in test_rows.columns if c.startswith('f_')]] = np.nan

    configs = [
        StructuralConfig(formulation='binary_logistic', structure='pooled', learner='ridge_huber', training_days=120, calibration_days=45),
        StructuralConfig(formulation='student_t_hurdle', structure='decoupled', learner='rff_ridge', weighting='group_dro', calibration='causal_prior_shift', training_days=120, calibration_days=45),
        StructuralConfig(formulation='ordered_three_class', structure='decoupled', learner='ridge_huber', calibration='temp_climatology', training_days=120, calibration_days=45),
        StructuralConfig(formulation='quantile_crps', structure='decoupled', learner='ridge_huber', calibration='temp_climatology', training_days=120, calibration_days=45),
        StructuralConfig(formulation='student_t_hurdle', structure='decoupled', learner='mlp_ensemble', calibration='bounded_adaptive', training_days=120, calibration_days=45),
    ]
    for cfg in configs:
        suite = fit_structural_suite(frame, calendar, test_start, cfg)
        out = predict_structural_suite(suite, test_rows)
        assert len(out) == len(test_rows) * len(HORIZONS)
        assert out['probability_up'].notna().all()
        assert out['probability_up'].between(1e-6, 1.0 - 1e-6).all()
        assert out['threshold'].between(0.44, 0.56).all()


def test_bin_log_odds_pool_handles_missing_and_penalizes_redundant_experts():
    rng = np.random.default_rng(7)
    n = 300
    s1 = rng.normal(0, 1, n)
    s2 = rng.normal(0, 1, n)
    y = (s1 + s2 + rng.normal(0, 0.8, n) > 0).astype(float)
    from scipy.special import expit
    # Expert 0 and Expert 1 are identical copies (redundant), Expert 2 is independent
    e0 = expit(1.0 * s1)
    e1 = e0.copy()
    e2 = expit(1.0 * s2)
    train_mat = np.column_stack([e0, e1, e2])
    weights = bin_log_odds_pool(train_mat, y)
    # Independent expert e2 should get roughly equal combined share to (e0 + e1), NOT half!
    assert abs((weights[0] + weights[1]) - weights[2]) < 0.20
    assert np.isclose(weights.sum(), 1.0)


def test_skew_student_t_hurdle_fits_and_respects_asymmetry():
    prices, calendar, evening = _synthetic_market(days=340, seed=71)
    panel = add_structural_features(prices, calendar, evening=evening)
    targets = build_targets(prices, calendar, sorted(prices.ticker.unique()))
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])
    test_start = calendar[285]
    cfg = StructuralConfig(
        formulation='skew_student_t_hurdle',
        structure='decoupled',
        learner='ridge_huber',
        weighting='neff_decay',
        reconciliation='path_reconciled',
        calibration='temp_climatology',
        use_evening=True,
        training_days=120,
        calibration_days=45,
    )
    suite = fit_structural_suite(frame, calendar, test_start, cfg)
    out = predict_structural_suite(suite, frame.loc[frame.date.ge(test_start)])
    assert out['probability_up'].notna().all()
    assert out['probability_up'].between(1e-6, 1.0 - 1e-6).all()
    assert all(0.55 <= suite.horizons[h].skew_xi <= 1.75 for h in HORIZONS)


def test_zero_mu_shift_and_best_structural_configs_api():
    cfgs = best_structural_configs(include_evening=True)
    assert set(cfgs) == set(HORIZONS)
    assert cfgs[1].formulation == 'ordered_three_class'
    assert cfgs[1].fit_mu_shift is False
    assert cfgs[5].formulation == 'quantile_crps'
    prices, calendar, evening = _synthetic_market(days=340, seed=81)
    panel = add_structural_features(prices, calendar, evening=evening)
    targets = build_targets(prices, calendar, sorted(prices.ticker.unique()))
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])
    cfg_zero = StructuralConfig(
        formulation='ordered_three_class',
        structure='decoupled',
        use_evening=True,
        fit_mu_shift=False,
        training_days=120,
        calibration_days=45,
    )
    suite = fit_structural_suite(frame, calendar, calendar[285], cfg_zero)
    assert all(suite.horizons[h].mu_shift == 0.0 for h in HORIZONS)

