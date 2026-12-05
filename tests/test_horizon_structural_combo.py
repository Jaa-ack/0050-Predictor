"""TDD tests for the standalone combinatorial structural optimization strategy."""

import numpy as np
import pandas as pd
import pytest

from twquant.horizon_structural import twse_tick_size
from twquant.horizon_structural_combo import (
    ComboConfig,
    add_combo_features,
    best_combo_configs,
    build_slow_flow_macro_features,
    enumerate_factorial_configs,
    fit_combo_suite,
    fit_unified_combo,
    predict_combo_suite,
    predict_unified_combo,
    prefix_audit_combo,
)
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.universe import TRAINING_TICKERS


def _synthetic_full_market(days=360, seed=20261206, extra_tickers=('3045', '2412', '6919', '0050')):
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range('2024-01-02', periods=days)
    tickers = (*TRAINING_TICKERS, *extra_tickers)

    # Inject a realistic bull phase followed by a high-vol bear stress regime
    mkt_close = rng.normal(0.0008, 0.010, size=days)
    mkt_gap = rng.normal(0.0004, 0.006, size=days)
    b0, b1 = int(days * 0.50), int(days * 0.65)
    if b1 > b0:
        mkt_close[b0:b1] = rng.normal(-0.006, 0.022, size=b1 - b0)
        mkt_gap[b0:b1] = rng.normal(-0.004, 0.014, size=b1 - b0)
    tech_fin = rng.normal(0.0012, 0.006, size=days)

    next_gap = np.r_[mkt_gap[1:], 0.0]
    next_tf = np.r_[tech_fin[1:], 0.0]
    evening_tx = 0.70 * next_gap + rng.normal(0.0, 0.003, size=days)
    evening_te = evening_tx + 0.55 * next_tf + rng.normal(0.0, 0.003, size=days)
    tech_set = {'2330', '2454', '2317', '2308', '3711', '2383', '3037'}

    rows = []
    flow_rows = []
    for idx, ticker in enumerate(tickers):
        if ticker in {'3045', '2412'}:
            p0, bm, bs, ig, iday = 115.0, 0.12, -0.15, 0.0025, 0.0035
        elif ticker in {'2881', '2891'}:
            p0, bm, bs, ig, iday = 65.0, 0.65, -0.55, 0.0055, 0.0085
        else:
            p0 = 120.0 + 85.0 * (idx % 6)
            bm = 1.15 if ticker in tech_set else 0.90
            bs = 0.45 if ticker in tech_set else 0.0
            ig, iday = 0.011, 0.016

        close_prev = p0
        prev_loc = 0.5
        for i, day in enumerate(calendar):
            tick = float(twse_tick_size(np.array([close_prev]), pd.DatetimeIndex([day]))[0])
            raw_gap = bm * mkt_gap[i] + bs * tech_fin[i] * 0.5 - 0.005 * (prev_loc - 0.5) + rng.normal(0.0, ig)
            opened = max(tick, round((close_prev * (1.0 + raw_gap)) / tick) * tick)
            intraday = bm * mkt_close[i] + bs * tech_fin[i] + rng.normal(0.0, iday)
            closed = max(tick, round((opened * (1.0 + intraday)) / tick) * tick)
            spread = max(tick, abs(closed - opened) + abs(rng.normal(0.0, iday * close_prev * 0.8)))
            high = max(opened, closed) + round((spread * rng.uniform(0.1, 0.6)) / tick) * tick
            low = max(tick, min(opened, closed) - round((spread * rng.uniform(0.1, 0.6)) / tick) * tick)
            prev_loc = (closed - low) / (high - low) if high > low else 0.5
            vol = float(rng.integers(500_000, 15_000_000))
            avail = pd.Timestamp(day, tz='Asia/Taipei').tz_convert('UTC') + pd.Timedelta(hours=19, minutes=30)
            rows.append(dict(date=day, ticker=ticker, open=opened, high=high, low=low, close=closed, adj_close=closed, volume=vol, available_at=avail))
            # Omit flow for '6919' to test graceful missing-ticker degradation
            if ticker != '6919':
                flow_rows.append(
                    dict(
                        date=day,
                        ticker=ticker,
                        f_inst_foreign_1d=float(rng.normal(0.0, 0.4)),
                        f_inst_foreign_5d=float(rng.normal(0.0, 0.8)),
                        f_inst_trust_5d=float(rng.normal(0.0, 0.3)),
                        f_inst_dealer_1d=float(rng.normal(0.0, 0.2)),
                        f_margin_chg5=float(rng.normal(0.0, 0.05)),
                        f_short_ratio=float(abs(rng.normal(0.05, 0.03))),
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
    futures_struct = pd.DataFrame(
        dict(
            date=calendar,
            f_tx_basis_1345=0.25 * next_gap + rng.normal(0.0, 0.002, size=days),
            f_te_basis_1345=0.30 * next_gap + 0.20 * next_tf + rng.normal(0.0, 0.0025, size=days),
            f_tx_reg_close_loc=rng.uniform(-0.5, 0.5, size=days),
            f_te_reg_close_loc=rng.uniform(-0.5, 0.5, size=days),
            f_prev_tx_night_ret=rng.normal(0.0, 0.008, size=days),
            f_prev_te_night_ret=rng.normal(0.0, 0.010, size=days),
            f_prev_tx_night_range=np.abs(rng.normal(0.01, 0.005, size=days)),
            f_prev_te_night_range=np.abs(rng.normal(0.012, 0.006, size=days)),
        )
    )
    slow_market = pd.DataFrame(
        dict(
            date=calendar,
            f_macro_vix=16.0 + np.where(np.arange(days) >= 180, 10.0, 0.0) + rng.normal(0.0, 1.5, size=days),
            f_macro_vix_chg5=rng.normal(0.0, 0.12, size=days),
            f_macro_term_spread=rng.normal(0.4, 0.2, size=days),
            f_macro_dgs10_chg5=rng.normal(0.0, 0.08, size=days),
            f_macro_fx_ret=rng.normal(0.0, 0.003, size=days),
            f_macro_fx_ret5=rng.normal(0.0, 0.008, size=days),
            f_us_smh_ret1=rng.normal(0.0, 0.018, size=days),
            f_us_smh_ret5=rng.normal(0.0, 0.035, size=days),
            f_us_tsm_ret1=rng.normal(0.0, 0.020, size=days),
            f_us_tsm_ret5=rng.normal(0.0, 0.040, size=days),
            f_us_spy_ret5=rng.normal(0.0, 0.020, size=days),
            f_us_xlf_ret5=rng.normal(0.0, 0.020, size=days),
        )
    )
    slow_stock = pd.DataFrame(flow_rows)
    return prices, calendar, evening, futures_struct, slow_market, slow_stock


def test_enumerate_factorial_configs_produces_all_32_unique_subsets():
    combos = enumerate_factorial_configs()
    assert len(combos) == 32
    assert 'BASE' in combos
    assert 'A+B+C+D+E' in combos
    for axis in ('A', 'B', 'C', 'D', 'E'):
        assert axis in combos
    flags = {
        (c.use_micro_plus, c.use_futures_struct, c.use_slow_flow_macro, c.use_downside_regime, c.use_hetero_weak)
        for c in combos.values()
    }
    assert len(flags) == 32


def test_combo_features_pass_causal_prefix_audit_and_reject_leak():
    prices, calendar, evening, fut, sm, ss = _synthetic_full_market(days=180, seed=101)
    cutoffs = (calendar[90], calendar[135], calendar[-1])
    audit = prefix_audit_combo(prices, calendar, evening=evening, futures_struct=fut, slow_market=sm, slow_stock=ss, cutoffs=cutoffs)
    assert audit['passed'] is True
    assert audit['compared_cells'] > 0

    def leaky_builder(p, c, ev, f_s, s_m, s_s):
        panel = add_combo_features(p, c, evening=ev, futures_struct=f_s, slow_market=s_m, slow_stock=s_s)
        panel['f_leaky_lead'] = panel.groupby('ticker')['reference_close'].shift(-1)
        return panel

    bad = prefix_audit_combo(prices, calendar, evening=evening, futures_struct=fut, slow_market=sm, slow_stock=ss, cutoffs=cutoffs, builder=leaky_builder)
    assert bad['passed'] is False


def test_combo_fixed_ten_isolation_under_external_perturbation():
    prices, calendar, evening, fut, sm, ss = _synthetic_full_market(days=320, seed=202)
    panel1 = add_combo_features(prices, calendar, evening=evening, futures_struct=fut, slow_market=sm, slow_stock=ss)
    targets1 = build_targets(prices, calendar, sorted(prices['ticker'].unique()))
    frame1 = targets1.merge(panel1, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame1 = frame1.drop(columns=[c for c in frame1.columns if c.endswith('_p')])

    prices2 = prices.copy()
    ext = ~prices2['ticker'].isin(TRAINING_TICKERS)
    prices2.loc[ext, ['open', 'high', 'low', 'close', 'adj_close']] *= 17.3
    prices2.loc[ext, 'volume'] *= 9.0
    ss2 = ss.copy()
    ext_ss = ~ss2['ticker'].isin(TRAINING_TICKERS)
    for col in [c for c in ss2.columns if c.startswith('f_')]:
        ss2.loc[ext_ss, col] = ss2.loc[ext_ss, col] * 50.0 + 7.0

    panel2 = add_combo_features(prices2, calendar, evening=evening, futures_struct=fut, slow_market=sm, slow_stock=ss2)
    targets2 = build_targets(prices2, calendar, sorted(prices2['ticker'].unique()))
    frame2 = targets2.merge(panel2, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame2 = frame2.drop(columns=[c for c in frame2.columns if c.endswith('_p')])

    cfg_all = ComboConfig(
        use_micro_plus=True,
        use_futures_struct=True,
        use_slow_flow_macro=True,
        use_downside_regime=True,
        use_hetero_weak=True,
        training_days=130,
        calibration_days=45,
    )
    test_start = calendar[265]
    s1 = fit_combo_suite(frame1, calendar, test_start, cfg_all)
    s2 = fit_combo_suite(frame2, calendar, test_start, cfg_all)

    core1 = frame1.loc[frame1['date'].ge(test_start) & frame1['ticker'].isin(TRAINING_TICKERS)].copy()
    core2 = frame2.loc[frame2['date'].ge(test_start) & frame2['ticker'].isin(TRAINING_TICKERS)].copy()
    p1 = predict_combo_suite(s1, core1)
    p2 = predict_combo_suite(s2, core2)
    np.testing.assert_allclose(p1['probability_up'].to_numpy(), p2['probability_up'].to_numpy(), atol=1e-12)


def test_direction_d_debias_sector_and_downside_stress_and_live_quantile_coefs():
    prices, calendar, evening, fut, sm, ss = _synthetic_full_market(days=340, seed=303)
    panel = add_combo_features(prices, calendar, evening=evening, futures_struct=fut, slow_market=sm, slow_stock=ss)
    targets = build_targets(prices, calendar, sorted(prices['ticker'].unique()))
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])
    test_start = calendar[280]

    cfg_d = ComboConfig(use_downside_regime=True, training_days=130, calibration_days=50)
    suite_d = fit_combo_suite(frame, calendar, test_start, cfg_d)
    for h in HORIZONS:
        # De-biased sector model must have exact zero intercept
        assert suite_d.horizons[h].sec_model is not None
        assert float(suite_d.horizons[h].sec_model.intercept_) == 0.0

    # Inject high market stress vs calm regime and check downside_kappa effect when active
    row = frame.loc[frame['date'].eq(test_start) & frame['ticker'].eq('2330')].copy()
    calm = row.assign(f_mkt_vol_ratio_20_60=-0.15, f_mkt_drawdown_60=-0.01, f_mkt_breadth_ma5=0.70, f_mkt_stress_index=0.0)
    stress = row.assign(f_mkt_vol_ratio_20_60=0.80, f_mkt_drawdown_60=-0.18, f_mkt_breadth_ma5=0.15, f_mkt_stress_index=3.0)
    suite_d.horizons[5].downside_kappa = 0.6
    p_calm = predict_combo_suite(suite_d, calm).loc[lambda d: d['horizon'].eq(5), 'probability_up'].iloc[0]
    p_stress = predict_combo_suite(suite_d, stress).loc[lambda d: d['horizon'].eq(5), 'probability_up'].iloc[0]
    assert p_stress < p_calm - 0.05

    # Fixed-alpha quantile_crps under direction D must keep non-zero Layer-2 stock coefficients!
    cfg_q = ComboConfig(
        formulation='quantile_crps',
        use_downside_regime=True,
        reconciliation='independent',
        training_days=130,
        calibration_days=50,
    )
    suite_q = fit_combo_suite(frame, calendar, test_start, cfg_q)
    max_abs_coef = float(np.max(np.abs(suite_q.horizons[5].stock_model.coef_)))
    assert max_abs_coef > 1e-4


def test_unified_per_horizon_strategy_and_missing_ticker_graceful_fallback():
    prices, calendar, evening, fut, sm, ss = _synthetic_full_market(days=330, seed=404)
    panel = add_combo_features(prices, calendar, evening=evening, futures_struct=fut, slow_market=sm, slow_stock=ss)
    targets = build_targets(prices, calendar, sorted(prices['ticker'].unique()))
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])
    test_start = calendar[275]
    test_rows = frame.loc[frame['date'].ge(test_start)].copy()

    cfgs_by_h = {
        1: ComboConfig(use_micro_plus=True, use_futures_struct=True, use_hetero_weak=True, training_days=125, calibration_days=45),
        5: ComboConfig(formulation='quantile_crps', use_downside_regime=True, reconciliation='independent', training_days=125, calibration_days=45),
        10: ComboConfig(use_slow_flow_macro=True, use_downside_regime=True, training_days=125, calibration_days=45),
        30: ComboConfig(formulation='student_t_hurdle', use_downside_regime=True, training_days=125, calibration_days=45),
    }
    unified = fit_unified_combo(frame, calendar, test_start, cfgs_by_h)
    pred = predict_unified_combo(unified, test_rows)
    assert len(pred) == len(test_rows) * len(HORIZONS)
    assert pred['probability_up'].notna().all()
    assert pred['probability_up'].between(1e-6, 1.0 - 1e-6).all()
    # Missing-flow ticker 6919 must still produce valid finite probabilities across all 4 horizons
    p6919 = pred.loc[pred['ticker'].eq('6919')]
    assert len(p6919) == len(test_rows.loc[test_rows['ticker'].eq('6919')]) * len(HORIZONS)
    assert p6919['probability_up'].notna().all()
    # Physical cash hurdle still works undiluted on unified strategy
    row = test_rows.loc[test_rows['date'].eq(test_start) & test_rows['ticker'].eq('2330')].copy()
    p0 = predict_unified_combo(unified, row, cash_yields={(test_start, '2330', 5): 0.0})
    p6 = predict_unified_combo(unified, row, cash_yields={(test_start, '2330', 5): 0.06})
    v0 = float(p0.loc[p0['horizon'].eq(5), 'probability_up'].iloc[0])
    v6 = float(p6.loc[p6['horizon'].eq(5), 'probability_up'].iloc[0])
    assert v6 < v0 - 0.05


def test_slow_flow_macro_builder_enforces_strict_t_minus_1_lag(tmp_path):
    cal = pd.bdate_range('2025-01-02', periods=40)
    prices = pd.DataFrame(
        [dict(date=d, ticker='2330', volume=10_000_000.0) for d in cal]
    )
    inst_rows = [
        dict(date=d.strftime('%Y-%m-%d'), stock_id='2330', name='Foreign_Investor', buy=1_000_000, sell=500_000, source='test')
        for d in cal
    ]
    margin_rows = [
        dict(date=d.strftime('%Y-%m-%d'), stock_id='2330', MarginPurchaseTodayBalance=1000 + i * 5, ShortSaleTodayBalance=50)
        for i, d in enumerate(cal)
    ]
    events_rows = [
        dict(ticker='*', feature='fred_VIXCLS', value=18.0, period_end=d.strftime('%Y-%m-%d'), published_at=f'{d.strftime("%Y-%m-%d")} 22:00:00+00:00', available_at=f'{d.strftime("%Y-%m-%d")} 22:00:00+00:00', version=0, data_kind='historical')
        for d in cal
    ] + [
        dict(ticker='*', feature='fred_DGS10', value=4.2, period_end=d.strftime('%Y-%m-%d'), published_at=f'{d.strftime("%Y-%m-%d")} 22:00:00+00:00', available_at=f'{d.strftime("%Y-%m-%d")} 22:00:00+00:00', version=0, data_kind='historical')
        for d in cal
    ] + [
        dict(ticker='*', feature='fred_DGS2', value=3.8, period_end=d.strftime('%Y-%m-%d'), published_at=f'{d.strftime("%Y-%m-%d")} 22:00:00+00:00', available_at=f'{d.strftime("%Y-%m-%d")} 22:00:00+00:00', version=0, data_kind='historical')
        for d in cal
    ] + [
        dict(ticker='*', feature='fmp_tsm_close', value=180.0 + i, period_end=d.strftime('%Y-%m-%d'), published_at=f'{d.strftime("%Y-%m-%d")} 22:00:00+00:00', available_at=f'{d.strftime("%Y-%m-%d")} 22:00:00+00:00', version=0, data_kind='historical')
        for i, d in enumerate(cal)
    ] + [
        dict(ticker='*', feature='fmp_spy_close', value=500.0 + i, period_end=d.strftime('%Y-%m-%d'), published_at=f'{d.strftime("%Y-%m-%d")} 22:00:00+00:00', available_at=f'{d.strftime("%Y-%m-%d")} 22:00:00+00:00', version=0, data_kind='historical')
        for i, d in enumerate(cal)
    ]
    sector_rows = [
        dict(date=d.strftime('%Y-%m-%d'), symbol=sym, adj_close=200.0 + i, source='test')
        for i, d in enumerate(cal) for sym in ('SMH', 'XLF')
    ]
    fx_rows = [dict(日期=d.strftime('%Y%m%d'), NTD_USD=f'{32.0 + 0.01 * i:.3f}') for i, d in enumerate(cal)]

    def _run_with(inst_r, margin_r):
        ip, mp, ep, sp, fp = tmp_path / 'i.csv', tmp_path / 'm.csv', tmp_path / 'e.csv', tmp_path / 's.csv', tmp_path / 'fx.json'
        pd.DataFrame(inst_r).to_csv(ip, index=False)
        pd.DataFrame(margin_r).to_csv(mp, index=False)
        pd.DataFrame(events_rows).to_csv(ep, index=False)
        pd.DataFrame(sector_rows).to_csv(sp, index=False)
        import json
        fp.write_text(json.dumps(fx_rows))
        return build_slow_flow_macro_features(ip, mp, ep, sp, fp, prices, cal)

    _, ss_a = _run_with(inst_rows, margin_rows)
    # Perturb ONLY day index 30 in institutional and margin raw records!
    inst_mod = [dict(r) for r in inst_rows]
    margin_mod = [dict(r) for r in margin_rows]
    inst_mod[30]['buy'] = 99_000_000
    margin_mod[30]['MarginPurchaseTodayBalance'] = 9000
    _, ss_b = _run_with(inst_mod, margin_mod)

    # Anchor date cal[30] MUST be completely unchanged (T-1 lag enforced!), while cal[31] changes!
    r30_a = ss_a.loc[ss_a['date'].eq(cal[30]), ['f_inst_foreign_1d', 'f_margin_chg5']].to_numpy()
    r30_b = ss_b.loc[ss_b['date'].eq(cal[30]), ['f_inst_foreign_1d', 'f_margin_chg5']].to_numpy()
    r31_a = ss_a.loc[ss_a['date'].eq(cal[31]), ['f_inst_foreign_1d', 'f_margin_chg5']].to_numpy()
    r31_b = ss_b.loc[ss_b['date'].eq(cal[31]), ['f_inst_foreign_1d', 'f_margin_chg5']].to_numpy()
    np.testing.assert_allclose(r30_a, r30_b, atol=1e-12)
    assert not np.allclose(r31_a, r31_b, atol=1e-6)


def test_best_combo_configs_matches_dev_selected_optimal_structure():
    cfgs = best_combo_configs()
    assert set(cfgs) == set(HORIZONS)
    assert cfgs[1].tag == 'B'
    assert cfgs[1].formulation == 'student_t_hurdle'
    assert cfgs[1].fit_mu_shift is False
    for h in (5, 10, 30):
        assert cfgs[h].tag == 'A+C+D+E'
        assert cfgs[h].formulation == 'quantile_crps'
        assert cfgs[h].reconciliation == 'independent'


