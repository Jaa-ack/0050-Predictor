"""TDD tests for the standalone V3 portable model and live real-data feed parsers."""

from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from tests.test_horizon_structural_combo import _synthetic_full_market
from twquant.horizon_structural import apply_log_odds_pool
from twquant.horizon_structural_combo import (
    ComboConfig,
    add_combo_features,
    fit_combo_suite,
    predict_combo_suite,
)
from twquant.horizon_v3 import (
    build_live_v3_frame,
    export_portable_v3,
    parse_taifex_mis_night,
    parse_taifex_openapi_fut,
    parse_twse_margin,
    parse_twse_t86,
    parse_yahoo_macro,
    predict_portable_v3,
)
from twquant.opening_horizons import HORIZONS, build_targets


def test_portable_v3_json_roundtrip_matches_combo_suite_exact():
    prices, calendar, evening, fut, sm, ss = _synthetic_full_market(days=330, seed=505)
    panel = add_combo_features(prices, calendar, evening=evening, futures_struct=fut, slow_market=sm, slow_stock=ss)
    targets = build_targets(prices, calendar, sorted(prices['ticker'].unique()))
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

    test_start = calendar[275]
    test_rows = frame.loc[frame['date'].ge(test_start)].copy()
    # Inject one all-NaN row to confirm graceful imputation matches identically
    test_rows.loc[test_rows.index[0], [c for c in test_rows.columns if c.startswith('f_')]] = np.nan

    cfg_b = ComboConfig(
        use_futures_struct=True, formulation='student_t_hurdle', fit_mu_shift=False,
        reconciliation='path_reconciled', training_days=125, calibration_days=45,
    )
    cfg_base = ComboConfig(
        formulation='ordered_three_class', fit_mu_shift=False,
        reconciliation='path_reconciled', training_days=125, calibration_days=45,
    )
    cfg_q = ComboConfig(
        use_micro_plus=True, use_slow_flow_macro=True, use_downside_regime=True, use_hetero_weak=True,
        formulation='quantile_crps', fit_mu_shift=False, reconciliation='independent',
        training_days=125, calibration_days=45,
    )
    cfg_be = ComboConfig(
        use_futures_struct=True, use_hetero_weak=True, formulation='student_t_hurdle', fit_mu_shift=False,
        reconciliation='path_reconciled', training_days=125, calibration_days=45,
    )

    s_b = fit_combo_suite(frame, calendar, test_start, cfg_b)
    s_base = fit_combo_suite(frame, calendar, test_start, cfg_base)
    s_q = fit_combo_suite(frame, calendar, test_start, cfg_q)
    s_be = fit_combo_suite(frame, calendar, test_start, cfg_be)

    members = {
        1: [('ST__B', s_b, 0.55), ('BASE', s_base, 0.45)],
        5: [('QCRPS__A+C+D+E', s_q, 1.0)],
        10: [('QCRPS__A+C+D+E', s_q, 1.0)],
        30: [('QCRPS__A+C+D+E', s_q, 0.60), ('ST__B+E', s_be, 0.40)],
    }
    portable_dict = export_portable_v3(members, metadata={'source': 'unit_test'})
    # Must serialize strictly as pure JSON (no pickle, no NaN/Inf)
    encoded = json.dumps(portable_dict, allow_nan=False)
    reloaded = json.loads(encoded)

    cash_map = {(test_start, '2330', 5): 0.045, (test_start, '2330', 10): 0.045}
    p_port = predict_portable_v3(reloaded, test_rows, cash_yields=cash_map)

    for h in HORIZONS:
        sub_p = p_port.loc[p_port['horizon'].eq(h)].sort_values(['date', 'ticker'])
        member_probs = []
        weights = []
        for _, suite, w in members[h]:
            ref = predict_combo_suite(suite, test_rows, cash_yields=cash_map, horizons=(h,)).sort_values(['date', 'ticker'])
            member_probs.append(ref['probability_up'].to_numpy())
            weights.append(w)
        if len(weights) == 1:
            expected = member_probs[0]
        else:
            expected = apply_log_odds_pool(np.column_stack(member_probs), np.array(weights, dtype=float))
        np.testing.assert_allclose(sub_p['probability_up'].to_numpy(), expected, atol=1e-12)


def test_live_feed_parsers_handle_official_taifex_twse_and_yahoo_schemas():
    # 1. TAIFEX OpenAPI DailyMarketReportFut
    taifex_raw = json.dumps([
        {'Date': '20261204', 'Contract': 'TX', 'ContractMonth(Week)': '202612', 'Open': '42380', 'High': '42587', 'Low': '40608', 'Last': '40690', 'Volume': '75077', 'TradingSession': '一般'},
        {'Date': '20261204', 'Contract': 'TX', 'ContractMonth(Week)': '202612', 'Open': '41990', 'High': '42440', 'Low': '41033', 'Last': '42261', 'Volume': '54399', 'TradingSession': '盤後'},
        {'Date': '20261204', 'Contract': 'TE', 'ContractMonth(Week)': '202612', 'Open': '2600', 'High': '2620', 'Low': '2540', 'Last': '2550', 'Volume': '1200', 'TradingSession': '一般'},
        {'Date': '20261204', 'Contract': 'TE', 'ContractMonth(Week)': '202612', 'Open': '2580', 'High': '2600', 'Low': '2560', 'Last': '2590', 'Volume': '400', 'TradingSession': '盤後'},
        {'Date': '20261204', 'Contract': 'TX', 'ContractMonth(Week)': '202612/202701', 'Open': '10', 'High': '12', 'Low': '9', 'Last': '11', 'Volume': '50', 'TradingSession': '一般'},
    ]).encode()
    tf = parse_taifex_openapi_fut(taifex_raw)
    assert len(tf) == 4
    assert set(tf['contract']) == {'TX', 'TE'}
    assert set(tf['session']) == {'regular', 'night'}

    # 2. TAIFEX MIS live night quote
    mis_raw = json.dumps({
        'RtCode': '0',
        'RtData': {
            'QuoteList': [
                {'SymbolID': 'TXF-P', 'DispEName': 'TXF', 'COpenPrice': '', 'CLastPrice': '', 'CDate': '20261207'},
                {'SymbolID': 'TXFL6-M', 'DispEName': 'TX126', 'COpenPrice': '40893.45', 'CLastPrice': '41000', 'CRefPrice': '40690', 'CDate': '20261207', 'CTime': '194512'},
                {'SymbolID': 'TXFA7-M', 'DispEName': 'TX017', 'COpenPrice': '40990', 'CLastPrice': '41100', 'CRefPrice': '40804', 'CDate': '20261207', 'CTime': '194510'},
            ]
        },
    }).encode()
    parsed_mis = parse_taifex_mis_night(mis_raw, 'TXF', 40690.0, '2026-12-07')
    assert parsed_mis is not None
    assert parsed_mis['symbol'] == 'TXFL6-M'
    assert np.isclose(parsed_mis['evening_open_ret'], 40893.45 / 40690.0 - 1.0)

    # 3. TWSE T86 institutional flow
    t86_raw = json.dumps({
        'stat': 'OK',
        'date': '20261204',
        'fields': [
            '證券代號', '證券名稱', '外陸資買進股數(不含外資自營商)', '外陸資賣出股數(不含外資自營商)',
            '外陸資買賣超股數(不含外資自營商)', '外資自營商買進股數', '外資自營商賣出股數', '外資自營商買賣超股數',
            '投信買進股數', '投信賣出股數', '投信買賣超股數', '自營商買賣超股數',
        ],
        'data': [['2330', '台積電', '10,000,000', '4,000,000', '6,000,000', '100,000', '50,000', '50,000', '500,000', '200,000', '300,000', '-150,000']],
    }).encode()
    t86_df = parse_twse_t86(t86_raw, '2026-12-04')
    assert len(t86_df) == 1
    assert t86_df.iloc[0]['ticker'] == '2330'
    assert t86_df.iloc[0]['foreign_net'] == 6_050_000.0
    assert t86_df.iloc[0]['trust_net'] == 300_000.0
    assert t86_df.iloc[0]['dealer_net'] == -150_000.0

    # 4. TWSE MI_MARGN margin & short
    margin_raw = json.dumps({
        'stat': 'OK',
        'date': '20261204',
        'tables': [
            {'title': '信用交易統計', 'fields': ['項目'], 'data': []},
            {
                'title': '融資融券彙總 (全部)',
                'fields': ['代號', '名稱', '買進', '賣出', '現金償還', '前日餘額', '今日餘額', '次一營業日限額', '買進', '賣出', '現券償還', '前日餘額', '今日餘額'],
                'data': [['2330', '台積電', '100', '50', '0', '20,000', '20,050', '100,000', '10', '5', '0', '500', '505']],
            },
        ],
    }).encode()
    mg_df = parse_twse_margin(margin_raw, '2026-12-04')
    assert len(mg_df) == 1
    assert mg_df.iloc[0]['margin_bal'] == 20_050.0
    assert mg_df.iloc[0]['short_bal'] == 505.0

    # 5. Yahoo Finance macro parser respects strict UTC cutoff (excludes future US bars!)
    cal = pd.bdate_range('2026-12-01', periods=5)
    ts_dec3 = int(datetime(2026, 12, 3, 21, 0, tzinfo=timezone.utc).timestamp())
    ts_dec4 = int(datetime(2026, 12, 4, 21, 0, tzinfo=timezone.utc).timestamp())
    ts_future = int(datetime(2026, 12, 7, 14, 30, tzinfo=timezone.utc).timestamp())
    yahoo_payload = {
        sym: json.dumps({'chart': {'result': [{'timestamp': [ts_dec3, ts_dec4, ts_future], 'indicators': {'quote': [{'close': [100.0, 105.0, 999.0]}]}}]}}).encode()
        for sym in ('SMH', 'TSM', 'SPY', 'XLF', '^VIX', '^TNX', '^IRX', 'TWD=X')
    }
    as_of = datetime(2026, 12, 7, 11, 50, tzinfo=timezone.utc)  # 19:50 TST on Dec 7
    macro_df = parse_yahoo_macro(yahoo_payload, cal, as_of)
    last_row = macro_df.loc[macro_df['date'].eq(pd.Timestamp('2026-12-07'))].iloc[0]
    # Dec 4 close (105 vs 100 = +5%) is strictly visible; Dec 7 14:30 UTC (999) is strictly excluded!
    assert np.isclose(last_row['f_us_smh_ret1'], 0.05)
    assert np.isclose(last_row['f_macro_vix'], 105.0)


def test_live_v3_frame_enforces_strict_t_minus_1_lag_and_graceful_missing_sources():
    prices, calendar, evening, fut, sm, ss = _synthetic_full_market(days=120, seed=606)
    # Build with ALL optional live feeds completely None (full outage graceful fallback!)
    frame_bare = build_live_v3_frame(prices, calendar)
    assert len(frame_bare) == len(prices)
    assert 'f_tick_pct' in frame_bare.columns
    assert 'f_close_pressure_rvol' in frame_bare.columns
    assert 'f_mkt_stress_index' in frame_bare.columns

    # Verify strict T-1 lag when t86_history is provided: perturbing last day does NOT affect last day!
    t86_a = pd.DataFrame([dict(date=d, ticker='2330', foreign_net=100_000.0, trust_net=10_000.0, dealer_net=5_000.0) for d in calendar])
    t86_b = t86_a.copy()
    t86_b.loc[t86_b['date'].eq(calendar[-1]), 'foreign_net'] = 999_999_999.0
    fa = build_live_v3_frame(prices, calendar, t86_history=t86_a)
    fb = build_live_v3_frame(prices, calendar, t86_history=t86_b)
    v_a = fa.loc[fa['date'].eq(calendar[-1]) & fa['ticker'].eq('2330'), 'f_inst_foreign_1d'].to_numpy()
    v_b = fb.loc[fb['date'].eq(calendar[-1]) & fb['ticker'].eq('2330'), 'f_inst_foreign_1d'].to_numpy()
    np.testing.assert_allclose(v_a, v_b, atol=1e-12)
