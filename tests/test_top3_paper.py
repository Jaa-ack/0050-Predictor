"""Tests for zero-pickle portable V7 inference and unified Top-3 paper operations."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

from scripts import operate_top3_paper as top3
from twquant.horizon_paper import LOCAL, cutoff_ns
from twquant.horizon_v7_portable import (
    V7_TASK_2000,
    _eval_cb,
    _eval_hgb,
    _eval_lgb,
    build_live_v7_frame,
    load_portable_v7,
    parse_twse_bwibbu,
    parse_twse_qfiis,
    parse_twse_twt93u,
    parse_yahoo_domain_bars,
    predict_portable_v7,
    save_portable_v7,
)
from twquant.universe import TRAINING_TICKERS


def test_pure_numpy_tree_evaluators_and_portable_roundtrip(tmp_path: Path):
    X = np.array([[0.2, -1.0], [1.5, 0.5], [-0.5, 2.0]], dtype=float)
    lgb_doc = dict(
        kind='lgb',
        is_clf=True,
        trees=[dict(f=[0, -1, -1], t=[0.5, 0.0, 0.0], le=[1, 1, 1], l=[1, -1, -1], r=[2, -1, -1], v=[0.0, -0.4, 0.8])],
    )
    cb_doc = dict(
        kind='cb',
        is_clf=True,
        scale=1.0,
        bias=0.1,
        trees=[dict(f=[0, 1], b=[0.0, 0.0], v=[-0.3, 0.2, 0.4, 0.9])],
    )
    hgb_doc = dict(
        kind='hgb',
        baseline=0.05,
        trees=[dict(f=[1, -1, -1], t=[0.0, 0.0, 0.0], l=[1, -1, -1], r=[2, -1, -1], v=[0.0, -0.2, 0.3])],
    )
    p_lgb = _eval_lgb(lgb_doc, X)
    p_cb = _eval_cb(cb_doc, X)
    p_hgb = _eval_hgb(hgb_doc, X)
    assert p_lgb.shape == (3,) and np.all((p_lgb > 0.0) & (p_lgb < 1.0))
    assert p_lgb[1] > p_lgb[0]
    assert p_cb[1] > p_cb[0]
    assert p_hgb[2] > p_hgb[0]

    # Roundtrip compact gzipped portable V7 JSON and verify cash_yields injection shifts probability
    portable = dict(
        schema_version=1,
        task=V7_TASK_2000,
        cutoff_label='20:00',
        trained_on=list(TRAINING_TICKERS),
        metadata={},
        horizons={
            '30': dict(
                horizon=30,
                as_of='2026-03-23',
                threshold=0.5,
                member_weights=[1.0],
                members=[
                    dict(
                        config=dict(
                            name='M_test',
                            horizon=30,
                            use_zeff=False,
                            hurdle_col=None,
                            engines=['et', 'cb', 'hgb'],
                            engine_weights=[0.5, 0.3, 0.2],
                        ),
                        as_of='2026-03-23',
                        guides={
                            '_p_mkt_h30': dict(
                                cols=['f_dom_yc_30_5_rz504', 'f_dom_us5y_lvl_rz504'],
                                med=[0.0, 0.0],
                                std=[1.0, 1.0],
                                s1_cb_weight=0.5,
                                lgb=lgb_doc,
                                cb=cb_doc,
                            )
                        },
                        s2_cols=['_zh', '_p_mkt_h30'],
                        s2_med=[0.0, 0.0],
                        s2_std=[1.0, 1.0],
                        et_models=[dict(kind='lgb', is_clf=True, trees=[dict(f=[0, -1, -1], t=[0.2, 0.0, 0.0], le=[1, 1, 1], l=[1, -1, -1], r=[2, -1, -1], v=[0.0, 0.6, -0.8])])],
                        cb_models=[cb_doc],
                        hgb_models=[hgb_doc],
                        reg_et_models=[],
                        reg_cb_models=[],
                        reg_platt=[0.0, 1.0],
                        train_row_count=100,
                    )
                ],
            )
        },
    )
    gz_path = save_portable_v7(portable, tmp_path / 'v7_test.json.gz')
    reloaded = load_portable_v7(gz_path)
    df = pd.DataFrame([
        dict(date=pd.Timestamp('2026-12-10'), ticker='2330', f_dom_yc_30_5_rz504=0.8, f_dom_us5y_lvl_rz504=-0.5, f_volatility_20=0.02),
    ])
    p_no_div = predict_portable_v7(reloaded, df, horizons=(30,))
    p_with_div = predict_portable_v7(reloaded, df, horizons=(30,), cash_yields={(pd.Timestamp('2026-12-10'), '2330', 30): 0.06})
    assert len(p_no_div) == 1
    assert p_with_div['probability_up'].iloc[0] < p_no_div['probability_up'].iloc[0]


def test_live_twse_and_yahoo_parsers():
    bw = json.dumps(dict(stat='OK', fields=['證券代號', '證券名稱', '殖利率(%)', '股利年度', '本益比', '股價淨值比', '財報年/季'], data=[['2330', '台積電', '1.85', '114', '22.1', '6.40', '114/3']])).encode()
    df_bw = parse_twse_bwibbu(bw, '2026-12-09')
    assert len(df_bw) == 1 and df_bw['ticker'].iloc[0] == '2330' and np.isclose(df_bw['PBR'].iloc[0], 6.40)

    qf = json.dumps(dict(stat='OK', fields=['證券代號', '證券名稱', 'ISIN', '發行股數', '外資尚可投資股數', '全體外資持有股數', '外資尚可投資比率', '全體外資持股比率'], data=[['2330', '台積電', 'TW', '100', '20', '74', '20.0', '74.12']])).encode()
    df_qf = parse_twse_qfiis(qf, '2026-12-09')
    assert len(df_qf) == 1 and np.isclose(df_qf['foreign_ratio'].iloc[0], 74.12)

    sbl_row = ['2330', '台積電', '0', '0', '0', '0', '0', '0', '1,200', '300', '0', '45,000', '100,000', '']
    sbl = json.dumps(dict(stat='OK', fields=[f'c{i}' for i in range(14)], data=[sbl_row])).encode()
    df_sbl = parse_twse_twt93u(sbl, '2026-12-09')
    assert len(df_sbl) == 1 and df_sbl['stock_id'].iloc[0] == '2330' and df_sbl['SBLShortSalesCurrentDayBalance'].iloc[0] == 45000.0

    # Yahoo PIT cutoff enforcement: bar after as_of_utc MUST be dropped!
    t_old = int(datetime(2026, 12, 8, 14, 30, tzinfo=timezone.utc).timestamp())
    t_new = int(datetime(2026, 12, 9, 14, 30, tzinfo=timezone.utc).timestamp())
    y_raw = json.dumps(dict(chart=dict(result=[dict(
        meta=dict(exchangeTimezoneName='America/New_York', regularMarketTime=int(datetime(2026, 12, 9, 21, 30, tzinfo=timezone.utc).timestamp())),
        timestamp=[t_old, t_new],
        indicators=dict(quote=[dict(close=[4.2, 4.3])], adjclose=[dict(adjclose=[4.2, 4.3])]),
    )]))).encode()
    # At 2026-12-09 19:50 Taipei = 11:50 UTC, 2026-12-09 US close (21:15 UTC) is NOT available yet!
    df_20 = parse_yahoo_domain_bars({'^TNX': y_raw}, as_of_utc=datetime(2026, 12, 9, 11, 50, tzinfo=timezone.utc))
    assert len(df_20) == 1 and np.isclose(df_20['close'].iloc[0], 4.2)
    # At 2026-12-10 08:25 Taipei = 00:25 UTC, 2026-12-09 US close (21:15 UTC) IS available!
    df_08 = parse_yahoo_domain_bars({'^TNX': y_raw}, as_of_utc=datetime(2026, 12, 10, 0, 25, tzinfo=timezone.utc))
    assert len(df_08) == 2 and np.isclose(df_08['close'].iloc[-1], 4.3)


def test_build_live_v7_frame_fixed10_isolation():
    rng = np.random.default_rng(7)
    cal = pd.bdate_range('2025-06-02', periods=160)
    tickers = [*TRAINING_TICKERS, '0050', '2412']
    rows = []
    for tk in tickers:
        c = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=len(cal))))
        for d, cv in zip(cal, c, strict=True):
            rows.append(dict(date=d, ticker=tk, open=cv * 0.998, high=cv * 1.01, low=cv * 0.99, close=cv, adj_close=cv, volume=5_000_000.0))
    prices_a = pd.DataFrame(rows)
    prices_b = prices_a.copy()
    ext_m = ~prices_b['ticker'].isin(TRAINING_TICKERS)
    prices_b.loc[ext_m, ['open', 'high', 'low', 'close', 'adj_close']] *= 3.7

    p_a = build_live_v7_frame(prices_a, cal)
    p_b = build_live_v7_frame(prices_b, cal)
    f10_a = p_a.loc[p_a['ticker'].isin(TRAINING_TICKERS)].sort_values(['date', 'ticker']).reset_index(drop=True)
    f10_b = p_b.loc[p_b['ticker'].isin(TRAINING_TICKERS)].sort_values(['date', 'ticker']).reset_index(drop=True)
    num_cols = [c for c in f10_a.columns if c.startswith('f_')]
    diffs = (f10_a[num_cols].fillna(0.0) - f10_b[num_cols].fillna(0.0)).abs().to_numpy()
    assert float(np.max(diffs)) == 0.0


def test_top3_timeliness_units_and_publish_schema(tmp_path: Path):
    cal = ['2026-12-09', '2026-12-10', '2026-12-11', '2026-12-14']
    # V1/V2 timely strictly before 20:00 T; V3 timely strictly before 08:30 T+1
    b_v1_ok = {'observed_ns': cutoff_ns('2026-12-10') - 60_000_000_000}
    b_v3_ok = {'observed_ns': top3.cutoff_0830_ns('2026-12-11') - 60_000_000_000}
    b_v3_late = {'observed_ns': top3.cutoff_0830_ns('2026-12-11') + 1_000_000_000}
    assert top3._timely_for(b_v1_ok, 'v1', '2026-12-10', cal) is True
    assert top3._timely_for(b_v3_ok, 'v3', '2026-12-10', cal) is True
    assert top3._timely_for(b_v3_late, 'v3', '2026-12-10', cal) is False

    # Verify 9 clean systemd service/timer pairs and LoadCredential isolation
    formal = dict(
        market_calendar=cal,
        anchors=['2026-12-10'],
        targets={'2026-12-10': {'1': '2026-12-11', '5': '2026-12-14', '10': '2026-12-14', '30': '2026-12-14'}},
    )
    units = top3.generate_units(
        Path('/opt/twquant-top3-paper/runtime'),
        Path('/opt/twquant-opening-paper/runtime'),
        Path('/opt/twquant-top3-paper/app'),
        Path('/opt/twquant-pilot/venv/bin/python'),
        Path('/opt/twquant-opening-paper-v2/credentials/site'),
        formal,
    )
    assert len(units) == 18  # 9 services + 9 timers
    assert 'TimeoutStartSec=270\n' in units['twquant-top3-v3-forecast.service']
    assert 'OnCalendar=2026-12-11 08:23:00 Asia/Taipei' in units['twquant-top3-v3-forecast.timer']
    for name, body in units.items():
        if name.endswith('.service'):
            if 'publish' in name:
                assert 'LoadCredential=site:' in body
                assert 'ReadWritePaths=' not in body
            else:
                assert 'LoadCredential=' not in body
                assert 'ProtectSystem=strict' in body

    # Verify strict live D1 schema 0003 compliance in load_publish_rows
    sample_rows = [
        dict(strategy='v1', date='2026-12-10', target='1', target_date='2026-12-11', matured=False, state='pending', expected=50, correct=0, answered=50, known=0, predicted_up=28, changed_calls=None, night_input=None),
        dict(strategy='v2', date='2026-12-10', target='1', target_date='2026-12-11', matured=False, state='pending', expected=50, correct=0, answered=50, known=0, predicted_up=31, changed_calls=7, night_input='opening'),
        dict(strategy='v3', date='2026-12-10', target='1', target_date='2026-12-11', matured=False, state='pending', expected=50, correct=0, answered=50, known=0, predicted_up=35, changed_calls=9, night_input='taifex_mis'),
    ]
    (tmp_path / 'results.json').write_text(json.dumps(dict(evidence='paper_delivery', results=sample_rows)))
    loaded = top3.load_publish_rows(tmp_path)
    assert len(loaded) == 3

    # Reject invalid v1 night_input
    bad = [dict(sample_rows[0], night_input='opening')]
    (tmp_path / 'results.json').write_text(json.dumps(dict(evidence='paper_delivery', results=bad)))
    try:
        top3.load_publish_rows(tmp_path)
        raise AssertionError('Expected ValueError for invalid v1 night_input')
    except ValueError:
        pass


def test_real_v7_portable_exact_parity_if_ml_installed(tmp_path: Path):
    if pytest is not None:
        pytest.importorskip('lightgbm')
        pytest.importorskip('catboost')
    from twquant.horizon_v7 import V7MemberConfig, V7PyramidEnsemble
    from twquant.horizon_v7_portable import export_portable_v7

    rng = np.random.default_rng(123)
    cal = pd.bdate_range('2024-01-02', periods=240)
    rows = []
    for d in cal:
        m1 = float(rng.normal())
        m2 = float(rng.normal())
        for tk in TRAINING_TICKERS:
            r30 = float(0.02 * m1 - 0.015 * m2 + rng.normal(scale=0.04))
            rows.append(dict(
                date=d, ticker=tk, return_30=r30, return_10=r30 * 0.5, return_5=r30 * 0.3,
                target_date_30=d + pd.Timedelta(days=42), target_date_10=d + pd.Timedelta(days=14), target_date_5=d + pd.Timedelta(days=7),
                label_available_at_30=d + pd.Timedelta(days=42), label_available_at_10=d + pd.Timedelta(days=14), label_available_at_5=d + pd.Timedelta(days=7),
                f_dom_yc_30_5_rz504=m1, f_dom_us5y_lvl_rz504=m2,
                f_xsz_inst_foreign_60d=float(rng.normal()), f_xsz_inst_foreign_20d=float(rng.normal()),
                f_volatility_20=0.02, f_volatility_60=0.02, f_beta_shrunk=1.0, f_beta_dn=1.0, f_beta_overnight=1.0,
                f_tick_pct=0.002, f_stat_hurdle_30=0.0,
            ))
    panel = pd.DataFrame(rows)
    as_of = cal[-20]
    cfg = V7MemberConfig(
        name='Mini_V7', horizon=30,
        macro_cols=('f_dom_yc_30_5_rz504', 'f_dom_us5y_lvl_rz504'),
        sub_horizons=(30,), cdf3=False, use_zeff=False, train_days=200,
        engines=('et', 'cb', 'hgb', 'reg'), engine_weights=(0.45, 0.25, 0.15, 0.15),
    )
    ens = V7PyramidEnsemble.fit(panel, cal, as_of, horizon=30, configs=[cfg])
    ev = panel.loc[panel['date'].ge(as_of)].copy()
    live_p = ens.predict_proba(ev)

    doc = export_portable_v7({30: ens}, task=V7_TASK_2000, cutoff_label='20:00')
    gz = save_portable_v7(doc, tmp_path / 'mini_v7.json.gz')
    port_df = predict_portable_v7(load_portable_v7(gz), ev, horizons=(30,))
    diff = float(np.max(np.abs(live_p - port_df['probability_up'].to_numpy(dtype=float))))
    assert diff < 1e-10


def test_transfer_settlement_keeps_five_slots_and_v3_deadline():
    anchor, due = '2026-12-10', '2026-12-11'
    protocol = {'market_calendar': [anchor, due], 'targets': {anchor: dict.fromkeys(top3.TARGETS, due)}}
    policy = {'first': anchor, 'pin': 'test-transfer-pin'}
    rows = {'0050': dict.fromkeys(top3.TARGETS, 0.8), 'IX0001': dict.fromkeys(top3.TARGETS, 0.2)}
    delivery = {'details': {'transfer_rows': rows, 'transfer_pin': policy['pin']},
                'thresholds': dict.fromkeys(top3.TARGETS, 0.5),
                'observed_ns': top3.cutoff_0830_ns(due) - 1}
    market = {anchor: {'0050': (90, 100), 'IX0001': (200, 210)},
              due: {'0050': (101, 102), 'IX0001': (210, 220)}}
    results = top3.transfer_results(protocol, policy, {'v3': {anchor: delivery}}, market,
                                    datetime(2026, 12, 11, 16, 33, tzinfo=LOCAL))
    by_strategy = {r['strategy']: r for r in results if r['target'] == '1'}
    assert (by_strategy['v3']['expected'], by_strategy['v3']['answered'], by_strategy['v3']['known'],
            by_strategy['v3']['correct']) == (5, 2, 2, 2)
    assert by_strategy['v1']['state'] == 'missing_report'
    delivery['observed_ns'] += 1
    updated = top3.transfer_results(protocol, policy, {'v3': {anchor: delivery}}, market,
                                    datetime(2026, 12, 11, 16, 33, tzinfo=LOCAL))
    assert next(r for r in updated if r['target'] == '1' and r['strategy'] == 'v3')['answered'] == 0


def test_opening_acceptance_requires_all_three_strategies_and_both_grids():
    market = [{'strategy': s, 'matured': True, 'expected': 50, 'answered': 50, 'known': 50, 'correct': 30}
              for s in top3.STRATEGIES]
    transfers = [dict(row, expected=5, answered=5, known=5, correct=3) for row in market]
    assert top3.opening_acceptance_complete(market, transfers)
    transfers[-1]['answered'] = 4
    assert not top3.opening_acceptance_complete(market, transfers)
    assert not top3.opening_acceptance_complete(market[:-1], transfers)


def test_overlapping_constituent_without_prices_cannot_count_as_a_transfer(tmp_path, monkeypatch):
    day = '2026-12-10'
    frame = pd.DataFrame([{'date': pd.Timestamp(day), 'ticker': '0050'}])
    calendar = pd.DatetimeIndex([day])
    monkeypatch.setattr(top3, '_load_prices_and_calendar',
                        lambda *a, **kw: (frame, calendar, {'closes': {'0050': 100.0}}))
    monkeypatch.setattr(top3, '_load_taifex_and_mis', lambda *a, **kw: (None, None, {'state': 'missing'}))
    monkeypatch.setattr(top3, '_load_lagged_tables', lambda *a: (None,) * 5)
    monkeypatch.setattr(top3, '_load_macro_raw_map', lambda *a, **kw: {})
    monkeypatch.setattr(top3, 'build_live_v3_frame', lambda data, *a, **kw: data)
    monkeypatch.setattr(top3, '_load_cash_map', lambda *a: ({}, {}, None, 'missing'))
    monkeypatch.setattr(top3, 'predict_portable_v3', lambda model, latest, **kw: pd.DataFrame([
        {'ticker': ticker, 'horizon': horizon, 'probability_up': 0.4, 'threshold': 0.5}
        for ticker in latest['ticker'] for horizon in top3.HORIZONS
    ]))
    (tmp_path / 'models').mkdir()
    (tmp_path / 'models' / 'v1_2000_portable.json').write_text('{}')
    rows, _, details = top3.generate_strategy(
        'v1', tmp_path, tmp_path, {'market_calendar': [day]}, day,
        {'tickers': ['1216']}, transfer_policy={'pin': 'transfer'},
    )
    assert set(rows) == {'0050', '1216'}
    assert set(details['transfer_rows']) == {'0050'}


def test_settlement_uses_clock_after_official_receipt_capture(tmp_path, monkeypatch):
    from datetime import timedelta

    start = datetime(2026, 12, 11, 16, 33, tzinfo=LOCAL)
    clocks = iter([start, start + timedelta(seconds=2)])
    monkeypatch.setattr(top3, 'datetime', type('TestClock', (), {'now': lambda _: next(clocks)}))
    monkeypatch.setattr(top3, 'load_protocol', lambda *a: ('pin', {'cohort_start': '2026-12-10'}, {}))
    monkeypatch.setattr(top3, 'load_transfers', lambda *a: {'first': '2026-12-10'})
    monkeypatch.setattr(top3, '_due_dates', lambda *a: set())
    monkeypatch.setattr(top3, '_sync_shared_membership_and_bars', lambda *a: None)
    monkeypatch.setattr(top3.transfer, 'acquire_index', lambda *a, **kw: True)
    recorded = []
    monkeypatch.setattr(top3, 'settle_all', lambda *a: (recorded.append(a[-1]) or {}, []))
    assert top3.main(['--root', str(tmp_path), '--reference', str(tmp_path), 'settle']) == 0
    assert recorded == [start + timedelta(seconds=2)]


def test_transfer_history_scores_only_known_answers_and_keeps_missing_calls():
    from scripts.research_top3_transfers import score_window

    slots = pd.DataFrame({
        'actual_return': [0.01, 0.0, None, -0.01],
        'probability_up': [0.5, 0.49, 0.9, None],
        'threshold': [0.5, 0.5, 0.5, None],
    })
    assert score_window(slots) == dict(expected=4, known=3, answered=3, correct=2,
                                       accuracy=2 / 3, up_recall=1.0, not_up_recall=0.5)


def test_top3_named_ledger_acknowledges_frozen_protocol_payload(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3

    day, due, pin = '2026-12-10', '2026-12-11', 'protocol-test'
    names = [str(x) for x in range(1000, 1050)]
    protocol = {'market_calendar': [day, due], 'targets': {day: dict.fromkeys(top3.TARGETS, due)}}
    monkeypatch.setattr(top3.v2_ops, 'roster', lambda *a: {'tickers': names, 'receipt_sha256': 'roster'})
    monkeypatch.setattr(top3, 'generate_strategy', lambda *a, **kw: (
        {name: dict.fromkeys(top3.TARGETS, 0.55) for name in names},
        dict.fromkeys(top3.TARGETS, 0.5), {},
    ))
    clock = top3.cutoff_0830_ns(due) - 60_000_000_000
    monkeypatch.setattr(top3.opening_delivery, 'now_ns', lambda: clock)

    batch = top3.issue_strategy('v3', tmp_path, tmp_path, protocol, pin, day)
    assert batch['protocol'] == pin and batch['strategy'] == 'v3'
    assert batch['observed_ns'] == clock
    ledger = tmp_path / 'deliveries.sqlite'
    key = top3.strategy_ledger_key(pin, 'v3')
    assert top3.opening_delivery.read_day(ledger, key, day, payload_protocol=pin) == batch
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute('DELETE FROM receipts WHERE protocol=? AND session=?', (key, day))
    assert top3.opening_delivery.read_day(ledger, key, day, payload_protocol=pin) is None


def test_v7_allows_live_institutional_receipt_to_replace_warmup():
    calendar = pd.bdate_range('2026-11-01', periods=20)
    prices = pd.DataFrame([
        dict(date=day, ticker=ticker, open=100., high=101., low=99., close=100.,
             adj_close=100., volume=500_000.)
        for day in calendar for ticker in TRAINING_TICKERS
    ])
    receipts = prices[['date', 'ticker']].assign(foreign_net=100., trust_net=0., dealer_net=0.)
    overlap = receipts.loc[receipts['date'].eq(calendar[-2])].assign(foreign_net=200.)
    combined = pd.concat([receipts, overlap], ignore_index=True)
    expected = build_live_v7_frame(prices, calendar, inst_df=combined.drop_duplicates(['date', 'ticker'], keep='last'))
    observed = build_live_v7_frame(prices, calendar, inst_df=combined)
    pd.testing.assert_series_equal(expected['f_inst_foreign_5d'], observed['f_inst_foreign_5d'])
