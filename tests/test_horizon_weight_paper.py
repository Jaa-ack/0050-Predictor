from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from scripts.observe_horizon_factors import archive_response, urls
from twquant.horizon_paper import LOCAL
from twquant.horizon_weight_study import fit_linear
from twquant.universe import TRAINING_TICKERS


def test_cash_uses_last_eligible_preview_and_blocks_mixed_actions(tmp_path):
    import json

    from twquant.horizon_weight_paper import cash_yields, preview

    day = date(2026, 12, 4)
    source = 'ex_rights'
    pure = dict(Code='2330', Date='1151207', CashDividend='5', Exdividend='息')
    mixed = dict(Code='2317', Date='1151209', CashDividend='2', Exdividend='權息')
    future = dict(Code='2454', Date='1151218', CashDividend='1', Exdividend='息')
    for minute, rows in [(35, [dict(pure, CashDividend='1')]),
                         (47, [pure, mixed, future]), (50, [])]:
        archive_response(tmp_path, source, day, urls(day)[source], json.dumps(rows).encode(),
                         datetime(2026, 12, 4, 19, minute, tzinfo=LOCAL))
    events, fingerprint = preview((tmp_path,), str(day))
    assert fingerprint
    assert cash_yields(events, str(day), '2026-12-11', {'2330': 500, '2317': 100}) == {'2330': .01}
    assert cash_yields(events, str(day), '2026-12-18', {'2330': 500, '2454': 100}) == {
        '2330': .01, '2454': .01}
    assert cash_yields([*events, dict(pure, CashDividend='7')], str(day), '2026-12-11',
                       {'2330': 500}) == {}


def test_portable_price_fit_keeps_fitted_missingness_and_prior():
    from twquant.horizon_weight_paper import export_linear, price_probability

    dates = pd.date_range('2023-01-01', periods=75)
    rows = pd.DataFrame([(day, ticker, float(i % 2), float(i % 3) if i % 4 else np.nan,
                          float(1 if i % 2 else -1))
                         for i, day in enumerate(dates) for ticker in TRAINING_TICKERS],
                        columns=['date', 'ticker', 'x', 'y', 'actual_return'])
    model = fit_linear(rows, ('x', 'y'))
    encoded = export_linear(model, 1., 0., .5)
    probe = pd.DataFrame({'x': [0., 1., np.nan], 'y': [np.nan, 2., np.nan]})
    np.testing.assert_allclose(price_probability(probe, encoded), model.predict(probe), atol=1e-12)


@pytest.mark.parametrize('late,expected', [(False, 49), (True, 0)])
def test_pairing_keeps_missing_and_late_slots_and_treats_a_tie_as_not_up(late, expected):
    from twquant.horizon_paper import cutoff_ns
    from twquant.horizon_weight_paper import matched_summary

    day, target = '2026-12-04', '2026-12-07'
    tickers = [str(i) for i in range(1000, 1050)]
    roster = {day: tickers}
    batches = {'candidate': {day: dict(rows={s: {'1': .1} for s in tickers},
                                      thresholds={'1': .5}, observed_ns=cutoff_ns(day) + (1 if late else -1))},
               'reference': {day: None}}
    markets = {day: {s: (10., 10.) for s in tickers}, target: {s: (10., 10.) for s in tickers[:-1]}}
    report = matched_summary({day: {'1': target}}, batches, markets, roster,
                             datetime(2026, 12, 7, 18, tzinfo=LOCAL))
    assert report['candidate']['1']['correct'] == expected
    assert report['candidate']['1']['recall']['not_up'] == expected / 49
    assert report['candidate']['1']['expected'] == 50
    assert report['candidate']['1']['known'] == 49
    assert report['reference']['1']['expected'] == 50
    assert report['reference']['1']['correct'] == 0
    assert report['paired']['1']['expected'] == 50
    assert report['paired']['1']['paired_known']['slots'] == 0


def test_private_issue_commits_once_with_a_real_ledger(tmp_path, monkeypatch):
    from scripts import operate_horizon_weight_paper as operator
    from twquant.horizon_paper import cutoff_ns

    day = '2026-12-04'
    names = [str(i) for i in range(1000, 1050)]
    clock = cutoff_ns(day) - 200 * 10**9
    monkeypatch.setattr(operator.opening_delivery, 'now_ns', lambda: clock)
    monkeypatch.setattr(operator, 'roster', lambda *args: dict(tickers=names, receipt_sha256='roster'))
    thresholds = dict.fromkeys(('1', '5', '10', '30'), .5)
    rows = {ticker: dict.fromkeys(thresholds, .7) for ticker in names}
    monkeypatch.setattr(operator, 'generate', lambda *args: (rows, thresholds, {'source': 'test'}))
    args = (tmp_path, tmp_path, {'targets': {day: {}}}, {}, 'frozen', None, day)
    first = operator.issue(*args)
    clock += 10**9
    rows[names[0]]['1'] = .2
    again = operator.issue(*args)
    assert again == first
    assert again['rows'][names[0]]['1'] == .7
    assert len(again['rows']) * len(again['thresholds']) == 200
    assert again['observed_ns'] == clock - 10**9
    clock = cutoff_ns(day)
    with pytest.raises(ValueError, match='between 19:50 and 20:00'):
        operator.issue(*args)


def test_raw_close_coverage_excludes_feature_rows_with_no_observed_price(tmp_path, monkeypatch):
    from scripts import operate_horizon_weight_paper as operator

    anchor = date(2026, 12, 4)
    names = [str(i) for i in range(1000, 1050)]
    model = dict(warmup='verified', price={'threshold': .5}, cash={})
    formal = dict(choices={}, market_calendar=[str(anchor)], targets={str(anchor): {}})
    monkeypatch.setattr(operator, '_sha', lambda _: 'verified')
    timestamp = '2026-12-04T16:10:00+08:00'
    monkeypatch.setattr(operator, 'bar_receipts', lambda *args: (
        {anchor: {names[0]: (10., 10.)}}, {anchor: dict(received_at=timestamp, sha256='official')},
    ))
    monkeypatch.setattr(operator, 'forecast_frame', lambda *args: pd.DataFrame({'ticker': names}))
    monkeypatch.setattr(operator.joblib, 'load', lambda _: {})
    thresholds = dict.fromkeys(('1', '5', '10', '30'), .5)
    monkeypatch.setattr(operator, 'make_predictions', lambda *args: (
        {ticker: dict.fromkeys(thresholds, .5) for ticker in names}, thresholds,
    ))
    monkeypatch.setattr(operator.weight, 'price_probability', lambda data, model: np.full(len(data), .5))
    rows, _, details = operator.generate(tmp_path, tmp_path, formal, model, tmp_path / 'history',
                                         str(anchor), {'tickers': names})
    assert len(rows) == 50
    assert details['observed_price_rows'] == 1
