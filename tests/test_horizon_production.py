import json
from datetime import datetime
from hashlib import sha256
from importlib.util import find_spec

import pandas as pd
import pytest
from scipy.special import logit

from twquant.horizon_paper import LOCAL, TARGETS


DAY = '2026-12-07'


def _price(columns, probability, weights):
    n = len(columns)
    return dict(columns=columns, prior=probability, median=[0.] * n, indicators=[], center=[0.] * n,
                scale=[1.] * n, weights=weights, intercept=float(logit(probability)), temperature=1.,
                offset=0., threshold=.5)


def test_optimized_batch_applies_only_eligible_overlays_and_keeps_all_200_slots():
    assert find_spec('twquant.horizon_production'), 'The optimized official forecast policy is missing'
    from twquant.horizon_production import forecasts

    symbols = [str(number) for number in range(2000, 2050)]
    frame = pd.DataFrame({'ticker': symbols, 'f_beta_60': 1.})
    baseline = {ticker: dict.fromkeys(TARGETS, .52) for ticker in symbols}
    thresholds = dict.fromkeys(TARGETS, .5)
    protocol = dict(price=_price(['f_beta_60'], .49, [0.]),
                    night_open=_price(['f_evening_open'], .49, [20.]),
                    cash={h: {'untreated': [0., 1.], 'coefficient': -.3} for h in ('5', '10')})
    targets = {'1': '2026-12-08', '5': '2026-12-14', '10': '2026-12-21', '30': '2027-01-19'}
    pure = dict(Code=symbols[0], Date='1151218', CashDividend='5', Exdividend='息')
    mixed = dict(Code=symbols[1], Date='1151210', CashDividend='5', Exdividend='權息')
    result, choices, detail = forecasts(frame, baseline, thresholds, protocol, DAY, targets,
                                         {symbols[0]: 100., symbols[1]: 100.}, [pure, mixed],
                                         dict(state='beta', value=.005))
    assert sum(map(len, result.values())) == 200
    assert all(row['1'] > .5 for row in result.values())
    assert result[symbols[0]]['10'] < .5
    assert result[symbols[1]]['10'] == .52
    assert all(row['5'] == .52 and row['30'] == .52 for row in result.values())
    assert baseline[symbols[0]]['1'] == .52 and choices['30'] == thresholds['30']
    assert detail['cash_slots'] == {'5': 0, '10': 1}
    for signal, expectation in [(dict(state='opening', value=.01), .54), (dict(state='missing'), .49)]:
        result, _, _ = forecasts(frame, baseline, thresholds, protocol, DAY, targets, {}, [], signal)
        assert result[symbols[0]]['1'] == pytest.approx(expectation, abs=.001)


def bundle(tmp_path, *, candle_time='19:48:00', received='19:49:36', contract='TXFZ6'):
    reference = ('交易日期,契約,到期月份(週別),交易時段,開盤價,最高價,最低價,收盤價,成交量\n'
                 '2026/12/07,TX,202612,一般,19995,20005,19995,20000,100\n')
    body = {'date': DAY, 'exchange': 'TAIFEX', 'symbol': contract, 'timeframe': '1', 'data': [
        dict(date=DAY+'T15:00:00+08:00', open=20010, close=20012, high=20012, low=20010, volume=10),
        dict(date=DAY+'T'+candle_time+'+08:00', open=20080, close=20100, high=20100, low=20080, volume=5),
        dict(date=DAY+'T19:49:00+08:00', open=19600, close=19600, high=19600, low=19600, volume=20),
    ]}
    fields = {}
    for name, file, raw, stamp in [('regular', 'regular.csv', reference.encode(), '17:00:00'),
                                   ('night', 'night.json', json.dumps(body).encode(), received)]:
        (tmp_path/file).write_bytes(raw)
        fields[name] = dict(file=file, sha256=sha256(raw).hexdigest(), received_at=DAY+'T'+stamp+'+08:00')
    path = tmp_path/'bundle.json'
    path.write_text(json.dumps(dict(day=DAY, **fields)))
    return path


@pytest.mark.parametrize('candle_time,received,state,value', [
    ('19:48:00', '19:49:36', 'beta', .005),
    ('19:41:00', '19:49:36', 'opening', .0005),
    ('19:48:00', '19:50:00', 'missing', None),
])
def test_tx_source_rejects_unfinished_or_late_candles_and_falls_back(tmp_path, candle_time, received, state, value):
    from twquant.horizon_production import import_night, night_signal

    store = tmp_path/'receipts'
    import_night(store, bundle(tmp_path, candle_time=candle_time, received=received))
    result = night_signal(store, DAY)
    assert result['state'] == state
    assert result.get('value') == (pytest.approx(value) if value is not None else None)


def test_tx_reference_has_to_match_the_concrete_contract(tmp_path):
    from twquant.horizon_production import import_night

    with pytest.raises(ValueError, match='same-contract'):
        import_night(tmp_path/'receipts', bundle(tmp_path, contract='TXFF7'))


def test_local_official_issue_retries_the_same_batch_and_keeps_a_paired_reference(tmp_path, monkeypatch):
    assert find_spec('scripts.operate_opening_horizons_v2'), 'The optimized official operator is missing'
    from scripts import operate_opening_horizons_v2 as operator
    from twquant.horizon_paper import cutoff_ns

    symbols = [str(number) for number in range(2000, 2050)]
    models = {ticker: dict.fromkeys(TARGETS, .6) for ticker in symbols}
    comparator = {ticker: dict.fromkeys(TARGETS, .4) for ticker in symbols}
    thresholds = dict.fromkeys(TARGETS, .5)
    deadline = cutoff_ns(DAY)
    now = deadline - 240 * 10**9
    monkeypatch.setattr(operator.opening_delivery, 'now_ns', lambda: now)
    monkeypatch.setattr(operator, 'roster', lambda *args: dict(tickers=symbols, receipt_sha256='roster'))
    evidence = dict(night={'state': 'missing'}, cash_slots={'5': 0, '10': 0})
    monkeypatch.setattr(operator, 'generate', lambda *args: (models, thresholds, comparator, thresholds, evidence))
    protocol = dict(targets={DAY: dict.fromkeys(TARGETS, '2026-12-08')})
    pinned = 'a' * 64
    first = operator.issue(tmp_path, {}, protocol, pinned, DAY, None)
    now += 10**9
    models[symbols[0]]['1'] = .1
    assert operator.issue(tmp_path, {}, protocol, pinned, DAY, None) == first
    assert sum(map(len, first['rows'].values())) == 200
    assert first['reference']['rows'][symbols[0]]['1'] == .4
    assert first['observed_ns'] < deadline


def test_cash_with_no_event_preserves_even_an_extreme_untreated_probability():
    from scipy.special import expit
    from twquant.horizon_production import cash_event_probability

    parameters = dict(untreated=[-8., 1.], coefficient=-.3)
    observed = cash_event_probability([.0001], ['2001'], {}, parameters)
    assert observed[0] == expit(-8. + logit(.0001))


def test_source_seal_exports_the_two_untreated_cash_terms_expected_by_runtime(tmp_path):
    import joblib

    from scripts import operate_opening_horizons_v2 as operator, research_horizon_source_replays as replay
    from twquant.horizon_next.operations import source_sha
    from twquant.horizon_weight_study import fit_linear
    from twquant.opening_gap import _sha
    from twquant.universe import TRAINING_TICKERS

    for folder in ('baseline', 'source'):
        (tmp_path/folder).mkdir()
        (tmp_path/folder/'predictions.parquet').write_bytes(b'fixture')
    source = tmp_path/'source'
    days = pd.date_range('2024-01-01', periods=64)
    rows = pd.DataFrame([(day, ticker, j % 2 - .5, j % 3 - 1.)
                         for j, day in enumerate(days) for ticker in TRAINING_TICKERS],
                        columns=['date', 'ticker', 'f_evening_open', 'actual_return'])
    opening = fit_linear(rows, ('f_evening_open',))
    cash = dict.fromkeys(('5', '10'), dict(untreated=[.1, 1., 0.], treated=[.2, 1.1, -.3]))
    models = source/'models.joblib'
    joblib.dump(dict(evening_open=dict(evening_open=(opening, 0., .5)), pure_price={}, cash=cash), models)
    (source/'report.json').write_text(json.dumps(dict(evidence='historical_proxy', actual_issue_days=0,
        training_tickers=TRAINING_TICKERS, prefix_audit=dict(passed=True), code_sha256=source_sha(),
        runner_sha256=_sha(replay.__file__), model_sha256=_sha(models), forecasts_sha256=_sha(source/'predictions.parquet'),
        inputs=dict(baseline_sha256=_sha(tmp_path/'baseline'/'predictions.parquet')))))
    portable = operator._source_parameters(tmp_path/'baseline', source)
    assert portable['cash']['10'] == dict(untreated=[.1, 1.], coefficient=-.3)


def test_settlement_keeps_missing_both_classes_and_the_same_batch_comparator(tmp_path, monkeypatch):
    from scripts import operate_opening_horizons_v2 as operator
    from twquant.horizon_paper import cutoff_ns

    names = [str(number) for number in range(2000, 2050)]
    ends = {'1':'2026-12-08', '5':'2026-12-14', '10':'2026-12-21', '30':'2027-01-20'}
    formal = dict(targets={DAY: ends})
    thresholds = dict.fromkeys(TARGETS,.5)
    batch = dict(rows={s:dict.fromkeys(TARGETS,.4) for s in names}, thresholds=thresholds,
                 roster_sha256='basket', maturities=ends, observed_ns=cutoff_ns(DAY)-1,
                 reference=dict(rows={s:dict.fromkeys(TARGETS,.6) for s in names}, thresholds=thresholds),
                 details=dict(night=dict(state='opening'), cash_slots={'5': 0, '10': 0}))
    market = tmp_path/'market'
    market.mkdir()
    for day, rows in ((DAY, [[s,100,100] for s in names]),
                      (ends['1'], [[s,100 if i%2 else 101,107] for i,s in enumerate(names[:-1])])):
        stamp = day.replace('-', '')
        endpoint = 'https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date='+stamp
        (market/(stamp+'.json')).write_text(json.dumps(dict(url=endpoint, received_at=day+'T16:10:00+08:00',
            data=dict(stat='OK', date=stamp, tables=[dict(fields=['證券代號','開盤價','收盤價'], data=rows)]))))
    monkeypatch.setattr(operator, 'roster', lambda *args: dict(tickers=names, receipt_sha256='basket'))
    monkeypatch.setattr(operator.opening_delivery, 'read_day', lambda *args: batch)
    report = operator.settle(tmp_path, formal, 'pin', datetime(2026,12,8,18,tzinfo=LOCAL))
    assert report['candidate']['1']['expected'] == 50
    assert report['candidate']['1']['known'] == 49
    assert report['candidate']['1']['recall'] == dict(up=0., not_up=1.)
    assert report['paired']['1']['paired_known'] == dict(slots=49, candidate_correct=24, reference_correct=25,
                                                       rescued=24, added_errors=25)
    assert report['candidate']['5']['expected'] == 0
    assert report['timely_night_days'] == {'opening':1}
