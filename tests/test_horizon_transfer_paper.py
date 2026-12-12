from datetime import date, datetime
from importlib.util import find_spec
import json

import pandas as pd
import pytest

from twquant.horizon_paper import LOCAL, cutoff_ns, summaries


def test_feature_calendar_uses_observed_warmup_and_frozen_future_sessions():
    from scripts import operate_horizon_transfer_paper as transfer

    warmup = pd.DataFrame({'ticker': ['0050', '0050'], 'date': pd.to_datetime(['2026-10-22', '2026-10-27'])})
    frozen = ['2026-10-22', '2026-10-23', '2026-10-27', '2026-10-28', '2026-10-29']
    sessions = transfer.feature_calendar(warmup, frozen, '2026-10-28')
    assert list(sessions.strftime('%Y-%m-%d')) == ['2026-10-22', '2026-10-27', '2026-10-28']


def test_transfer_settlement_keeps_unanswered_and_unknown_slots():
    anchor, target = '2026-12-07', '2026-12-08'
    names = ('0050', '1216', '2002', '2412', 'IX0001')
    batch = dict(observed_ns=cutoff_ns(anchor) - 1, thresholds={'1': .5},
                 rows={'0050': {'1': .1}, '1216': {'1': .9}, '2412': {'1': .9}})
    prices = {anchor: dict.fromkeys(names, (99, 100)), target: {
        '0050': (100, 100), '1216': (101, 101), '2002': (99, 99), 'IX0001': (102, 102),
    }}
    row, = summaries({anchor: {'1': target}}, {anchor: batch}, prices,
                     datetime(2026, 12, 8, 16, tzinfo=LOCAL),
                     rosters={anchor: names}, expected_per_anchor=5)
    assert (row['expected'], row['answered'], row['known'], row['correct'], row['state']) == (5, 3, 4, 2, 'incomplete')


def test_index_parser_uses_the_official_open_and_close_on_the_declared_day():
    assert find_spec('scripts.operate_horizon_transfer_paper'), 'Missing transfer paper runner'
    from scripts.operate_horizon_transfer_paper import index_bars

    day = date(2026, 12, 7)
    payload = {'stat': 'OK', 'fields': ['日期', '開盤指數', '最高指數', '最低指數', '收盤指數'],
               'data': [['115/12/07', '29,000.10', '29,100.50', '28,999.01', '29,049.20']]}
    assert index_bars(payload, day) == {day: (29000.10, 29100.50, 28999.01, 29049.20)}
    assert index_bars(payload, date(2026, 12, 8)).get(date(2026, 12, 8)) is None
    with pytest.raises(ValueError, match='Invalid index bar'):
        index_bars({**payload, 'data': payload['data'] * 2}, day)


def test_late_index_receipt_is_available_for_settlement_only(tmp_path):
    from scripts.operate_horizon_transfer_paper import index_row, read_index

    day = date(2026, 12, 7)
    received = datetime(2026, 12, 7, 19, 51, tzinfo=LOCAL)
    path = tmp_path / 'index.json'
    path.write_text(json.dumps(dict(received_at=received.isoformat(), query=str(day), data={
        'stat': 'OK', 'fields': ['日期', '開盤指數', '最高指數', '最低指數', '收盤指數'],
        'data': [['115/12/07', '29000', '29100', '28999', '29049']],
    })))
    assert read_index(path, datetime(2026, 12, 7, 19, 50, tzinfo=LOCAL), day=day)[0] == {}
    prices, _ = read_index(path, received, day=day)
    replay = index_row(day, prices[day], datetime(2026, 12, 8, 19, 50, tzinfo=LOCAL))
    assert replay['available_at'] == datetime(2026, 12, 7, 13, 30, tzinfo=LOCAL)
    assert replay['volume'] == 0


def test_issue_preserves_the_first_complete_transfer_receipt(tmp_path, monkeypatch):
    from scripts import operate_horizon_transfer_paper as transfer
    from twquant.horizon_paper import TARGETS

    day, pin = '2026-12-07', 'a' * 64
    policy = {'targets': {day: dict.fromkeys(TARGETS, '2027-01-01')}}
    monkeypatch.setattr(transfer.delivery, 'now_ns', lambda: cutoff_ns(day) - 10**9)
    rows = {symbol: dict.fromkeys(TARGETS, .6) for symbol in transfer.SYMBOLS}
    receipt = transfer.issue(tmp_path, pin, policy, day, lambda: (rows, dict.fromkeys(TARGETS, .5), {}))
    assert sum(map(len, receipt['rows'].values())) == 20
    assert transfer.delivery.read_day(tmp_path / 'deliveries.sqlite', pin, day) == receipt
    assert transfer.issue(tmp_path, pin, policy, day, lambda: pytest.fail('Recomputed a committed batch')) == receipt
