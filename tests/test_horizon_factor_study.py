from datetime import date, datetime, timezone
import json

import pandas as pd
import pytest


def test_flow_receipt_preserves_raw_and_actual_clock(tmp_path):
    from scripts.observe_horizon_factors import archive_response, urls

    day = date(2026,12,4)
    received = datetime(2026,12,4,11,51,tzinfo=timezone.utc)
    fields = ['證券代號','外陸資買進股數(不含外資自營商)','外陸資賣出股數(不含外資自營商)',
              '投信買進股數','投信賣出股數']
    payload = dict(stat='OK', date='20261204', fields=fields, data=[['2330','12','4','5','7']])
    raw = json.dumps(payload).encode()
    path = archive_response(tmp_path, 'flow', day, urls(day)['flow'], raw, received)
    record = json.loads(path.read_text())
    assert record['received_at'] == received.isoformat()
    assert record['published_at'] is None
    assert record['before_snapshot'] is True
    assert record['raw_json'].encode() == raw
    later = received.replace(minute=56)
    assert json.loads(archive_response(tmp_path,'flow',day,urls(day)['flow'],raw,later).read_text())['before_snapshot'] is False
    with pytest.raises(ValueError, match='session'):
        archive_response(tmp_path,'flow',day,urls(day)['flow'],raw.replace(b'20261204',b'20261203'),received)


def test_cash_proxy_uses_only_events_in_horizon_and_preserves_uncovered_windows():
    from scripts.research_horizon_factor_pair import horizon_cash

    days = pd.to_datetime(['2026-04-01','2026-04-02','2026-04-07'])
    examples = pd.DataFrame(dict(date=[days[0]]*3,ticker=['2330','2330','2317'],
                                 target_date=[days[1],days[2],days[1]],reference_close=[100.]*3))
    cash = pd.DataFrame(dict(date=[days[0],days[1],days[0]],ticker=['2330','2330','2317'],cash=[20.,3.,5.]))
    result = horizon_cash(examples,cash,[(days[0],days[1])])
    assert result.iloc[0] == pytest.approx(.03)
    assert pd.isna(result.iloc[1])
    assert result.iloc[2] == 0


def test_collect_retains_failed_attempts_without_claiming_raw_evidence(tmp_path, monkeypatch):
    from scripts import observe_horizon_factors as receipts

    def unavailable(*args, **kwargs):
        raise receipts.requests.Timeout()

    monkeypatch.setattr(receipts.requests, 'get', unavailable)
    results = receipts.collect(tmp_path)
    path, = tmp_path.glob('*/run-*.json')
    assert json.loads(path.read_text())['sources'] == results
    assert all(row == {'state':'unavailable','reason':'Timeout'} for row in results.values())
    assert len(list(path.parent.glob('*.json'))) == 1
