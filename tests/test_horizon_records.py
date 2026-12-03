from datetime import datetime
import json
from zoneinfo import ZoneInfo


def test_private_record_keeps_audit_and_exports_only_site_aggregates(tmp_path):
    from scripts.archive_horizon_records import save_daily, site_payload

    row = dict(date='2026-12-04', target='1', target_date='2026-12-07',
               matured=False, state='pending', expected=50, correct=0, answered=50,
               known=0)
    (tmp_path/'results.json').write_text(json.dumps(dict(
        evidence='paper_delivery', results=[dict(row, private_trace='test-only')]),
        ensure_ascii=False))
    evaluation = dict(evidence='paper_delivery', targets={'1': {'by_stock': {'2330': 1}}})
    (tmp_path/'evaluation.json').write_text(json.dumps(evaluation))
    now = datetime(2026,12,4,20,35,tzinfo=ZoneInfo('Asia/Taipei'))
    services = {'forecast': {'Result': 'success'}}
    path = save_daily(tmp_path, now, services)

    record = json.loads(path.read_text())
    assert path == tmp_path/'records'/'2026-12-04.json'
    assert record['as_of'] == now.isoformat()
    assert record['services'] == services and record['evaluation'] == evaluation
    assert record['site_payload'] == site_payload(tmp_path) == {'version': 2, 'results': [row]}
    assert '2330' not in json.dumps(site_payload(tmp_path))
    assert path.stat().st_mode & 0o077 == 0


def test_export_rejects_historical_replay(tmp_path):
    import pytest

    from scripts.archive_horizon_records import site_payload

    (tmp_path/'results.json').write_text('{"evidence":"historical_reconstruction","results":[]}')
    with pytest.raises(ValueError, match='paper delivery'):
        site_payload(tmp_path)
