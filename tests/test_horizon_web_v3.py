"""Tests for multi-strategy (V1/V2/V3) local showcase server and standalone V3 site publisher."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def _sample_row(strategy, *, date='2026-12-07', target='1', target_date='2026-12-08',
                predicted_up=42, changed_calls=None, night_input=None, matured=False,
                state='pending', correct=0, known=0):
    return dict(
        strategy=strategy,
        date=date,
        target=target,
        target_date=target_date,
        matured=matured,
        state=state,
        expected=50,
        correct=correct,
        answered=50,
        known=known,
        predicted_up=predicted_up,
        changed_calls=changed_calls,
        night_input=night_input,
    )


def test_horizon_web_recognizes_v3_and_merges_v1_v2_v3_roots(tmp_path):
    from twquant.horizon_web import create_horizon_app

    site = Path(__file__).resolve().parents[1] / 'site'
    v1_root = tmp_path / 'v1'
    v2_root = tmp_path / 'v2'
    v3_root = tmp_path / 'v3'
    for d in (v1_root, v2_root, v3_root):
        d.mkdir()

    (v1_root / 'protocol.json').write_text(json.dumps(dict(task='2000_future_open_above_anchor_close_v1')))
    (v1_root / 'results.json').write_text(json.dumps(dict(
        evidence='paper_delivery',
        results=[{k: v for k, v in _sample_row('v1', predicted_up=46).items() if k != 'strategy'}],
    )))

    (v2_root / 'protocol.json').write_text(json.dumps(dict(task='2000_future_open_above_anchor_close_v2')))
    (v2_root / 'results.json').write_text(json.dumps(dict(
        evidence='paper_delivery',
        results=[{k: v for k, v in _sample_row('v2', predicted_up=43, changed_calls=3, night_input='price_only').items() if k != 'strategy'}],
    )))

    (v3_root / 'protocol.json').write_text(json.dumps(dict(task='2000_future_open_above_anchor_close_v3')))
    (v3_root / 'results.json').write_text(json.dumps(dict(
        evidence='paper_delivery',
        strategy='v3',
        results=[_sample_row('v3', predicted_up=41, changed_calls=5, night_input='taifex_mis')],
    )))

    # Single V3 root recognizes strategy='v3'
    solo = TestClient(create_horizon_app(v3_root, site))
    solo_all = solo.get('/api/results?strategies=all')
    assert solo_all.status_code == 200
    assert [r['strategy'] for r in solo_all.json()['results']] == ['v3']

    # Combined V1 + V2 + V3 roots merge cleanly sorted by (date, int(target), strategy)
    combined = TestClient(create_horizon_app(v1_root, site, extra_roots=(v2_root, v3_root)))
    resp = combined.get('/api/results?strategies=all')
    assert resp.status_code == 200
    rows = resp.json()['results']
    assert [(r['strategy'], r['predicted_up'], r['night_input']) for r in rows] == [
        ('v1', 46, None),
        ('v2', 43, 'price_only'),
        ('v3', 41, 'taifex_mis'),
    ]

    # Non-paper_delivery in an extra root still fails closed with HTTP 503
    (v3_root / 'results.json').write_text(json.dumps(dict(evidence='historical_reconstruction', results=[])))
    assert combined.get('/api/results?strategies=all').status_code == 503


def test_v3_site_publisher_validates_strict_aggregate_allowlist_and_units(tmp_path):
    from scripts import publish_horizon_v3_site as pub

    v3_root = tmp_path / 'v3'
    v3_root.mkdir()
    valid_row = _sample_row('v3', predicted_up=41, changed_calls=5, night_input='taifex_mis')
    (v3_root / 'results.json').write_text(json.dumps(dict(
        evidence='paper_delivery',
        strategy='v3',
        results=[valid_row],
    )))

    rows = pub.load_v3_rows(v3_root)
    assert rows == [valid_row]

    # Rejects any extra ticker/probability leak
    bad = dict(valid_row, ticker='2330')
    (v3_root / 'results.json').write_text(json.dumps(dict(evidence='paper_delivery', strategy='v3', results=[bad])))
    with pytest.raises(ValueError):
        pub.load_v3_rows(v3_root)

    # Rejects non-v3 strategy rows so it can never overwrite V1/V2
    wrong_strat = _sample_row('v2', predicted_up=43, changed_calls=3, night_input='price_only')
    (v3_root / 'results.json').write_text(json.dumps(dict(evidence='paper_delivery', strategy='v3', results=[wrong_strat])))
    with pytest.raises(ValueError):
        pub.load_v3_rows(v3_root)

    # Generates staggered hardened systemd unit files
    formal = dict(
        anchors=['2026-12-07'],
        targets={'2026-12-07': {'1': '2026-12-08', '5': '2026-12-14', '10': '2026-12-21', '30': '2027-01-19'}},
    )
    files = pub.units(
        Path('/opt/twquant-opening-paper-v3/runtime'),
        Path('/opt/twquant-opening-paper/app'),
        Path('/opt/twquant-pilot/venv/bin/python'),
        Path('/opt/twquant-opening-paper-v2/credentials/site'),
        formal,
    )
    assert set(files) == {'twquant-horizon-v3-publish.service', 'twquant-horizon-v3-publish.timer'}
    assert 'ProtectSystem=strict' in files['twquant-horizon-v3-publish.service']
    assert 'scripts.publish_horizon_v3_site' in files['twquant-horizon-v3-publish.service']
    assert '16:45:00' in files['twquant-horizon-v3-publish.timer']
    assert '20:32:00' in files['twquant-horizon-v3-publish.timer']
