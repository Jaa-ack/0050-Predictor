from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import joblib


TZ = ZoneInfo('Asia/Taipei')


def test_schedule_uses_exchange_sessions_and_preserves_missing_slots():
    from twquant.horizon_paper import schedules, summaries

    days = pd.bdate_range('2027-01-04', periods=32).strftime('%Y-%m-%d').tolist()
    targets = schedules(days, days[:2])
    assert targets[days[0]] == {'1':days[1], '5':days[5], '10':days[10], '30':days[30]}
    now = datetime.fromisoformat(days[1]+'T20:10:00').replace(tzinfo=TZ)
    report = summaries(targets, {}, {}, now)
    opening = next(r for r in report if r['date']==days[0] and r['target']=='1')
    assert (opening['state'],opening['matured'],opening['correct'],opening['expected']) == ('missing_report',True,0,50)
    later = next(r for r in report if r['date']==days[0] and r['target']=='30')
    assert later['matured'] is False


def test_scoring_uses_anchor_close_and_disqualifies_a_late_receipt():
    from twquant.horizon_paper import summaries, cutoff_ns

    day, end = '2027-01-04','2027-01-05'
    names = [str(2000+i) for i in range(50)]
    batches = {day:dict(rows={s:{'1':.6,'5':.6,'10':.6,'30':.6} for s in names},
                        thresholds={'1':.5,'5':.5,'10':.5,'30':.5},observed_ns=cutoff_ns(day)-1)}
    markets = {day:{s:(99.,100.) for s in names},end:{s:(101.,120.) for s in names}}
    schedules = {day:{'1':end,'5':'2027-01-11','10':'2027-01-18','30':'2027-02-15'}}
    now = datetime(2027,1,5,18,0,tzinfo=TZ)
    row=next(r for r in summaries(schedules,batches,markets,now) if r['target']=='1')
    assert (row['state'],row['matured'],row['answered'],row['correct']) == ('settled',True,50,50)
    batches[day]['observed_ns'] = cutoff_ns(day)
    row=next(r for r in summaries(schedules,batches,markets,now) if r['target']=='1')
    assert (row['state'],row['answered'],row['correct'],row['known']) == ('late',0,0,50)


def test_audit_preserves_flat_prices_and_missing_batch_against_fixed_baseline():
    from twquant.horizon_paper import audit, summaries

    day, end = '2027-01-04', '2027-01-05'
    names = [str(2000+i) for i in range(50)]
    raw = {day: {s: (99., 100.) for s in names},
           end: {s: (100. if int(s) % 2 else 101., 120.) for s in names}}
    now = datetime(2027,1,5,18,0,tzinfo=TZ)
    details = {}
    rows = summaries({day: {'1': end}}, {}, raw, now, rosters={day: names}, details=details)
    metrics = audit(rows, details)['1']
    assert (metrics['expected'], metrics['known'], metrics['answered'], metrics['coverage']) == (50,50,0,0)
    assert metrics['recall'] == {'up':0,'not_up':0}
    assert metrics['paired_to_always_up'] == {'rescued':0,'added_errors':25}
    assert metrics['weakest_stocks'] == names[:5]
    assert metrics['unattributed'] == 0
    assert not metrics['empirical_target_met']


def test_current_local_web_serves_four_horizons_and_rejects_replay_as_paper(tmp_path):
    from fastapi.testclient import TestClient
    from twquant.horizon_web import create_horizon_app

    site = Path(__file__).resolve().parents[1] / 'site'
    client = TestClient(create_horizon_app(tmp_path,site))
    page = client.get('/')
    assert page.status_code == 200
    assert all(token in page.text for token in ('08:30','T+1','T+5','T+10','T+30'))
    assert not any(token in page.text for token in ('08:59','10:00','另開私人日報'))
    assert client.get('/api/results').json() == {'results':[]}
    assert client.get('/api/preopen-results').json() == {'results':[]}
    (tmp_path/'preopen-public-results.json').write_text(json.dumps(
        dict(evidence='historical_reconstruction', results=[])))
    assert client.get('/api/preopen-results').status_code == 503
    result = tmp_path/'results.json'
    result.write_text(json.dumps(dict(evidence='historical_reconstruction',results=[])))
    assert client.get('/api/results').status_code == 503


def test_prospective_batch_is_immutable_and_has_an_independent_receipt(tmp_path,monkeypatch):
    from scripts import operate_opening_horizons as paper
    from twquant.horizon_paper import TARGETS, cutoff_ns
    from twquant.opening_gap import OpeningGapModel, _sha
    from twquant.opening_horizons import ProbabilityModel

    day = '2026-12-04'
    symbols = [str(2000+i) for i in range(50)]
    model = ProbabilityModel(OpeningGapModel('prior',.6,()))
    serialized = tmp_path/'models.joblib'
    joblib.dump({int(h):{'candidates':{'prior':model}} for h in TARGETS},serialized)
    choices = {h:dict(model='prior',threshold=.5) for h in TARGETS}
    protocol = dict(market_calendar=['2026-12-03',day], targets={day:{h:'2026-12-07' for h in TARGETS}},
                    choices=choices,model_sha256=_sha(serialized))
    monkeypatch.setattr(paper.membership,'for_session',lambda *args,**kwargs:
                        dict(tickers=symbols,receipt_sha256='a'*64))
    monkeypatch.setattr(paper,'forecast_frame',lambda *args:pd.DataFrame({'ticker':symbols}))
    deadline = cutoff_ns(day)
    stamps = iter([deadline-4*10**9, deadline-3*10**9, deadline-2*10**9, deadline-10**9])
    monkeypatch.setattr(paper.opening_delivery,'now_ns',lambda:next(stamps))
    pin = 'c'*64
    first = paper.issue(tmp_path,protocol,pin,day,tmp_path/'history.parquet')
    second = paper.issue(tmp_path,protocol,pin,day,tmp_path/'history.parquet')
    assert first == second
    assert sum(len(row) for row in first['rows'].values()) == 200
    assert first['sent_ns'] < first['observed_ns'] < first['cutoff_ns']
