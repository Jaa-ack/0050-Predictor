from datetime import datetime

from scripts import operate_preopen_paper as paper
from twquant.horizon_paper import LOCAL


def test_directions_preserve_ties_pending_and_missing_slots():
    names = [str(n) for n in range(1000, 1050)]
    anchor, due = '2026-12-10', '2026-12-11'
    roster = {'tickers': names, 'receipt_sha256': 'matched'}
    calendar = [anchor, due]
    targets = dict.fromkeys(('1','5','10','30'), due)
    policy = {'pin': 'transfer-test'}
    batch = dict(strategy='v3', roster_sha256='matched', maturities=targets,
                 observed_ns=paper.top.cutoff_0830_ns(due)-1_000_000_000,
                 rows={s: dict.fromkeys(targets, 0.2) for s in names},
                 thresholds=dict.fromkeys(targets, 0.5), details=dict(transfer_pin=policy['pin'],
                 transfer_rows={'0050': dict.fromkeys(targets, 0.5)}))
    before = datetime(2026,12,11,9,10,tzinfo=LOCAL)
    quotes = {anchor:{names[0]:(99,100),'0050':(99,100)}, due:{names[0]:(100,101),'0050':(101,102)}}
    pending = paper.project_anchor(calendar, anchor, targets, roster, batch, policy, quotes, before)[0]
    assert pending['state']=='pending' and pending['constituents'][0]==[names[0],False,None]
    assert pending['transfers'][0]==['0050',True,None]
    result=paper.project_anchor(calendar, anchor, targets, roster, batch, policy, quotes,
                                before.replace(hour=16))[0]
    assert result['state']=='incomplete' and result['constituents'][0]==[names[0],False,False]
    assert result['transfers'][0]==['0050',True,True]
    assert result['transfers'][1]==['1216',None,None]
    missing = paper.project_anchor(calendar, anchor, targets, roster, None, policy, quotes,
                                   before.replace(hour=16))[0]
    assert missing['state']=='missing_report' and missing['constituents'][0]==[names[0],None,False]


def test_only_preopen_services_remain_active_in_generated_units():
    from pathlib import Path
    calendar = ['2026-12-10','2026-12-11']
    protocol = {'market_calendar':calendar,'anchors':[calendar[0]],
                'targets':{calendar[0]:dict.fromkeys(('1','5','10','30'),calendar[1])}}
    generated = paper.units(*(Path('/opt/test') for _ in range(5)),protocol)
    assert len(generated) == 12
    assert set(generated) == {
        f'twquant-preopen-{job}.{kind}' for job in
        ('night-close','preopen','forecast','aux','settle','publish') for kind in ('service','timer')
    }
    assert 'scripts.operate_preopen_paper' in generated['twquant-preopen-forecast.service']
    assert '08:23:00 Asia/Taipei' in generated['twquant-preopen-forecast.timer']
    assert 'LoadCredential=site:' in generated['twquant-preopen-publish.service']
    assert all('telegram' not in contents for contents in generated.values())


def test_backtest_windows_keep_unknown_outcomes_and_count_known_missing_calls():
    import pandas as pd
    from scripts.research_preopen_history import horizon_metrics

    rows = pd.DataFrame({
        'date': pd.to_datetime(['2026-09-20', '2026-09-21', '2026-09-22', '2026-09-23']),
        'ticker': ['2330'] * 4,
        'horizon': [5] * 4,
        'actual_return': [0.02, 0.0, -0.02, None],
        'probability_up': [0.51, None, 0.2, 0.9],
        'threshold': [0.5, None, 0.5, 0.5],
    })
    results = horizon_metrics(rows)
    assert results['126']['5']['expected'] == results['126']['5']['known'] == 2
    assert results['126']['5']['correct'] == 1
    assert results['175']['5']['expected'] == 4
    assert results['175']['5']['known'] == 3
    assert results['175']['5']['accuracy'] == 2/3
