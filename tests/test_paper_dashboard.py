import json


def test_dashboard_projects_three_separate_full_denominators_without_provider_detail(tmp_path):
    from scripts.paper_dashboard import project
    start = '2026-12-03'
    later = '2026-12-04'
    catalog = dict(opening_dates=[start,later],intraday_dates=[start,later])
    (tmp_path/f'daily-opening-{start}.json').write_text(json.dumps(
        dict(state='settled',correct=42,answered=50,known=50,protocol_sha256='opening-pin',secret='PRIVATE')))
    (tmp_path/f'daily_evaluation_{start}.json').write_text(json.dumps(
        dict(publication_on_time=True,protocol_sha256='intraday-pin',directions=[['2330','PRIVATE',False]],
             horizons={'60':dict(correct=27,unknown=0,missing=0,timeouts=1),
                       '300':dict(correct=31,unknown=0,missing=0,timeouts=0)})))
    result = project(tmp_path,tmp_path,catalog,later)
    assert [p['target'] for p in result['days'][0]['results']] == ['opening','60','300']
    assert [p['correct'] for p in result['days'][0]['results']] == [42,27,31]
    assert all(p['expected']==50 for p in result['days'][1]['results'])
    assert [p['state'] for p in result['days'][1]['results']] == ['pending']*3
    assert 'PRIVATE' not in json.dumps(result)
