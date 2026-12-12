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


def test_current_results_expose_only_sealed_direction_and_outcome_fields(tmp_path):
    from scripts.paper_dashboard import project,render
    day='2026-12-03'
    (tmp_path/f'daily-opening-{day}.json').write_text(json.dumps(
        dict(state='settled',answered=50,correct=42,known=50,by_ticker={
            '2330':dict(predicted_up=True,actual_up=False,previous_close='PRIVATE'),
            '<script>':dict(predicted_up=True,actual_up=True)})))
    (tmp_path/f'daily_evaluation_{day}.json').write_text(json.dumps(
        dict(publication_on_time=False,directions=[['2330',-1,False],['2454',1,True]],
             horizons={'60':dict(correct=0,unknown=0,missing=0),'300':dict(correct=0,unknown=0,missing=0)})))
    r=project(tmp_path,tmp_path,dict(opening_dates=[day],intraday_dates=[day]),day)
    details=r['days'][0]['forecasts']
    assert details[0]==dict(ticker='2330',opening_up=True,actual_opening_up=False,trade_direction=-1,
                            trade_fallback=False,trade_timely=False)
    assert len(details)==2
    page=render(r).decode()
    assert '當日逐檔預測' in page and '遲報' in page and '預測下跌' in page
    assert 'PRIVATE' not in page and '<script>' not in page
