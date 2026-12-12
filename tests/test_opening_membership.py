from datetime import date



def test_a_changed_basket_charges_the_entrant_and_excludes_the_departed():
    from scripts import audit_opening_delivery as audit
    from scripts import opening_delivery as delivery
    dates = [date(2026,11,27),date(2026,11,30)]
    held, entrant = [str(n) for n in range(2000,2050)], '3001'
    basket = [*held[1:],entrant]
    due = delivery.rule.clock_us(dates[1],delivery.rule.DECISION)*1000
    rows = [dict(ticker=s,up=False,fallback=True) for s in held]
    batch = dict(protocol='sha',session=str(dates[1]),cutoff_ns=due,evidence_kind='private_local_delivery',
                 armed_ns=due-10,sent_ns=due,observed_ns=due,rows=rows)
    prices = {d:{s:(99,100) for s in [*held,entrant]} for d in dates}
    protocol = dict(task='opening',sessions=[str(dates[1])],tickers=held)
    report = audit.assess(protocol,'sha',dates[0],prices,{str(dates[1]):batch},due,
                          rosters={str(dates[1]):dict(tickers=basket)})
    assert report['score']['correct'] == 50
    current = report['daily_basket']
    assert current['score']['expected'] == 50 and current['score']['correct'] == 49
    assert current['by_ticker'][entrant] == dict(expected=1, answered=0, known=1, correct=0)
    assert held[0] not in current['by_ticker']
    assert current['score']['coverage'] == .98 and current['score']['minimum_stock_accuracy'] == 0
    assert current['changes'][str(dates[1])] == dict(added=[entrant],removed=[held[0]])
    missing = audit.assess(protocol,'sha',dates[0],prices,{},due)['daily_basket']
    assert missing['expected'] == missing['unverified_slots'] == 50
    assert missing['missing_sessions'] == [str(dates[1])]
    assert not missing['accepted']


def test_issuer_schedule_uses_the_effective_date_and_ignores_late_revisions(tmp_path):
    from scripts import opening_membership as issuer
    import json
    symbols = [str(x) for x in range(2000,2050)]
    def page(stocks):
        def rows(field):
            return ','.join('{'+field+':'+json.dumps(s)+',qty:1}' for s in stocks)
        visible = ''.join('股票代碼</span> <span>'+s+'</span>' for s in stocks[:5])
        return ('上傳時間：<span>2026-11-27 16:37:32</span>公告日期：<span>2026/11/30</span>'
                '股票實物申贖</h3>交易日期: <br>2026/11/27</div>'+visible+
                '<script>window.__NUXT__=(function(a){a.InKind={FundComposition:['+rows('stkcd')+
                ']};a.FundWeights={StockWeights:['+rows('code')+']};return {routePath:"/tradeInfo/pcf/0050"}}({}));</script>').encode()
    day = date(2026,11,30)
    earlier = '2026-11-28T00:00:00+00:00'
    issuer.preserve(tmp_path,page(symbols),earlier)
    changed = [*symbols[:-1],'3001']
    issuer.preserve(tmp_path,page(changed),'2026-11-30T00:59:00+00:00')
    from datetime import datetime
    assert issuer.for_session(tmp_path,day,date(2026,11,27),
                              as_of=datetime.fromisoformat('2026-11-27T23:59:59+00:00')) is None
    found = issuer.for_session(tmp_path,day,date(2026,11,27))
    assert found['tickers'] == symbols and found['received_at'] == earlier
    assert found['effective_date'] == str(day) and found['trade_date'] == '2026-11-27'
    assert issuer.for_session(tmp_path,day,date(2026,11,26)) is None
    assert issuer.for_session(tmp_path,date(2026,12,1),day) is None


def test_damaged_receipt_keeps_all_due_slots_in_the_audit(tmp_path):
    from scripts import audit_opening_delivery as audit, opening_trial_rule as rule
    day = date(2026,11,30)
    folder = tmp_path/'daily-membership'/str(day)
    folder.mkdir(parents=True)
    (folder/('0'*64+'.json')).write_text('{}')
    symbols = [str(i) for i in range(2000,2050)]
    result = audit.audit_cached(dict(sessions=[str(day)],tickers=symbols,task='opening'),'sha',date(2026,11,27),
                                tmp_path/'bars',tmp_path/'deliveries.sqlite',rule.clock_us(day,rule.DECISION)*1000)
    assert result['daily_basket']['invalid_sessions'] == [str(day)]
    assert result['daily_basket']['unverified_slots'] == result['score']['expected'] == 50


def test_frozen_grid_alone_cannot_pass_the_full_126_day_gate():
    from scripts import audit_opening_delivery as audit, opening_trial_rule as rule
    from datetime import timedelta
    day = date(2026,11,30)
    prior = date(2026,11,27)
    symbols = [str(i) for i in range(2000,2050)]
    dates, prices, batches, rosters = [], {prior:dict.fromkeys(symbols,(100,100))}, {}, {}
    while len(dates) < 126:
        if day.weekday() < 5:
            iso = str(day)
            due = rule.clock_us(day,rule.DECISION)*1000
            dates.append(iso)
            prices[day] = dict.fromkeys(symbols,(100,100))
            rosters[iso] = dict(tickers=symbols,holdings=symbols)
            batches[iso] = dict(protocol='sha',session=iso,cutoff_ns=due,evidence_kind='private_local_delivery',
                                armed_ns=due-1,sent_ns=due,observed_ns=due,
                                rows=[dict(ticker=s,up=False,fallback=True) for s in symbols])
        day += timedelta(days=1)
    protocol = dict(task='opening',sessions=dates,tickers=symbols)
    assert audit.assess(protocol,'sha',prior,prices,batches,due,rosters=rosters)['accepted']
    del rosters[dates[0]]
    report = audit.assess(protocol,'sha',prior,prices,batches,due,rosters=rosters)
    assert report['frozen_grid_accepted'] and not report['accepted']
    assert report['daily_basket']['score']['expected'] == 6300
    assert report['daily_basket']['score']['correct'] == 6250


def test_reverse_review_effective_morning_keeps_the_new_constituent_on_change_day():
    from scripts import research_opening_roster_replay as replay
    import pandas as pd
    days = pd.to_datetime(['2026-06-18','2026-06-22'])
    changed = [(days[1],{'2001'},{'2002'})]
    grid = replay.grids(days, {'2001','2330'}, changed)
    assert grid == {days[0]:{'2002','2330'}, days[1]:{'2001','2330'}}


def test_supplement_only_fills_absent_roster_rows_and_preserves_sealed_abstentions():
    import pandas as pd
    import pytest
    from scripts.research_opening_roster_replay import fill_absent
    date = pd.Timestamp('2026-05-05')
    grid = pd.DataFrame(dict(date=[date]*3, ticker=['2001','2002','2003'],
                             probability_up=[.6,None,None], control_overnight_sign=[.75,.25,None]))
    sealed = pd.MultiIndex.from_frame(grid.iloc[:2][['date','ticker']])
    new = pd.DataFrame(dict(date=[date],ticker=['2003'],probability_up=[.3],control_overnight_sign=[.25]))
    result = fill_absent(grid,sealed,new)
    assert result.probability_up.iloc[0] == .6 and pd.isna(result.probability_up.iloc[1])
    assert result.probability_up.iloc[2] == .3 and pd.isna(grid.probability_up.iloc[2])
    for other in ['2001','2002','9999']:
        with pytest.raises(ValueError):
            fill_absent(grid,sealed,new.assign(ticker=other))


def test_transfer_market_factors_require_agreement_among_training_stocks():
    import pandas as pd
    import pytest
    from scripts.research_opening_roster_transfer import common_context
    rows = pd.DataFrame(dict(date=pd.to_datetime(['2026-05-04']*3),ticker=['2330','2317','2002'],
                             global_return=[.03,None,.99]))
    assert common_context(rows,['global_return']).iloc[0,0] == .03
    rows.loc[1,'global_return'] = .02
    with pytest.raises(ValueError):
        common_context(rows,['global_return'])


def test_prepared_basket_reuses_only_a_matching_receipt_directory(tmp_path, monkeypatch):
    from scripts import opening_membership as membership
    day = date(2026,11,30)
    folder = tmp_path/'daily-membership'/str(day)
    folder.mkdir(parents=True)
    calls = []
    def resolve(protocol, root, day):
        calls.append(day)
        return (['3001'],'new') if (folder/'b.json').exists() else (['2330'],'old')
    monkeypatch.setattr(membership,'session_symbols',resolve)
    prepared = membership.prepare_symbols({},tmp_path,day)
    assert membership.confirm_symbols({},tmp_path,day,prepared) == (['2330'],'old')
    assert len(calls) == 1
    (folder/'b.json').write_bytes(b'revision')
    assert membership.confirm_symbols({},tmp_path,day,prepared) == (['3001'],'new')
    assert len(calls) == 2
