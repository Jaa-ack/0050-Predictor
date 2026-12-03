from datetime import datetime
import hashlib

import numpy as np
import pandas as pd
import pytest

from twquant.horizon_paper import LOCAL
from twquant.universe import TRAINING_TICKERS


def clock(value):
    return datetime.fromisoformat('2026-12-03T' + value).replace(tzinfo=LOCAL)


def test_snapshot_preserves_first_version_and_only_extends_night(tmp_path):
    from twquant.horizon_next.receipts import ReceiptStore

    store = ReceiptStore(tmp_path)
    for feature, minute, value in [('f_fx_change', '19:49', 1), ('f_fx_change', '19:53', 2),
                                   ('f_night_tx_return', '19:49', 3), ('f_night_tx_return', '19:54', 4),
                                   ('f_night_tx_return', '19:56', 5)]:
        stamp = clock(minute)
        store.capture('2026-12-03', 'fixture', str(value).encode(), stamp, [
            dict(ticker='*', feature=feature, value=value, effective_date='2026-12-03')])
    main, late = store.pair('2026-12-03', kind='observed')
    assert main.features().set_index('feature').value.to_dict() == {'f_fx_change': 1, 'f_night_tx_return': 3}
    assert late.features().set_index('feature').value.to_dict() == {'f_fx_change': 1, 'f_night_tx_return': 4}
    assert main.events[0]['source_published_at'] is None
    assert main.events[0]['clock_basis'] == 'receipt_upper_bound'
    assert main.events[0]['raw_sha256'] == hashlib.sha256(b'1').hexdigest()
    with pytest.raises(ValueError, match='clock'):
        store.capture('2026-12-03', 'fixture', b'bad', clock('19:32'), [
            dict(ticker='*', feature='f_fx_change', value=3, effective_date='2026-12-03',
                 published_at=clock('19:33'))])


def test_sequential_cash_and_share_changes_preserve_direction_and_ties():
    from twquant.horizon_next.actions import Action, hurdle, economic_return

    actions = [Action('cash', '2330', '2026-12-04', cash=5),
               Action('bonus', '2330', '2026-12-07', bonus=.1),
               Action('reduction', '2330', '2026-12-08', exchange_ratio=.8, cash=2)]
    a, b = hurdle(actions, '2330', '2026-12-03', '2026-12-08')
    for opening in (99, 100, 101):
        adjusted, required = economic_return(opening, 100, a, b)
        assert (adjusted > required) == (opening > 100)
    assert hurdle(actions, '2330', '2026-12-04', '2026-12-04') == (1, 0)
    assert hurdle([Action('cash', '2330', '2026-12-04', cash=5)], '2330',
                  '2026-12-03', '2026-12-04') == (1, -5)


def test_date_uniqueness_respects_session_gaps_and_whole_day_dependence():
    from twquant.horizon_next.validation import uniqueness

    days = pd.bdate_range('2026-01-01', periods=5)
    rows = pd.DataFrame({'date': [days[0], days[0], days[1]], 'target_date': [days[2], days[2], days[3]]})
    np.testing.assert_allclose(uniqueness(rows, days), [.75, .75, .75])
    rows.loc[2, 'target_date'] = days[4]
    np.testing.assert_allclose(uniqueness(rows, days), [.75, .75, 5/6])


def test_missing_experts_are_masked_and_all_missing_uses_prior():
    from twquant.horizon_next.models import mixture

    probabilities = np.array([[.8, np.nan], [np.nan, np.nan], [.9, .1]])
    p, w = mixture(probabilities, np.zeros_like(probabilities), .35)
    np.testing.assert_allclose(w, [[1, 0], [0, 0], [.5, .5]])
    np.testing.assert_allclose(p, [.8, .35, .5])


def test_feature_prefix_catches_negative_control_and_external_stock_cannot_move_core():
    from twquant.horizon_next.features import build_panel, prefix_audit

    days = pd.bdate_range('2026-01-01', periods=30)
    prices = []
    for symbol in (*TRAINING_TICKERS, '1216'):
        for i, day in enumerate(days):
            close = 100 + i + (i % 3)
            prices.append(dict(ticker=symbol, date=day, open=close, high=close+1, low=close-1, close=close,
                               volume=1000., available_at=day.tz_localize(LOCAL) + pd.Timedelta(hours=16)))
    bars = pd.DataFrame(prices)
    builder = lambda values: build_panel(values, days)
    assert prefix_audit(bars, builder, [days[20]])['passed']
    def leaky(values):
        out = builder(values)
        return out.assign(f_future=out.groupby('ticker').f_return_1.shift(-1))
    assert not prefix_audit(bars, leaky, [days[20]])['passed']
    changed = bars.assign(close=bars.close.where(bars.ticker.ne('1216'), 10000))
    pd.testing.assert_frame_equal(builder(bars).query("ticker != '1216'"),
                                  builder(changed).query("ticker != '1216'"))


def test_official_flow_adapter_keeps_zero_gross_and_actual_clock(tmp_path):
    import json
    from scripts.observe_horizon_factors import FLOW_FIELDS, urls
    from twquant.horizon_next.adapters import import_official
    from twquant.horizon_next.receipts import ReceiptStore

    fields = ['證券代號', *sorted(FLOW_FIELDS-{'證券代號'})]
    received = clock('18:45')
    values = dict.fromkeys(fields, '0')
    values.update({'證券代號': '2330', '外陸資買進股數(不含外資自營商)': '100',
                   '外陸資賣出股數(不含外資自營商)': '50'})
    raw = json.dumps(dict(stat='OK', date='20261203', fields=fields, data=[[values[x] for x in fields]]))
    source = tmp_path/'source.json'
    source.write_text(json.dumps(dict(source='flow', session='2026-12-03', url=urls(received.date())['flow'],
        raw_json=raw, raw_sha256=hashlib.sha256(raw.encode()).hexdigest(), received_at=received.isoformat())))
    store = ReceiptStore(tmp_path/'store')
    assert import_official(source, store)
    main, _ = store.pair('2026-12-03')
    values = main.features().set_index('feature')
    assert values.loc['f_flow_foreign_imbalance', 'value'] == pytest.approx(1/3)
    assert values.loc['f_flow_trust_imbalance', 'value'] == 0
    assert values.loc['f_flow_foreign_imbalance', 'available_at'] == '2026-12-03T10:45:00+00:00'


def test_pairing_counts_late_missing_and_unknown_slots():
    from twquant.horizon_next.validation import grid, paired_scores
    slots = grid({'2026-12-03': [], '2026-12-04': [str(1000+i) for i in range(50)]})
    slots['actual_return'] = np.where(slots.ticker.str.startswith('unknown'), np.nan, .05)
    slots['candidate'] = .8
    slots['reference'] = .9
    slots['candidate_timely'] = slots.ticker.ne('1000') & ~slots.ticker.str.startswith('unknown')
    slots['reference_timely'] = ~slots.ticker.str.startswith('unknown')
    result = paired_scores(slots, draws=20)['1']
    assert result['expected'] == 100
    assert result['correct'] == 49
    assert result['probability_common'] == 49
    assert result['unknown_roster_slots'] == 50
    assert result['added_errors'] == 1


def test_issued_batch_has_immutable_separate_receipt(tmp_path, monkeypatch):
    from scripts import opening_delivery
    from twquant.horizon_paper import cutoff_ns
    from twquant.horizon_next.operations import deliver, read
    stop = cutoff_ns('2026-12-03')
    times = iter([stop-3, stop-2, stop-1])
    monkeypatch.setattr(opening_delivery, 'now_ns', lambda: next(times))
    ids = [str(1000+i) for i in range(50)]
    rows = {symbol: {str(h): .6 for h in (1, 5, 10, 30)} for symbol in ids}
    first = deliver(tmp_path, 'a'*64, 'main', '2026-12-03', rows, stop-10, 'b'*64, {})
    assert first['sent_ns'] == stop-3 and first['observed_ns'] == stop-2
    assert read(tmp_path, 'a'*64, 'main', '2026-12-03') == first
    rows[ids[0]]['1'] = .1
    assert deliver(tmp_path, 'a'*64, 'main', '2026-12-03', rows, stop-10, 'b'*64, {}) == first


def test_private_readonly_view_rejects_bad_keys_and_labels_missing_delivery(tmp_path):
    from fastapi.testclient import TestClient
    from twquant.horizon_next.view import create_app

    with TestClient(create_app(tmp_path,'a'*64),base_url='http://localhost') as client:
        response = client.get('/', params={'day':'2026-12-03', 'ticker':'2330'})
        assert response.status_code == 200
        assert '尚無影子發報' in response.text
        assert client.get('/', params={'ticker':'<script>'}).status_code == 422
        assert client.post('/').status_code == 405


def test_price_cutoff_distinguishes_reconstructed_warmup_from_late_observation():
    from twquant.horizon_next.features import build_panel
    days = pd.bdate_range('2026-12-01', periods=2)
    prices = pd.DataFrame(dict(ticker=['2330','2330'],date=days,open=[100.,102.],high=[101.,103.],
        low=[99.,101.],close=[100.,102.],volume=[10.,10.],warmup=[True,False],
        available_at=days.tz_localize(LOCAL)+pd.Timedelta(hours=20)))
    result = build_panel(prices,days)
    assert result.reference_close.iloc[0] == 100
    assert pd.isna(result.reference_close.iloc[1])


def test_dynamic_model_ignores_perturbed_transfer_rows_and_scores_known_hurdle():
    from twquant.horizon_next.models import fit

    days = pd.bdate_range('2025-01-01', periods=102)
    stocks = (*TRAINING_TICKERS, '2412')
    records = []
    for i, day in enumerate(days[:-1]):
        for j, ticker in enumerate(stocks):
            r = np.sin(i/6+j)
            p = .04*r+.005*np.cos(i)
            records.append(dict(date=day, ticker=ticker, target_date=days[i+1],
                label_available_at=days[i+1].tz_localize(LOCAL)+pd.Timedelta(hours=16),
                actual_return=p,economic_return=p, f_mechanical_hurdle=0.,
                f_return_1=r, f_flow_foreign_imbalance=np.cos(i/6+j), f_market_breadth=i%10/10,
                f_market_return_20=np.sin(i/9), f_night_tx_return=np.cos(i/12)/100))
    data = pd.DataFrame(records)
    train, cal = data[data.date.lt(days[76])], data[data.date.ge(days[77])]
    modified = train.copy()
    modified.loc[modified.ticker.eq('2412'),['actual_return','f_return_1']] = 1000
    model = fit(train,cal,days,1,minimum=8)
    checked = fit(modified,cal,days,1,minimum=8)
    holdout = data.iloc[-10:].reset_index(drop=True)
    base = model.predict_details(holdout)
    assert len(model.distributions) >= 3
    np.testing.assert_array_equal(base.probability_up,checked.predict(holdout))
    np.testing.assert_allclose(base.filter(regex='^weight_').sum(axis=1),1)
    assert (model.predict(holdout.assign(f_mechanical_hurdle=.5)) <= base.probability_up).all()


def test_main_shadow_issues_and_settles_full_grid_from_one_pinned_model(tmp_path, monkeypatch):
    import joblib
    from scripts import opening_delivery
    from twquant.horizon_next import operations
    from twquant.horizon_next.models import Direction, ForecastModel, Gate
    from twquant.opening_gap import _sha

    anchor = '2026-12-03'
    sessions = ['2026-12-02',anchor,'2026-12-04','2026-12-10','2026-12-17','2027-01-15']
    prices = pd.DataFrame([dict(ticker='2330',date=pd.Timestamp(sessions[0]),open=100.,high=101.,low=99.,
                               close=100.,volume=100.,available_at=clock('20:00')-pd.Timedelta(days=1),
                               retrieved_at=clock('16:00'))])
    history = tmp_path/'warmup.parquet'
    prices.to_parquet(history)
    models = {h:ForecastModel(Direction(None,None,.52),{},Gate()) for h in (1,5,10,30)}
    model = tmp_path/'models.joblib'
    joblib.dump(models,model)
    ids = [str(1000+i) for i in range(50)]
    roster = dict(tickers=ids,receipt_sha256='b'*64)
    ends = dict(zip(('1','5','10','30'),sessions[2:],strict=True))
    protocol = dict(market_calendar=sessions,targets={anchor:ends},calendar_pin='c'*64,
                    model_sha256=_sha(model),use_adjusted_prices=dict.fromkeys(ends,True))
    pin = 'a'*64
    monkeypatch.setattr(operations,'load',lambda *_:protocol)
    monkeypatch.setattr(operations.opening_membership,'for_session',lambda *a,**k:roster)
    ticks = iter([pd.Timestamp(clock('19:51')).value+i for i in range(3)])
    monkeypatch.setattr(opening_delivery,'now_ns',lambda:next(ticks))
    batch = operations.issue(tmp_path,pin,'main',history,tmp_path,tmp_path)
    assert len(batch['rows']) == 50 and all(len(row)==4 for row in batch['rows'].values())
    assert batch['details']['forecasts'][ids[0]]['1']['direction_fallback']
    realized = {pd.Timestamp(anchor).date():dict.fromkeys(ids,(100.,100.)),
                pd.Timestamp(ends['1']).date():dict.fromkeys(ids,(101.,100.))}
    metadata = {key:dict(received_at=pd.Timestamp(key,tz=LOCAL)+pd.Timedelta(hours=16)) for key in realized}
    monkeypatch.setattr(operations,'bar_receipts',lambda *_:(realized,metadata))
    report = operations.settle(tmp_path,pin,tmp_path,tmp_path,
                               pd.Timestamp(ends['1'],tz=LOCAL).to_pydatetime()+pd.Timedelta(hours=18))
    result = report['comparisons']['main']['1']
    assert result['expected'] == result['answered'] == result['correct'] == 50
    assert not report['acceptance']['1']['passed']


def test_late_source_schema_and_known_ex_dividend_replay(tmp_path):
    from twquant.horizon_next.features import build_panel, prefix_audit
    from twquant.horizon_next.receipts import ReceiptStore

    days = pd.DatetimeIndex(['2026-12-02','2026-12-03'])
    bars = pd.DataFrame(dict(ticker=['2330']*2,date=days,open=[100.,95.],high=[100.,95.],
        low=[100.,95.],close=[100.,95.],volume=[10.,10.],
        available_at=days.tz_localize(LOCAL)+pd.Timedelta(hours=16)))
    store=ReceiptStore(tmp_path)
    store.capture('2026-12-03','fixture',b'cash and new factor',clock('18:00'),[
        dict(kind='action',ticker='2330',effective_date='2026-12-03',event_id='fixture-cash',
             terms=dict(kind='cash',cash=5.)),
        dict(ticker='2330',feature='f_notice_any',value=1.,effective_date='2026-12-03'),
    ],kind='synthetic')
    snapshot,_=store.pair('2026-12-03',kind='synthetic')

    def builder(prices):
        keys = days[days <= prices.date.max()]
        snapshots = {'2026-12-03':snapshot} if len(keys)==2 else {}
        return build_panel(prices,keys,snapshots)
    result=builder(bars)
    assert result.f_return_1.iloc[-1] == 0.
    assert result.reference_close.iloc[-1] == 95.
    assert prefix_audit(bars,builder,days[:1])['passed']


def test_identical_repeated_fetch_retains_first_arrival_without_hiding_reversion(tmp_path):
    from twquant.horizon_next.receipts import ReceiptStore

    store=ReceiptStore(tmp_path)
    for minute, value in [('18:10',1),('19:40',1)]:
        store.capture('2026-12-03','fixture',str(value).encode(),clock(minute),[
            dict(ticker='*',feature='f_fx_change',effective_date='2026-12-03',value=value)])
    first,_=store.pair('2026-12-03')
    assert first.events[0]['received_at'].endswith('10:10:00+00:00')
    for minute,value in [('19:42',2),('19:45',1)]:
        store.capture('2026-12-03','fixture',str(value).encode(),clock(minute),[
            dict(ticker='*',feature='f_fx_change',effective_date='2026-12-03',value=value)])
    amended,_=store.pair('2026-12-03')
    assert amended.events[0]['received_at'].endswith('11:45:00+00:00')
    assert len(amended.attempts)==4
