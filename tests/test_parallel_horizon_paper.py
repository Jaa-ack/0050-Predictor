from datetime import datetime

from twquant.horizon_paper import LOCAL, TARGETS, cutoff_ns


def test_public_forecasts_keep_missing_slots_and_compare_only_two_timely_batches():
    from scripts.parallel_horizon_paper import strategy_rows

    day = '2026-12-07'
    targets = {day: dict(zip(TARGETS, ('2026-12-08', '2026-12-14', '2026-12-21', '2027-01-20'), strict=True))}
    names = [str(i) for i in range(2000, 2050)]
    a = dict(rows={s: dict.fromkeys(TARGETS, .7) for s in names}, thresholds=dict.fromkeys(TARGETS, .5),
             observed_ns=cutoff_ns(day)-1, roster_sha256='same')
    b = {**a, 'rows': {s: dict.fromkeys(TARGETS, .4 if i < 3 else .7) for i, s in enumerate(names)}}
    now = datetime(2026,12,7,20,30,tzinfo=LOCAL)
    v1 = strategy_rows('v1', targets, {day:a}, {}, {day:names}, now)
    v2 = strategy_rows('v2', targets, {day:b}, {}, {day:names}, now, reference={day:a})
    assert len(v1+v2)==8
    assert v2[0]['night_input']=='price_only' and all(r['night_input'] is None for r in v2[1:])
    assert all(r['predicted_up']==50 and r['changed_calls'] is None for r in v1)
    assert all(r['predicted_up']==47 and r['changed_calls']==3 and r['state']=='pending' for r in v2)
    missing = strategy_rows('v2', targets, {}, {}, {day:names}, now, reference={day:a})
    assert all(r['expected']==50 and r['state']=='missing_report' and r['predicted_up'] is None for r in missing)
    late = strategy_rows('v2', targets, {day:{**b,'observed_ns':cutoff_ns(day)}}, {}, {day:names}, now,
                         reference={day:a})
    assert all(r['answered']==0 and r['changed_calls'] is None for r in late)
