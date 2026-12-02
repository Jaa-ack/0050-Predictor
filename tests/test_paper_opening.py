from datetime import date
import sqlite3

from scripts import opening_trial_rule as rule
from twquant.opening_capture import SCHEMA


def market(tmp_path, day):
    due = rule.clock_us(day, rule.DECISION)
    db = sqlite3.connect(tmp_path / f'{day}.sqlite')
    db.executescript(SCHEMA)
    db.execute("INSERT INTO quotes VALUES ('2330','websocket',?,100,NULL,NULL,'q')", (due-2000000,))
    for offset, received, price in [(30000000,2000000,101),(1500000,1000000,99)]:
        db.execute("INSERT INTO trials VALUES ('2330','websocket',?,?,?,?,NULL,NULL,NULL,'[]',?)",
                   (due-offset,due-received,0,price,str(price)))
    db.commit()
    return db


def test_early_rule_ignores_exact_cutoff_receipt_and_preserves_30_second_window(tmp_path):
    from scripts.paper_opening import directions
    with market(tmp_path, date(2026,12,3)) as db:
        assert directions(db,date(2026,12,3),['2330'])[0]['up'] is True
        assert rule.directions(db,date(2026,12,3),['2330'])[0]['up'] is False


def test_advance_delivery_requires_the_original_clocks_and_keeps_all_missing_slots():
    from scripts.paper_opening import score_day, cutoffs
    day = date(2026,12,3)
    received, effective = cutoffs(day)
    tickers = [str(t) for t in range(2200,2250)]
    roster = dict(tickers=tickers,receipt_sha256='a'*64)
    rows = [dict(ticker=t,up=False,fallback=True) for t in tickers]
    prices = dict.fromkeys(tickers,(99,100))
    batch = dict(session=str(day),protocol='p',armed_ns=received-100,sent_ns=received,
                 observed_ns=effective-1,input_cutoff_ns=received,cutoff_ns=effective,
                 basket_receipt_sha256='a'*64,rows=rows)
    OK = score_day(day,'p',roster,batch,prices,prices)
    assert (OK['expected'],OK['answered'],OK['correct'],OK['state'])==(50,50,50,'settled')
    for observed, state in [(effective,'late'),(effective+1,'late')]:
        result = score_day(day,'p',roster,dict(batch,observed_ns=observed),prices,prices)
        assert (result['expected'],result['answered'],result['correct'],result['state'])==(50,0,0,state)
    assert score_day(day,'p',None,None,prices,prices)['expected']==50
