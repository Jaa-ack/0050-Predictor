"""Audit raw previous closes and test order-book imbalance near the opening direction boundary."""
import argparse
from contextlib import closing
from datetime import date, datetime, time
import hashlib
import json
import math
import sqlite3
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from scripts.audit_opening_receipts import by_ticker, official_bars
from twquant.direction_audit import load_membership_snapshot
from twquant.opening_capture import CUTOFF, TZ, WINDOW_START, session_us
from twquant.opening_gap import _metrics, _paired_hits
from twquant.universe import TRAINING_TICKERS

POLICIES = ('direct','book_at_tie','book_within_tick','book_anywhere','official_received','official_reconstructed')


def read_references(root, days, symbols):
    references = {}
    for day in days:
        path = root.resolve()/f'{day}.sqlite'
        if not path.is_file():
            continue
        start = session_us(day,time.min)
        cutoff = session_us(day,CUTOFF)
        rows = {}
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
            db.execute('BEGIN')
            for ticker in symbols:
                quote = db.execute("""SELECT previous_close,received_us FROM quotes
                    WHERE symbol=? AND source='websocket' AND previous_close>0 AND received_us>=? AND received_us<?
                    ORDER BY received_us DESC LIMIT 1""",(ticker,start,cutoff)).fetchone()
                if quote is not None:
                    rows[ticker] = dict(close=quote[0],received_us=quote[1])
        references[str(day)] = rows
    return references


def within_tick(day, first, second):
    # Adjacent legal prices straddling a bracket are separated by the lower bracket's tick.
    lower = min(first,second)
    for bound,step in ((10,.01),(50,.05),(100,.10),(500,.50),(1000,1)):
        if lower < bound:
            break
    else:
        step = 5 if day < date(2027,7,5) else 1
    return abs(first-second) <= step+1e-7


def forecast(day, row, *, official, official_timely):
    fallback = None if row is None else False
    result = dict.fromkeys(POLICIES,fallback)
    result.update(reference=None,book_available=False,band='missing_trial')
    if row is None:
        return result
    exchange, received = row['trial_exchange_us'], row['trial_received_us']
    gap, price = row['trial_gap'],row['trial_price']
    if not (type(exchange) is int and type(received) is int and
            session_us(day,WINDOW_START) <= exchange <= received < session_us(day,CUTOFF)
            and gap is not None and price is not None):
        return result
    if not (math.isfinite(gap) and gap > -1 and math.isfinite(price) and price > 0):
        raise ValueError('Invalid trial price or gap')
    implied = price/(1+gap)
    reference = round(implied,2)
    if not math.isclose(implied,reference,rel_tol=0,abs_tol=1e-7) or (gap>0) != (price>reference):
        raise ValueError('The recorded trial gap does not identify a valid cent-denominated reference')
    direct = price > reference
    book = row['book_imbalance']
    if book is not None and (not math.isfinite(book) or not -1 <= book <= 1):
        raise ValueError('Invalid book imbalance')
    book_vote = direct if book is None or book == 0 else book > 0
    near = within_tick(day,price,reference)
    official_vote = price > official if official is not None else direct
    return dict(direct=direct,book_at_tie=book_vote if price == reference else direct,
                book_within_tick=book_vote if near else direct,book_anywhere=book_vote,
                official_received=official_vote if official_timely else direct,official_reconstructed=official_vote,
                reference=reference,book_available=book is not None,
                band='at_close' if price == reference else 'one_tick' if near else 'farther')


def bar_receipts(folder, days):
    bars, receipts = {}, {}
    for day in days:
        path = folder/f'{day:%Y%m%d}.json'
        if not path.exists():
            continue
        body = path.read_bytes()
        doc = json.loads(body)
        uri = urlsplit(doc['url'])
        if ((uri.scheme,uri.netloc,uri.path) != ('https','www.twse.com.tw','/rwd/zh/afterTrading/MI_INDEX')
                or parse_qs(uri.query).get('date') != [day.strftime('%Y%m%d')]):
            raise ValueError('Unexpected TWSE receipt identity')
        clock = datetime.fromisoformat(doc['received_at'])
        if clock.utcoffset() is None or clock.astimezone(TZ).date() < day:
            raise ValueError('Invalid daily bar receipt time')
        bars[day] = official_bars(doc['data'],day)
        receipts[day] = dict(received_at=clock.isoformat(),sha256=hashlib.sha256(body).hexdigest())
    return bars,receipts


def score(days,symbols,observations,calibration,bars,receipts,references):
    if (len(days)<3 or list(days)!=sorted(set(days)) or len(set(symbols))!=len(symbols)
            or not set(TRAINING_TICKERS)<=set(symbols) or calibration['held_out']!=str(days[-1])):
        raise ValueError('Expected the original calibration cutoff and an ordered full trading grid')
    samples, untimely = [], []
    for prev,day in zip(days[:-1],days[1:],strict=True):
        by_symbol = by_ticker(observations.get(str(day),[]))
        prior_receipt = receipts.get(prev)
        timely = bool(prior_receipt and datetime.fromisoformat(prior_receipt['received_at']) <
                      datetime.combine(day,CUTOFF,TZ))
        if not timely:
            untimely.append(str(day))
        for ticker in symbols:
            close = bars.get(prev,{}).get(ticker,(None,None))[1]
            opening = bars.get(day,{}).get(ticker,(None,None))[0]
            pred = forecast(day,by_symbol.get(ticker),official=close,official_timely=timely)
            mature = (calibration['calibration_labels'].get(str(day),{}).get(ticker)
                      if ticker in TRAINING_TICKERS and day<days[-1] else None)
            if mature is not None and type(mature) is not bool:
                raise ValueError('Expected a timestamp-gated binary calibration label')
            ref = pred['reference']
            quote = references.get(str(day),{}).get(ticker)
            quoted = None
            if quote is not None:
                quoted = quote['close']
                if (not math.isfinite(quoted) or quoted <= 0 or type(quote['received_us']) is not int
                        or not session_us(day,time.min) <= quote['received_us'] < session_us(day,CUTOFF)):
                    raise ValueError('Invalid predecision quote receipt')
                if ref is not None and ref != quoted:
                    raise ValueError('Archived trial gap disagrees with the separately received quote')
            samples.append(dict(day=str(day),ticker=ticker,actual_return=opening/close-1 if opening and close else None,
                                mature=mature,reference_checked=quoted is not None and close is not None,
                                reference_mismatch=quoted is not None and close is not None and quoted!=close,
                                official_usable=bool(timely and close and ref is not None),**pred))
    frame = pd.DataFrame(samples)
    def compare(rows,universe,names):
        direct = rows.direct.astype(float)
        scores = {}
        for name in names:
            policy = rows.assign(probability_up=rows[name].astype(float))
            scores[name] = dict(_metrics(policy,universe),**_paired_hits(policy,direct))
        return scores

    core = frame.loc[frame.ticker.isin(TRAINING_TICKERS) & frame.day.lt(str(days[-1]))]
    development = compare(core.assign(actual_return=core.mature.astype(float)),TRAINING_TICKERS,POLICIES[:-1])
    def rank(name):
        values = development[name]
        return (values['coverage'],min(.75,values['minimum_stock_accuracy']),values['accuracy'])
    selected = max(development,key=rank)
    correct = frame.actual_return.notna() & frame.direct.notna() & frame.direct.eq(frame.actual_return.gt(0))
    counts = frame.assign(direct_error=~correct).groupby('band').agg(
        expected=('ticker','size'),errors=('direct_error','sum'),book_available=('book_available','sum'))
    return dict(evidence_kind='historical_receipt_replay',timely_issued_sessions=0,
                selected=selected,holdout_day=str(days[-1]),mature_training_labels=int(core.mature.notna().sum()),
                calibration=development,holdout=compare(frame.loc[frame.day.eq(str(days[-1]))],symbols,POLICIES),
                full=compare(frame,symbols,POLICIES),bands=counts.to_dict('index'),
                reference_checked=int(frame.reference_checked.sum()),reference_mismatches=int(frame.reference_mismatch.sum()),
                timed_official_comparisons=int(frame.official_usable.sum()),missing_prior_receipt_before_decision=untimely,
                book_coverage_by_day=frame.groupby('day').book_available.sum().to_dict(),
                missing_books={str(d):sorted(rows.ticker) for d,rows in frame.loc[~frame.book_available].groupby('day')},
                bar_receipts={str(d):r for d,r in receipts.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument('--archives',type=Path,help='Private daily WebSocket archives')
    reference.add_argument('--references',type=Path,help='Private export from read_references')
    for key in ('observations','calibration','membership','bars'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--sessions',nargs='+',type=date.fromisoformat,required=True)
    args = parser.parse_args()
    symbols = load_membership_snapshot(args.membership)['tickers']
    if len(symbols)!=50:
        parser.error('Expected fifty equities')
    bars,receipts = bar_receipts(args.bars,args.sessions)
    inputs = {k:getattr(args,k).read_bytes() for k in ('observations','calibration','membership')}
    if args.references:
        inputs['references'] = args.references.read_bytes()
        quotes = json.loads(inputs['references'])
    else:
        quotes = read_references(args.archives,args.sessions[1:],symbols)
    report = score(args.sessions,symbols,json.loads(inputs['observations']),json.loads(inputs['calibration']),bars,receipts,quotes)
    report['input_sha256'] = {k:hashlib.sha256(v).hexdigest() for k,v in inputs.items()}
    print(json.dumps(report,allow_nan=False,indent=2))


if __name__ == '__main__':
    main()
