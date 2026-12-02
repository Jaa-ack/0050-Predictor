"""Prospective direct-trial paper delivery, with a one-second publication budget."""
import argparse
from contextlib import closing
from datetime import date, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3

from scripts import opening_delivery as delivery, opening_forward as forward
from scripts import opening_membership as membership, opening_trial_rule as rule
from scripts.audit_opening_receipts import read_bars
from twquant import opening_compare
from twquant.universe import TRAINING_TICKERS

MODEL = 'direct_trial_v1_advance_delivery'
CODE = ('paper_opening.py', 'opening_trial_rule.py', 'opening_delivery.py', 'opening_membership.py',
        'opening_forward.py', 'audit_opening_receipts.py')
SECOND_NS = 10**9


def cutoffs(day):
    effective = rule.clock_us(day, rule.DECISION) * 1000
    return effective - SECOND_NS, effective


def code_hashes():
    return {name: rule.digest(Path(__file__).with_name(name).read_bytes()) for name in CODE}


def plan(tickers, sessions, previous, now):
    dates = [date.fromisoformat(day) for day in sessions]
    if (len(dates) < 126 or sorted(set(dates)) != dates or dates[0] <= now.date() or previous >= dates[0]
            or any(day.weekday() >= 5 for day in dates)
            or len(tickers) != 50 or len(set(tickers)) != 50 or not set(TRAINING_TICKERS) <= set(tickers)):
        raise ValueError('Invalid prospective calendar or fifty-stock anchor')
    return dict(model=MODEL, task='0859_open_above_previous_session_close', universe_policy=membership.DAILY,
                sessions=sessions, previous_session=str(previous), tickers=tickers, frozen_at=now.isoformat(),
                input_local='08:58:59', effective_local='08:59:00', window_start_local='08:58:30',
                published_before_effective=True, implementation=code_hashes())


def load(path, sha):
    body = path.read_bytes()
    protocol = json.loads(body)
    if (hashlib.sha256(body).hexdigest() != sha or protocol['model'] != MODEL
            or protocol['implementation'] != code_hashes()):
        raise ValueError('Unexpected paper opening protocol or implementation')
    return protocol


def directions(db, day, symbols):
    # TEMP views restrict receipts in the same snapshot, keeping the parent rule's event window.
    first, _ = cutoffs(day)
    for table in ('quotes', 'trials'):
        db.execute(f'CREATE TEMP VIEW {table} AS SELECT * FROM main.{table} WHERE received_us < {first//1000}')
    try:
        return rule.directions(db, day, symbols)
    finally:
        db.execute('DROP VIEW temp.quotes')
        db.execute('DROP VIEW temp.trials')


def roster_for(root, protocol, day, *, as_of=None):
    pos = protocol['sessions'].index(str(day))
    prior = date.fromisoformat(protocol['sessions'][pos-1] if pos else protocol['previous_session'])
    boundary = datetime.combine(day,rule.DECISION,rule.LOCAL) - timedelta(seconds=1, microseconds=1)
    return membership.for_session(root/'daily-membership',day,prior,as_of=min(boundary,as_of) if as_of else boundary)


def issue(protocol, sha, root):
    armed = delivery.now_ns()
    day = datetime.fromtimestamp(armed//SECOND_NS,rule.LOCAL).date()
    if str(day) not in protocol['sessions']:
        return None
    cutoff, effective = cutoffs(day)
    ledger = root/'deliveries.sqlite'
    if armed < cutoff-60*SECOND_NS or armed >= effective:
        return None
    with closing(delivery._open(ledger)) as inbox:
        if delivery._batch(inbox,sha,str(day)) is None:
            if armed >= cutoff:
                return None
            path = root/f'{day}.sqlite'
            # Parse the standard issuer receipt outside the last second when possible.
            receipt_files = membership._receipt_files(root,day)
            roster = roster_for(root,protocol,day)
            delivery._wait_for(cutoff)
            if membership._receipt_files(root,day) != receipt_files:
                roster = roster_for(root,protocol,day)
            symbols = sorted(roster['tickers']) if roster else protocol['tickers']
            if path.is_file():
                with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as archive:
                    rows = directions(archive,day,symbols)
            else:
                return None
            sent = delivery.now_ns()
            if sent < cutoff:
                raise ValueError('Publication clock moved backwards')
            batch = dict(evidence_kind='private_local_delivery',protocol=sha,session=str(day),cutoff_ns=effective,
                         input_cutoff_ns=cutoff,armed_ns=armed,sent_ns=sent,rows=rows,
                         basket_receipt_sha256=roster['receipt_sha256'] if roster else None)
            body = json.dumps(batch,allow_nan=False,separators=(',',':')).encode()
            with inbox:
                inbox.execute('INSERT OR IGNORE INTO batches VALUES (?,?,?,?)',(sha,str(day),body,rule.digest(body)))
    return delivery._acknowledge(ledger,sha,str(day))


def score_day(day, sha, roster, batch, previous_bars, current_bars):
    first, effective = cutoffs(day)
    state = 'missing_report' if batch is None else 'unverified_roster' if roster is None else 'invalid_report'
    timely = False
    prices, predicted = {}, {}
    if roster is not None:
        symbols = sorted(roster['tickers'])
        for ticker in symbols:
            close = previous_bars.get(ticker,(None,None))[1]
            opening = current_bars.get(ticker,(None,None))[0]
            if close and opening:
                prices[ticker] = opening > close
        if batch:
            rows = batch['rows']
            if (batch['protocol']==sha and batch['session']==str(day) and batch['input_cutoff_ns']==first
                    and batch['cutoff_ns']==effective and batch['basket_receipt_sha256']==roster['receipt_sha256']
                    and first-60*SECOND_NS <= batch['armed_ns'] < first <= batch['sent_ns'] <= batch['observed_ns']
                    and [r['ticker'] for r in rows]==symbols
                    and all(type(r['up']) is bool and type(r['fallback']) is bool and
                            (not r['up'] if r['fallback'] else
                             0 < r['reference_received_us'] < first//1000 and
                             rule.clock_us(day,rule.time(8,58,30)) <= r['trial_exchange_us'] <= r['trial_received_us'] < first//1000)
                            for r in rows)):
                timely = batch['observed_ns'] < effective
                state = ('settled' if len(prices)==50 else 'missing_official_answers') if timely else 'late'
                if timely:
                    predicted = {row['ticker']:row['up'] for row in rows}
    known_up = sum(prices.values())
    correct_up = sum(value and predicted.get(ticker) is True for ticker,value in prices.items())
    correct_not_up = sum(not value and predicted.get(ticker) is False for ticker,value in prices.items())
    by_ticker = {ticker:dict(predicted_up=predicted.get(ticker),actual_up=prices.get(ticker))
                 for ticker in sorted(roster['tickers'])} if roster else {}
    return dict(state=state,expected=50,answered=len(predicted),correct=correct_up+correct_not_up,known=len(prices),
                known_up=known_up,known_not_up=len(prices)-known_up,correct_up=correct_up,correct_not_up=correct_not_up,
                timely=timely,roster_verified=roster is not None,
                observed_ns=batch['observed_ns'] if batch else None,by_ticker=by_ticker)


def settle(protocol, sha, root, now):
    day = now.date()
    if now.hour < 14:
        return False
    days = [date.fromisoformat(s) for s in protocol['sessions'] if s <= str(day)]
    if not days:
        return True
    bars = root/'twse-raw-check'
    prior = date.fromisoformat(protocol['previous_session'])
    prior_ok = forward.fetch_bars(bars,prior)
    all_available = prior_ok
    for day in days:
        out = root/f'daily-opening-{day}.json'
        current_ok = forward.fetch_bars(bars,day)
        all_available &= current_ok
        if out.is_file() and json.loads(out.read_bytes()).get('official_bars_complete'):
            prior,prior_ok = day,current_ok
            continue
        roster = roster_for(root,protocol,day)
        batch = delivery.read_day(root/'deliveries.sqlite',sha,str(day))
        result = score_day(day,sha,roster,batch,read_bars(bars/f'{prior:%Y%m%d}.json',prior),
                           read_bars(bars/f'{day:%Y%m%d}.json',day))
        opening_compare._save(out,dict(date=str(day),as_of=now.isoformat(),protocol_sha256=sha,
                                       official_bars_complete=bool(prior_ok and current_ok),**result))
        prior,prior_ok = day,current_ok
    return all_available


def archive_day(root, now):
    from tempfile import TemporaryDirectory

    day = now.date().isoformat()
    if not (root/f'daily-opening-{day}.json').is_file():
        return False
    sources = [path for path in (root/f'{day}.sqlite',root/'deliveries.sqlite') if path.is_file()]
    if not sources:
        return True
    final = root/'backups'/day
    if final.is_dir():
        return True
    if shutil.disk_usage(root).free < 4*1024**3 + sum(p.stat().st_size for p in sources):
        return False
    final.parent.mkdir(mode=0o700,exist_ok=True)
    with TemporaryDirectory(dir=final.parent) as tmp:
        stage = Path(tmp)/'backup'
        stage.mkdir(mode=0o700)
        manifest = {}
        for path in sources:
            output = stage/path.name
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as source, closing(sqlite3.connect(output)) as target:
                source.backup(target)
                if target.execute('PRAGMA quick_check').fetchone() != ('ok',):
                    raise ValueError('Opening backup integrity failed')
            with output.open('rb') as contents:
                manifest[path.name] = hashlib.file_digest(contents,'sha256').hexdigest()
                os.fsync(contents.fileno())
        opening_compare._save(stage/'sha256.json',manifest)
        stage.rename(final)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('membership','collect','issue','recover','settle','verify','archive'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--protocol',required=True,type=Path)
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    try:
        protocol = load(args.protocol,args.pin)
        now = datetime.now(rule.LOCAL)
        if args.mode == 'verify':
            print(json.dumps(dict(protocol=args.pin,session_count=len(protocol['sessions']),input='08:58:59',effective='08:59:00')))
            return 0
        if args.mode == 'membership':
            membership.fetch(root/'daily-membership',protocol['sessions'])
        elif args.mode == 'issue':
            observed = issue(protocol,args.pin,root)
            return int(observed is None or observed['observed_ns'] >= observed['cutoff_ns'])
        elif args.mode == 'settle':
            return int(not settle(protocol,args.pin,root,now))
        elif args.mode == 'archive':
            return int(str(now.date()) in protocol['sessions'] and not archive_day(root,now))
        elif str(now.date()) in protocol['sessions']:
            days = tuple(date.fromisoformat(d) for d in protocol['sessions'])
            if shutil.disk_usage(root).free < 4*1024**3:
                return 1
            roster = roster_for(root,protocol,now.date(),as_of=now)
            return opening_compare.acquire_future(args.mode,root,days,sorted(roster['tickers']) if roster else protocol['tickers'],now)
        return 0
    except Exception as exc:
        print('paper_opening_'+args.mode+'_'+type(exc).__name__,flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
