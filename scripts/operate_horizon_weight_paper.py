"""Operate the frozen weight candidate alongside the existing official VM ledger."""
import argparse
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import re

import joblib
import requests

from scripts import opening_delivery, opening_membership
from scripts.observe_horizon_factors import archive_response, urls
from scripts.operate_opening_horizons import forecast_frame, load_protocol
from scripts.prepare_paper_operations import timer
from scripts.research_opening_book import bar_receipts
from twquant import horizon_weight_paper as weight
from twquant.horizon_next.operations import deliver, locked, read, recover_committed, source_sha
from twquant.horizon_next.receipts import digest, encoded, immutable_write
from twquant.horizon_paper import LOCAL, cutoff_ns, is_price, make_predictions
from twquant.opening_compare import _save
from twquant.opening_gap import _sha
from twquant.opening_horizons import HORIZONS
from twquant.universe import TRAINING_TICKERS


TASK = 'fixed_weight_paper_2000_v1'
PREFIX = 'twquant-horizon-weight-'


def code_fingerprint():
    return digest(encoded([source_sha(), _sha(__file__), _sha(weight.__file__)]))


def protocol(runtime, reference, pin):
    path = runtime / 'protocol.json'
    body = path.read_bytes()
    if digest(body) != pin:
        raise ValueError('Candidate protocol fingerprint mismatch')
    candidate = json.loads(body)
    formal = load_protocol(reference, candidate['control'])
    first = candidate['anchors'][0]
    frozen = datetime.fromisoformat(candidate['frozen_at'])
    if (candidate['task'] != TASK or candidate['code'] != code_fingerprint()
            or candidate['anchors'] != formal['anchors'] or len(candidate['anchors']) < 126
            or tuple(candidate['trained_on']) != TRAINING_TICKERS or frozen.utcoffset() is None
            or not frozen <= datetime.now(LOCAL) or frozen >= weight.snapshot(first)
            or candidate['sklearn'] != version('scikit-learn')
            or _sha(reference / 'models.joblib') != formal['model_sha256']):
        raise ValueError('Frozen candidate, comparator, calendar or runtime integrity check failed')
    return candidate, formal


def roster(reference, formal, day):
    sessions = formal['market_calendar']
    prior = sessions[sessions.index(day) - 1]
    return opening_membership.for_session(reference / 'membership', date.fromisoformat(day),
                                          date.fromisoformat(prior), as_of=weight.snapshot(day))


def collect(runtime, formal, now):
    day = now.date()
    if str(day) not in formal['targets'] or now >= weight.snapshot(str(day)):
        raise ValueError('Company action collection requires an eligible session before 19:50')
    url = urls(day)['ex_rights']
    response = requests.get(url, timeout=(5, 15), allow_redirects=False)
    received = datetime.now(timezone.utc)
    if response.status_code != 200:
        raise ValueError('Unexpected TWSE action response')
    path = archive_response(runtime / 'factors', 'ex_rights', day, response.url, response.content, received)
    receipt = json.loads(path.read_bytes())
    return dict(rows=receipt['rows'], received_at=receipt['received_at'], eligible=received < weight.snapshot(str(day)))


def generate(runtime, reference, formal, candidate, history, day, verified):
    if _sha(history) != candidate['warmup']:
        raise ValueError('Private price warmup is different from the frozen input')
    prices, receipts = bar_receipts(reference / 'market', [date.fromisoformat(day)])
    receipt = receipts.get(date.fromisoformat(day))
    as_of = weight.snapshot(day)
    if receipt is None or datetime.fromisoformat(receipt['received_at']) >= as_of:
        raise ValueError('No same-session official daily bar before 19:50')
    tickers = sorted(verified['tickers'])
    data = forecast_frame(history, reference / 'market', tickers, day, as_of - timedelta(microseconds=1),
                          None, formal['market_calendar'])
    market = prices[date.fromisoformat(day)]
    closes = {ticker: market[ticker][1] for ticker in tickers if ticker in market}
    events, preview_sha = weight.preview((runtime / 'factors', reference.parent / 'factor-research'), day)
    choices = {**formal['choices'], **{h: dict(model='price_linear', threshold=.5) for h in ('5', '10')}}
    models = joblib.load(reference / 'models.joblib')
    rows, thresholds = make_predictions(data, tickers, models, choices)
    price = weight.price_probability(data.set_index('ticker').reindex(tickers), candidate['price'])
    thresholds['1'] = candidate['price']['threshold']
    for ticker, value in zip(tickers, price, strict=True):
        rows[ticker]['1'] = float(value)
    cash_slots = {}
    for h, parameters in candidate['cash'].items():
        yields = weight.cash_yields(events, day, formal['targets'][day][h], closes)
        probability = weight.cash_probability([rows[ticker][h] for ticker in tickers], tickers, yields, parameters)
        cash_slots[h] = yields
        for ticker, value in zip(tickers, probability, strict=True):
            rows[ticker][h] = float(value)
    evidence = dict(snapshot=as_of.isoformat(), maturities=formal['targets'][day], prices=receipt['sha256'],
                    price_receipt_at=receipt['received_at'],
                    observed_price_rows=sum(is_price(close) for close in closes.values()),
                    preview=preview_sha, cash_yields=cash_slots)
    return rows, thresholds, evidence


def issue(runtime, reference, formal, candidate, pin, history, day):
    start = opening_delivery.now_ns()
    if (day not in formal['targets'] or not cutoff_ns(day) - 600 * 10**9 <= start < cutoff_ns(day)):
        raise ValueError('Paper issuance requires a scheduled day between 19:50 and 20:00')
    with locked(runtime):
        prior = recover_committed(runtime, pin, 'main', day)
        if prior is not None:
            return prior
        verified = roster(reference, formal, day)
        if verified is None:
            raise ValueError('No eligible official issuer roster for this session')
        rows, thresholds, evidence = generate(runtime, reference, formal, candidate, history, day, verified)
        return deliver(runtime, pin, 'main', day, rows, start, verified['receipt_sha256'], evidence,
                       thresholds=thresholds)


def settle(runtime, reference, formal, candidate, pin, now):
    day = now.date().isoformat()
    anchors = {anchor: targets for anchor, targets in formal['targets'].items() if anchor <= day}
    due = {date.fromisoformat(value) for value in {*anchors, *(t for row in anchors.values() for t in row.values())}
           if value <= day}
    prices, receipts = bar_receipts(reference / 'market', sorted(due))
    markets = {str(session): bars for session, bars in prices.items()
               if datetime.fromisoformat(receipts[session]['received_at']) <= now}
    rosters, candidate_batches, reference_batches = {}, {}, {}
    for anchor in anchors:
        verified = roster(reference, formal, anchor)
        rosters[anchor] = verified['tickers'] if verified else []
        candidate_batches[anchor] = read(runtime, pin, 'main', anchor)
        reference_batches[anchor] = opening_delivery.read_day(reference / 'deliveries.sqlite', candidate['control'], anchor)
        for batches in (candidate_batches, reference_batches):
            batch = batches[anchor]
            if batch and (not verified or batch['roster_sha256'] != verified['receipt_sha256']
                          or set(batch['rows']) != set(rosters[anchor])):
                batches[anchor] = None
    results = weight.matched_summary(anchors, dict(candidate=candidate_batches, reference=reference_batches),
                                     markets, rosters, now)
    return dict(evidence='prospective_private_paper', protocol=pin, comparator=candidate['control'],
                as_of=now.isoformat(), **results)


def units(runtime, reference, formal, pin, project, python, history):
    if any(not re.fullmatch(r'/[A-Za-z0-9._/-]+', str(path)) for path in (runtime, reference, project, python, history)):
        raise ValueError('Systemd requires absolute server paths without spaces')
    base = f'{python} -m scripts.operate_horizon_weight_paper --runtime {runtime} --reference {reference} --pin {pin}'
    scheduled = sorted({*formal['anchors'], *(target for row in formal['targets'].values() for target in row.values())})
    entries = {}
    for name, days, clocks, args, limit in (
        ('collect', formal['anchors'], ['19:42:00', '19:46:00'], '', 26),
        ('forecast', formal['anchors'], ['19:51:00', '19:56:00'], f' --history {history}', 235),
        ('settle', scheduled, ['16:25:00', '18:43:00', '20:20:00'], '', 160),
    ):
        network = '' if name == 'collect' else 'PrivateNetwork=true\n'
        service = PREFIX + name
        entries[service + '.timer'] = timer('fixed weight ' + name, days, clocks)
        entries[service + '.service'] = f'''[Unit]
Description=0050 fixed weight paper {name}
After=network-online.target time-sync.target
Wants=network-online.target

[Service]
Type=oneshot
User=twquant-pilot
UMask=0077
WorkingDirectory={project}
Environment=PYTHONPATH={project}:{project}/src
Environment=PYTHONDONTWRITEBYTECODE=1
Environment=LOKY_MAX_CPU_COUNT=1
Environment=OPENBLAS_NUM_THREADS=1
Environment=OMP_NUM_THREADS=1
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
{network}ReadWritePaths={runtime}
ExecStart={base} {name}{args}
TimeoutStartSec={limit}
'''
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--pin', required=True)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('collect')
    commands.add_parser('settle')
    for name in ('check', 'forecast', 'units'):
        sub = commands.add_parser(name)
        sub.add_argument('--history', required=True, type=Path)
        if name == 'units':
            for option in ('project', 'python', 'out'):
                sub.add_argument('--' + option, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        candidate, formal = protocol(args.runtime, args.reference, args.pin)
        now = datetime.now(LOCAL)
        day = now.date().isoformat()
        if args.command == 'units':
            entries = units(args.runtime, args.reference, formal, args.pin, args.project, args.python, args.history)
            for name, content in entries.items():
                immutable_write(args.out / name, content.encode())
            response = dict(unit_files=len(entries))
        elif args.command == 'check':
            if _sha(args.history) != candidate['warmup']:
                raise ValueError('Private price warmup fingerprint mismatch')
            verified = roster(args.reference, formal, day) if day in formal['targets'] else None
            response = dict(state='verified', session=day, roster_count=len(verified['tickers']) if verified else 0,
                            scheduled_days=len(candidate['anchors']), snapshot='19:50', evidence='preflight')
        elif args.command == 'collect':
            response = collect(args.runtime, formal, now)
        elif args.command == 'forecast':
            batch = issue(args.runtime, args.reference, formal, candidate, args.pin, args.history, day)
            response = dict(session=day, slots=len(batch['rows']) * len(HORIZONS),
                            timely=batch['observed_ns'] < batch['cutoff_ns'],
                            action_slots={h: len(v) for h, v in batch['details']['cash_yields'].items()})
            print(json.dumps(response), flush=True)
            return int(not response['timely'])
        else:
            with locked(args.runtime):
                result = settle(args.runtime, args.reference, formal, candidate, args.pin, datetime.now(LOCAL))
                _save(args.runtime / 'evaluation.json', result)
            response = dict(evidence=result['evidence'],
                            horizons={h: {k: v[k] for k in ('expected', 'known', 'timely_days', 'accuracy')}
                                      for h, v in result['candidate'].items()})
    except (ValueError, OSError, requests.RequestException) as error:
        print(json.dumps(dict(state='unavailable', reason=type(error).__name__)), flush=True)
        return 1
    print(json.dumps(response), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
