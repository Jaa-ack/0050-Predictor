"""Operate the sole pre-open forecast and publish its direction-only scorecard."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path

import requests

from scripts import operate_top3_paper as top
from scripts.publish_paper_site import publish
from twquant.horizon_paper import LOCAL, SETTLEMENT, is_price
from twquant.opening_compare import _save

STRATEGY = 'v3'  # Retain the existing private receipt namespace.
MODELS = ('v3_t1_0830_portable.json', 'v3_v7_0830_portable.json.gz')
PREFIX = 'twquant-preopen-'
PUBLIC_RESULTS = 'preopen-public-results.json'


def project_anchor(calendar, anchor, targets, roster, batch, transfer_policy, market, now):
    """Project only directions and outcomes from the acknowledged receipt."""
    names = sorted(roster['tickers']) if roster is not None else []
    if batch and (roster is None or batch['strategy'] != STRATEGY
                  or batch['roster_sha256'] != roster['receipt_sha256']
                  or batch['maturities'] != targets or set(batch['rows']) != set(names)):
        raise ValueError('The delivery does not match the declared roster and maturities')
    timely = top._timely_for(batch, STRATEGY, anchor, calendar)
    issued = (datetime.fromtimestamp(batch['observed_ns'] / 1e9, timezone.utc)
              .isoformat(timespec='milliseconds').replace('+00:00', 'Z')) if batch else None
    thresholds = batch['thresholds'] if timely else {}
    constituent_rows = batch['rows'] if timely else {}
    transfer_rows = {}
    if timely and batch['details'].get('transfer_pin') == transfer_policy['pin']:
        transfer_rows = batch['details']['transfer_rows']
        if not set(transfer_rows) <= set(top.TRANSFER_SYMBOLS):
            raise ValueError('Unexpected transfer target in delivery')

    initial = market.get(anchor, {})
    output = []
    for horizon in top.TARGETS:
        target = targets[horizon]
        matured = now >= datetime.combine(date.fromisoformat(target), SETTLEMENT, LOCAL)
        final = market.get(target, {}) if matured else {}

        def directions(symbols, forecasts):
            cells = []
            for symbol in symbols:
                close = initial.get(symbol, (None, None))[1]
                opening = final.get(symbol, (None, None))[0]
                actual = opening > close if is_price(opening) and is_price(close) else None
                forecast = forecasts.get(symbol)
                prediction = forecast[horizon] >= thresholds[horizon] if forecast is not None else None
                cells.append([symbol, prediction, actual])
            return cells

        constituents = directions(names, constituent_rows)
        transfers = directions(top.TRANSFER_SYMBOLS, transfer_rows)
        complete = (len(constituents) == 50 and all(pred is not None and actual is not None
                    for _, pred, actual in constituents + transfers))
        if batch is None:
            state = 'missing_report'
        elif not timely:
            state = 'late'
        elif not matured:
            state = 'pending'
        else:
            state = 'settled' if complete else 'incomplete'
        output.append(dict(date=anchor, target=horizon, target_date=target, matured=matured,
                           state=state, issued_at=issued, constituents=constituents, transfers=transfers))
    return output


def collect_and_settle(root: Path, reference: Path, pin: str, protocol: dict, transfer_policy: dict):
    now = datetime.now(LOCAL)
    today = now.date().isoformat()
    dates = top._due_dates(protocol, today)
    if today >= transfer_policy['first'] and now.date() in dates and now.time() >= SETTLEMENT:
        try:
            top.transfer.acquire_index(top.transfer.index_path(root / 'transfer', now.date()),
                                       now.date(), require_session=True)
        except (OSError, ValueError, KeyError, requests.RequestException):
            pass  # Keep the answer pending and retry on the next settlement timer.
    with top.locked(root):
        top._sync_shared_membership_and_bars(root, reference, dates, now.date())
        now = datetime.now(LOCAL)
        market = {}
        for source in (reference, root):
            bars, receipts = top.bar_receipts(source / 'market', dates)
            market.update({str(d): m for d, m in bars.items()
                           if datetime.fromisoformat(receipts[d]['received_at']) <= now})
        for d in dates:
            path = top.transfer.index_path(root / 'transfer', d)
            if path.is_file():
                values, _ = top.transfer.read_index(path, now, day=d)
                if d in values:
                    market.setdefault(str(d), {})[top.MARKET_INDEX] = (values[d][0], values[d][3])
        calendar = protocol['market_calendar']
        results = []
        for anchor in protocol['anchors']:
            if anchor > today:
                break
            batch = top.opening_delivery.read_day(root / 'deliveries.sqlite',
                                                  top.strategy_ledger_key(pin, STRATEGY), anchor,
                                                  payload_protocol=pin)
            upcoming = top._next_session(calendar, anchor)
            if batch is None and (upcoming is None or now < top.cutoff_0830_dt(upcoming)):
                continue
            roster = top.v2_ops.roster(root, protocol, anchor) or top.v2_ops.roster(reference, protocol, anchor)
            results.extend(project_anchor(calendar, anchor, protocol['targets'][anchor],
                                          roster, batch, transfer_policy, market, now))
        _save(root / PUBLIC_RESULTS, dict(evidence='paper_delivery', results=results))
    return dict(rows=len(results))


def units(root, reference, app, python, credential, protocol):
    archive = top.generate_units(root, reference, app, python, credential, protocol)
    operations = ('night-close', 'preopen', 'v3-forecast', 'aux', 'settle', 'publish')
    result = {}
    for operation in operations:
        label = 'forecast' if operation == 'v3-forecast' else operation
        for suffix in ('service', 'timer'):
            body = archive[top.PREFIX + operation + '.' + suffix]
            if suffix == 'service':
                body = body.replace('scripts.operate_top3_paper', 'scripts.operate_preopen_paper')
                body = body.replace('forecast --strategy v3', 'forecast')
            body = '\n'.join('Description=0050 pre-open ' + label if line.startswith('Description=')
                             else line for line in body.split('\n'))
            result[PREFIX + label + '.' + suffix] = body
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'reference'):
        parser.add_argument('--'+name, type=Path, required=True)
    commands = parser.add_subparsers(dest='operation', required=True)
    for name in ('check', 'forecast', 'collect-aux', 'collect-preopen', 'collect-night-close', 'settle', 'publish'):
        commands.add_parser(name)
    unit_args = commands.add_parser('units')
    for name in ('app', 'python', 'credential', 'out'):
        unit_args.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    root, reference = args.root, args.reference
    try:
        action = args.operation
        if action == 'publish':
            cred = Path(os.environ['CREDENTIALS_DIRECTORY']) / 'site'
            key = json.loads(cred.read_bytes())['key']
            data = json.loads((root / PUBLIC_RESULTS).read_bytes())
            if data['evidence'] != 'paper_delivery':
                raise ValueError('Unexpected scorecard evidence')
            result = dict(updated=publish(data['results'], key, version=5))
        else:
            pin, protocol, _ = top.load_protocol(root, reference, model_names=MODELS)
            transfer = top.load_transfers(root,pin,protocol)
            if transfer is None:
                raise ValueError('The pre-open transfer protocol is required')
            now = datetime.now(LOCAL)
            if action == 'check':
                result = dict(state='verified', anchors=len(protocol['anchors']), models=len(MODELS))
            elif action == 'units':
                files = units(root, reference, args.app, args.python, args.credential, protocol)
                for name, body in files.items():
                    top.immutable_write(args.out / name, body.encode())
                result = dict(unit_files=len(files))
            elif action == 'settle':
                result = collect_and_settle(root, reference, pin, protocol, transfer)
            elif action == 'collect-night-close':
                result = top.collect_night_close(root, protocol, now)
            elif action == 'collect-preopen':
                result = top.collect_preopen(root, reference, protocol, now)
            elif action == 'collect-aux':
                result = top.collect_aux(root, reference, protocol, now)
            else:
                anchor = top._prev_session(protocol['market_calendar'], now.date().isoformat())
                if anchor is None or anchor not in protocol['targets']:
                    result = dict(state='off_calendar')
                else:
                    top._sync_shared_membership_and_bars(root, reference, {date.fromisoformat(anchor)}, now.date())
                    batch = top.issue_strategy(STRATEGY, root, reference, protocol, pin, anchor)
                    result = dict(anchor=anchor, timely=top._timely_for(batch, STRATEGY, anchor, protocol['market_calendar']),
                                  slots=sum(map(len, batch['rows'].values())),
                                  transfer_slots=sum(map(len, batch['details'].get('transfer_rows',{}).values())))
        print(json.dumps(result, ensure_ascii=False))
        return int(result.get('timely') is False)
    except Exception as error:
        print(json.dumps(dict(state='unavailable', reason=type(error).__name__,
                              http_status=getattr(error, 'code', None))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
