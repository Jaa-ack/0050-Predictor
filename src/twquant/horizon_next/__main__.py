"""Private 20:00 horizon research, shadow delivery, and audit commands."""

import argparse
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import re
import sys

from .adapters import import_bundle, import_official, poll_fugle
from .operations import (VARIANTS, export_units, extend, freeze, issue, load, read, settle, trusted_root)
from .receipts import ReceiptStore, cutoff, encoded, immutable_write
from ..horizon_paper import LOCAL, cutoff_ns


OFFICIAL_NAME = re.compile(r'(?:flow|ex_rights|company_notices)-[a-f0-9]{32}\.json')


def _paths(parser, *names):
    for name in names:
        parser.add_argument('--'+name, type=Path, required=True)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    _paths(root,'root')
    actions = root.add_subparsers(dest='command',required=True)
    collect = actions.add_parser('collect-features', help='Import archived receipts or perform a bounded public poll')
    collect.add_argument('--official',type=Path,action='append',default=[])
    collect.add_argument('--bundle',type=Path,action='append',default=[])
    collect.add_argument('--fetch-public',action='store_true')
    collect.add_argument('--fugle-contracts',type=Path)
    collect.add_argument('--day',type=date.fromisoformat)
    snapshot = actions.add_parser('snapshot')
    snapshot.add_argument('--day',type=date.fromisoformat,required=True)
    snapshot.add_argument('--evidence',choices=('observed','historical_proxy','synthetic'),default='observed')
    setup = actions.add_parser('freeze')
    _paths(setup,'research','legacy')
    setup.add_argument('--start',required=True)
    setup.add_argument('--calendars',type=Path,nargs='+',required=True)
    extension = actions.add_parser('extend-calendar')
    extension.add_argument('--pin',required=True)
    extension.add_argument('--calendars',type=Path,nargs='+',required=True)
    forecast = actions.add_parser('forecast')
    forecast.add_argument('--pin',required=True)
    forecast.add_argument('--variant',choices=VARIANTS)
    _paths(forecast,'history','market','membership')
    score = actions.add_parser('settle')
    score.add_argument('--pin',required=True)
    _paths(score,'market','membership')
    units = actions.add_parser('units')
    units.add_argument('--pin',required=True)
    _paths(units,'workspace','python','history','market','membership','receipts','out')
    ablate = actions.add_parser('ablate')
    _paths(ablate,'baseline','history','transfer-bars','calendar','official-bars','out')
    ablate.add_argument('--recipe',action='append',required=True)
    ablate.add_argument('--receipt-evidence',choices=('observed','historical_proxy','synthetic'),default='observed')
    ablate.add_argument('--minute',choices=(50,55),type=int,default=50)
    ablate.add_argument('--bootstrap-engine',choices=('numpy','arch'),default='numpy')
    audit = actions.add_parser('audit')
    audit.add_argument('--pin')
    audit.add_argument('--research',type=Path)
    explain = actions.add_parser('explain')
    explain.add_argument('--pin',required=True)
    explain.add_argument('--day',type=date.fromisoformat,required=True)
    explain.add_argument('--ticker',required=True)
    explain.add_argument('--variant',choices=('main','night'),default='main')
    serve = actions.add_parser('serve')
    serve.add_argument('--pin',required=True)
    serve.add_argument('--port',type=int,default=8765)
    return root


def collect(args, now):
    day = args.day or now.date()
    sources = list(args.official)
    if args.fetch_public:
        from scripts.observe_horizon_factors import collect as public_poll

        if day != now.date() or not 13 <= now.hour < 20:
            raise ValueError('Public polling is limited to the current post-close session')
        place = args.root/'public-intake'
        public_poll(place)
        sources.append(place)
    paths = []
    for source in sources:
        if source.is_file():
            paths.append(source)
        elif source.is_dir():
            paths.extend(path for path in (source/str(day)).glob('*.json') if OFFICIAL_NAME.fullmatch(path.name))
        else:
            raise ValueError('Unavailable official receipt path')
    store = ReceiptStore(args.root/'receipts')
    status = {'imported':0, 'invalid':0}
    for path, adapter in [*((p,import_official) for p in paths), *((p,import_bundle) for p in args.bundle)]:
        try:
            adapter(path,store)
        except (ValueError, KeyError, OSError, TypeError):
            status['invalid'] += 1
        else:
            status['imported'] += 1
    if args.fugle_contracts:
        if day != now.date() or not 15 <= now.hour < 20:
            raise ValueError('Futures polling is limited to the current evening window')
        summary = poll_fugle(store,str(day),args.fugle_contracts)
        for name,count in summary.items():
            status[name] += count
    payload = dict(status, day=str(day), issued=now.isoformat(), expected_archives=len(paths)+len(args.bundle))
    immutable_write(args.root/'run-records'/str(day)/(str(now.timestamp())+'-collect.json'),encoded(payload))
    return payload, int(bool(status['invalid']))


def _run(args, now):
    root = args.root
    if args.command == 'collect-features':
        return collect(args,now)
    if args.command == 'snapshot':
        day = str(args.day)
        if args.evidence == 'observed' and now < cutoff(day,55):
            raise ValueError('Both observed windows must have closed')
        pair = ReceiptStore(root/'receipts').pair(day,kind=args.evidence)
        for item in pair:
            immutable_write(root/'snapshots'/day/(item.fingerprint+'.json'),encoded(item.payload()))
        return dict(evidence=args.evidence, day=day, windows=[
            dict(minute=item.minute, sha256=item.fingerprint, events=len(item.events), attempts=len(item.attempts))
            for item in pair]), 0
    if args.command == 'freeze':
        return dict(protocol_sha256=freeze(root,args.start,args.calendars,args.research,args.legacy,now)), 0
    if args.command == 'extend-calendar':
        return dict(calendar_sha256=extend(root,args.pin,args.calendars,now)), 0
    if args.command == 'forecast':
        day = now.date().isoformat()
        variants = ((args.variant,) if args.variant else VARIANTS if now >= cutoff(day,55) else ('main',))
        outcomes = {}
        for variant in variants:
            try:
                batch = issue(root,args.pin,variant,args.history,args.market,args.membership)
            except (ValueError, KeyError, OSError, TypeError) as error:
                outcomes[variant] = dict(state='unavailable', reason=type(error).__name__)
            else:
                timely = batch['observed_ns'] < cutoff_ns(day)
                outcomes[variant] = dict(state='timely' if timely else 'late', rows=200,
                                         latency_ms=(batch['observed_ns']-batch['input_cutoff_ns'])/1e6)
        payload = dict(day=day, variants=outcomes)
        immutable_write(root/'run-records'/day/(str(now.timestamp())+'-forecast.json'),encoded(payload))
        return payload, int(any(status['state'] != 'timely' for status in outcomes.values()))
    if args.command == 'settle':
        report = settle(root,args.pin,args.market,args.membership,now)
        immutable_write(root/'settlements'/(str(now.timestamp())+'.json'),encoded(report))
        return dict(evidence=report['evidence'], acceptance=report['acceptance'],
                    comparisons=sorted(report['comparisons'])), 0
    if args.command == 'units':
        if not trusted_root(args.out).is_relative_to(root):
            raise ValueError('Write generated units under the private run directory')
        data = export_units(root,args.pin,args.workspace,args.python,args.history,args.market,args.membership,args.receipts)
        args.out.mkdir(parents=True,mode=0o700,exist_ok=False)
        for name,body in data.items():
            immutable_write(args.out/name,body.encode())
        return dict(unit_files=len(data)), 0
    if args.command == 'ablate':
        from .research import run

        if args.out.resolve() == root or not trusted_root(args.out).is_relative_to(root):
            raise ValueError('Select a new ablation output below its private run')
        return run(args), 0
    if args.command == 'audit':
        receipts = ReceiptStore(root/'receipts')
        counts = {kind:len(receipts.history(str(now.date()),kind)) for kind in ('observed','historical_proxy','synthetic')}
        result = dict(receipts=counts)
        if args.pin:
            pol = load(root,args.pin)
            result.update(protocol='verified', anchors=len(pol['anchors']), expected_per_anchor=200)
        if args.research:
            from .operations import source_sha
            from ..opening_gap import _sha

            report = json.loads((args.research/'report.json').read_bytes())
            if (report['code_sha256'] != source_sha()
                    or report['forecasts_sha256'] != _sha(args.research/'predictions.parquet')
                    or report['model_sha256'] != _sha(args.research/'models.joblib')):
                raise ValueError('Research integrity check failed')
            passed = report['prefix_audit']['passed']
            result.update(prefix_audit=passed, trial_count=len(report['variants']))
            return result, int(not passed)
        return result,0
    if args.command == 'serve':
        import uvicorn
        from .view import create_app

        load(root,args.pin)
        uvicorn.run(create_app(root,args.pin),host='127.0.0.1',port=args.port,access_log=False)
        return None,0
    batch = read(root,args.pin,args.variant,str(args.day))
    if batch is None:
        return dict(state='missing_report'),1
    details = batch['details']['forecasts'].get(args.ticker)
    return dict(ticker=args.ticker, day=str(args.day), variant=args.variant,
                timely=batch['observed_ns'] < batch['cutoff_ns'], forecasts=details), int(details is None)


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    os.umask(0o077)
    try:
        args.root = trusted_root(args.root)
        result, status = _run(args,datetime.now(timezone.utc).astimezone(LOCAL))
    except (ValueError, KeyError, OSError, TypeError, ImportError) as error:
        print(json.dumps(dict(state='unavailable',reason=type(error).__name__)),file=sys.stderr)
        return 1
    if result is not None:
        print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    return status


if __name__ == '__main__':
    raise SystemExit(main())
