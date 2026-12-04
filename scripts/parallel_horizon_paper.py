"""Operate V2 alongside the frozen VM V1 and publish aggregate-only comparisons."""

import argparse
from datetime import date, datetime, timedelta
from importlib.metadata import version
import csv
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import requests

from scripts import opening_delivery, operate_opening_horizons as v1, operate_opening_horizons_v2 as v2
from scripts.operate_horizon_weight_paper import collect as collect_actions
from scripts.prepare_paper_operations import timer
from scripts.publish_paper_site import publish
from scripts.research_opening_book import bar_receipts
from twquant.horizon_next.operations import locked
from twquant.horizon_next.receipts import digest, encoded, immutable_write
from twquant.horizon_paper import LOCAL, TARGETS, cutoff_ns, schedules, summaries
from twquant.horizon_production import MONTH_CODES, import_night
from twquant.horizon_weight_paper import matched_summary, preview, snapshot
from twquant.opening_compare import _save
from twquant.opening_gap import _sha


API = 'https://api.fugle.tw/marketdata/v1.0/futopt'
PREFIX = 'twquant-horizon-v2-'
HISTORY = 'warmup-history.parquet'
CSV_FIELDS = ('交易日期','契約','到期月份(週別)','交易時段','開盤價','最高價','最低價','收盤價','成交量')


def inputs(formal, date_limit):
    return {date.fromisoformat(day) for day in {*formal['anchors'], *(target for row in formal['targets'].values()
                   for target in row.values())} if day <= date_limit}


def stage(root, reference, portable, start, now):
    """Freeze portable candidate coefficients against VM V1's calendar and price inputs."""
    policy = json.loads(portable.read_bytes())
    formal_pin = _sha(reference/'protocol.json')
    base = v1.load_protocol(reference, formal_pin)
    history = reference/HISTORY
    if (root.exists() or start <= now.date().isoformat() or start not in base['anchors']
            or policy['code_sha256'] != v2.fingerprint() or policy['task'] != v2.TASK
            or _sha(reference/'models.joblib') != base['model_sha256']):
        raise ValueError('Expected a verified portable V2 and a new prospective runtime')
    calendar = base['market_calendar']
    first = calendar.index(start)
    anchors = calendar[first:first+126]
    if len(anchors) != 126:
        raise ValueError('Expected 126 scheduled V2 anchors')
    frozen = now.isoformat()
    updated = dict(base, anchors=anchors, targets=schedules(calendar, anchors), frozen_at=frozen)
    root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=root.parent) as folder:
        staged = Path(folder)/'runtime'
        base_dir = staged/'baseline'
        base_dir.mkdir(mode=0o700, parents=True)
        (base_dir/'models.joblib').symlink_to(reference.resolve()/'models.joblib')
        immutable_write(base_dir/'protocol.json', encoded(updated))
        policy.update(frozen_at=frozen, base_sha256=_sha(base_dir/'protocol.json'),
                      warmup_sha256=_sha(history), sklearn=version('scikit-learn'),
                      reference_pin=formal_pin, parallel_code_sha256=_sha(__file__))
        immutable_write(staged/'protocol.json', encoded(policy))
        load(staged, reference)
        staged.rename(root)
    return dict(state='frozen', start=start, last=anchors[-1], common_anchors=len(set(anchors)&set(base['anchors'])))


def load(root, reference):
    pin = _sha(root/'protocol.json')
    policy, formal = v2.load(root, pin)
    fresh_base = v1.load_protocol(reference, policy['reference_pin'])
    if (policy['parallel_code_sha256'] != _sha(__file__) or _sha(reference/HISTORY) != policy['warmup_sha256']
            or formal['choices'] != fresh_base['choices']):
        raise ValueError('Parallel V2 code or common inputs differ from the pinned version')
    return pin, policy, formal, fresh_base


def _copy_day(source, target, pattern):
    for path in sorted(source.glob(pattern)):
        if path.is_file():
            immutable_write(target/path.name, path.read_bytes())


def sync_sources(root, reference, day):
    _copy_day(reference/'membership'/day, root/'membership'/day, '[a-f0-9]'*64+'.json')
    for source in (reference.parent/'factor-research', reference.parents[1]/'twquant-horizon-weight-paper'/'runtime'/'factors'):
        _copy_day(source/day, root/'factors'/day, 'ex_rights-*.json')


def sync_market(root, reference, dates, today):
    for session in sorted(dates):
        path = reference/'market'/f'{session:%Y%m%d}.json'
        out = root/'market'/path.name
        if path.is_file() and not out.exists():
            immutable_write(out, path.read_bytes())
        elif not out.exists() and session == today:
            v1.fetch_bars(root/'market', session)


def _fugle(path, params, key):
    with requests.get(API+path, params=params, headers={'X-API-KEY':key}, allow_redirects=False,
                      timeout=(3,5), stream=True) as response:
        if response.status_code in (401,403):
            return None, None, 'provider_access_denied'
        if response.status_code != 200:
            return None, None, 'quote_unavailable'
        raw = bytearray()
        for block in response.iter_content(16384):
            raw.extend(block)
            if len(raw) > 500_000:
                return None, None, 'oversized_response'
    return bytes(raw), datetime.now(LOCAL), 'received'


def _daily_csv(raw, session, contract, expiry):
    message = json.loads(raw)
    if (message['symbol'] != contract or message['exchange'] != 'TAIFEX'
            or message['timeframe'] != 'D' or len(message['data']) != 1):
        raise ValueError('Unexpected regular TX daily response')
    row, = message['data']
    if row['date'][:10] != str(session) or row.get('contractMonth', expiry).replace('/','') != expiry:
        raise ValueError('Unexpected regular TX daily date or expiry')
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(CSV_FIELDS)
    writer.writerow([session.strftime('%Y/%m/%d'),'TX',expiry,'一般',
                     *(row[name] for name in ('open','high','low','close','volume'))])
    return buffer.getvalue().encode()


def collect_night(root, session, now):
    if not 15 <= now.hour < 20 or now >= snapshot(str(session)):
        return {'night':'outside_snapshot'}
    key_path = Path(os.environ.get('CREDENTIALS_DIRECTORY', '/run/credentials/unavailable'))/'fugle'
    if not key_path.is_file():
        return {'night':'credential_unavailable'}
    key = key_path.read_text().strip()
    next_month = (session.replace(day=28) + timedelta(days=4)).replace(day=1)
    status = 'quote_unavailable'
    for month in (session, next_month):
        contract = f'TXF{MONTH_CODES[month.month-1]}{month.year % 10}'
        folder = root/'provider-receipts'/str(session)/contract
        day_file = folder/'regular.json'
        day_receipt = folder/'regular-receipt.json'
        if not day_receipt.is_file():
            regular, stamp, status = _fugle('/historical/candles/'+contract,
                 {'from':str(session),'to':str(session),'session':'regular','timeframe':'D'},key)
            if not regular:
                if status == 'provider_access_denied':
                    return {'night':status}
                continue
            regular_csv = _daily_csv(regular, session, contract, month.strftime('%Y%m'))
            immutable_write(day_file, regular)
            immutable_write(folder/'regular.csv', regular_csv)
            immutable_write(day_receipt, encoded({'sha256':digest(regular_csv),'received_at':stamp.isoformat(),'file':'regular.csv'}))
        raw, received, status = _fugle('/intraday/candles/'+contract, {'session':'afterhours','timeframe':'1'},key)
        if not raw:
            if status == 'provider_access_denied':
                return {'night':status}
            continue
        if received >= snapshot(str(session)):
            return {'night':'late_receipt'}
        if not json.loads(raw).get('data'):
            continue
        fingerprint = digest(raw)
        night_file = f'{fingerprint}.json'
        immutable_write(folder/night_file, raw)
        bundle = folder/(fingerprint+'-'+str(int(received.timestamp()*1_000_000))+'-bundle.json')
        immutable_write(bundle, encoded(dict(day=str(session), regular=json.loads(day_receipt.read_bytes()),
            night=dict(file=night_file,sha256=fingerprint,received_at=received.isoformat()))))
        import_night(root/'night-receipts', bundle)
        return {'night':'received'}
    return {'night':status}


def _timely(batch, day):
    return bool(batch and batch['observed_ns'] < cutoff_ns(day))


def strategy_rows(strategy, targets, batches, market, rosters, now, *, reference=None):
    result = summaries(targets, batches, market, now, rosters=rosters)
    for row in result:
        day, horizon = row['date'], row['target']
        batch, control = batches.get(day), (reference or {}).get(day)
        calls = None
        changes = None
        night_input = None
        if _timely(batch, day):
            calls = {ticker:p[horizon] >= batch['thresholds'][horizon] for ticker,p in batch['rows'].items()}
            if strategy == 'v2' and horizon == '1':
                state = batch.get('details',{}).get('night',{}).get('state')
                night_input = state if state in ('beta','opening') else 'price_only'
            if (_timely(control, day) and set(control['rows']) == set(calls)
                    and control['roster_sha256'] == batch['roster_sha256']):
                changes = sum(value != (control['rows'][s][horizon] >= control['thresholds'][horizon]) for s,value in calls.items())
        row.update(strategy=strategy, predicted_up=sum(calls.values()) if calls is not None else None,
                   changed_calls=changes, night_input=night_input)
    return result


def dual_report(root, reference, formal, legacy, pin, v1_pin, now):
    day = now.date().isoformat()
    dates = sorted(inputs(formal, day) | inputs(legacy, day))
    market = {}
    for source in (reference, root):
        bars, receipts = bar_receipts(source/'market', dates)
        market.update({str(d):v for d,v in bars.items() if datetime.fromisoformat(receipts[d]['received_at']) <= now})
    rosters, batches = {}, {}
    for label, bundle, directory, identity in (('v1',legacy,reference,v1_pin),('v2',formal,root,pin)):
        rosters[label], batches[label] = {}, {}
        for anchor in (x for x in bundle['anchors'] if x <= day):
            verified = v2.roster(directory,bundle,anchor)
            record = opening_delivery.read_day(directory/'deliveries.sqlite',identity,anchor)
            names = verified['tickers'] if verified else []
            rosters[label][anchor] = names
            if (record and verified and record['roster_sha256'] == verified['receipt_sha256']
                    and set(record['rows']) == set(names) and record['maturities'] == bundle['targets'][anchor]):
                batches[label][anchor] = record
    public = strategy_rows('v1',legacy['targets'],batches['v1'],market,rosters['v1'],now)
    public += strategy_rows('v2',formal['targets'],batches['v2'],market,rosters['v2'],now,reference=batches['v1'])
    shared = {d:targets for d,targets in formal['targets'].items()
              if d <= day and targets == legacy['targets'].get(d)}
    names = {d:rosters['v2'][d] or rosters['v1'][d] for d in shared}
    aligned = {label:{d:batch for d,batch in branch.items() if d in names and set(batch['rows'])==set(names[d])}
               for label,branch in batches.items()}
    counts = matched_summary(shared, dict(candidate=aligned['v2'],reference=aligned['v1']), market, names, now)
    return sorted(public,key=lambda r:(r['date'],int(r['target']),r['strategy'])),counts


def units(root, reference, app, python, formal, legacy):
    if not all(re.fullmatch(r'/[A-Za-z0-9._/-]+',str(path)) for path in (root,reference,app,python)):
        raise ValueError('Expected trusted absolute systemd paths')
    trading = formal['anchors']
    due = sorted(str(d) for d in inputs(formal, '9999-12-31'))
    sharing = sorted(set(due)|{str(d) for d in inputs(legacy, '9999-12-31')})
    work = [('roster',trading,('08:36:00','08:48:00'),45,''),
            ('cash',trading,('19:44:00','19:47:00'),28,''),
            ('night',trading,('19:47:30','19:49:10'),31,'LoadCredential=fugle:/opt/twquant-opening-paper-v2/credentials/fugle\n'),
            ('forecast',trading,('19:53:00','19:57:00'),112,''),
            ('settle',due,('16:19:00','18:39:00','20:11:00'),160,''),
            ('publish',sharing,('16:42:00','18:56:00','20:29:00'),220,
             'LoadCredential=site:/opt/twquant-opening-paper-v2/credentials/site\n')]
    result = {}
    for name, dates, clocks, limit, credentials in work:
        unit = PREFIX+name
        result[unit+'.timer'] = timer('parallel '+name,dates,clocks)
        result[unit+'.service'] = f'''[Unit]
Description=0050 parallel V2 {name}
After=network-online.target time-sync.target

[Service]
Type=oneshot
User=twquant-pilot
UMask=0077
WorkingDirectory={app}
Environment=PYTHONPATH={app}:{app}/src
Environment=PYTHONDONTWRITEBYTECODE=1
Environment=OPENBLAS_NUM_THREADS=1
Environment=OMP_NUM_THREADS=1
Environment=LOKY_MAX_CPU_COUNT=1
Nice=8
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
ReadWritePaths={root}
{credentials}ExecStart={python} -m scripts.parallel_horizon_paper --root {root} --reference {reference} {name}
TimeoutStartSec={limit}
'''
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    commands=parser.add_subparsers(dest='action',required=True)
    setup=commands.add_parser('stage')
    setup.add_argument('--portable',type=Path,required=True)
    setup.add_argument('--start',required=True)
    export=commands.add_parser('units')
    for key in ('app','python','out'):
        export.add_argument('--'+key,type=Path,required=True)
    for action in ('check','roster','cash','night','forecast','settle','publish'):
        commands.add_parser(action)
    args=parser.parse_args()
    os.umask(0o077)
    now=datetime.now(LOCAL)
    day=now.date().isoformat()
    root, reference=args.root,args.reference
    try:
        if args.action=='stage':
            result=stage(root,reference,args.portable,args.start,now)
        else:
            pin,policy,formal,legacy=load(root,reference)
            action=args.action
            if action=='units':
                files=units(root,reference,args.app,args.python,formal,legacy)
                for name,text in files.items():
                    immutable_write(args.out/name,text.encode())
                result=dict(unit_files=len(files))
            elif action=='check':
                result=dict(state='verified',first_anchor=formal['anchors'][0],last_anchor=formal['anchors'][-1])
            elif action=='night':
                result=collect_night(root,now.date(),now) if day in formal['anchors'] else {'night':'off_calendar'}
            elif action in ('roster','cash','forecast'):
                if day not in formal['targets']:
                    raise ValueError('Expected a declared V2 session')
                sync_sources(root,reference,day)
                if action=='roster':
                    if v2.roster(root,formal,day) is None:
                        v1.membership.fetch(root/'membership',formal['market_calendar'])
                    if v2.roster(root,formal,day) is None:
                        raise ValueError('Verified V2 roster is unavailable')
                    result={'roster':'verified'}
                elif action=='cash':
                    _, received=preview((root/'factors',),day)
                    result={'cash':'shared'} if received is not None else collect_actions(root,formal,now)
                else:
                    sync_market(root,reference,inputs(formal,day),now.date())
                    batch=v2.issue(root,policy,formal,pin,day,reference/HISTORY)
                    result=dict(timely=_timely(batch,day),slots=sum(map(len,batch['rows'].values())),
                                night=batch['details']['night']['state'])
            elif action=='settle':
                with locked(root):
                    sync_market(root,reference,inputs(formal,day),now.date())
                    aggregate,report=dual_report(root,reference,formal,legacy,pin,policy['reference_pin'],now)
                    _save(root/'evaluation.json',dict(evidence='paper_delivery',**report))
                    _save(root/'results.json',dict(evidence='paper_delivery',results=[r for r in aggregate if r['strategy']=='v2']))
                result=dict(state='settled',rows=len(aggregate))
            else:
                credential=Path(os.environ['CREDENTIALS_DIRECTORY'])/'site'
                config=json.loads(credential.read_bytes())
                rows,_=dual_report(root,reference,formal,legacy,pin,policy['reference_pin'],now)
                pushed=publish(rows,config['key'],service_token=config['service_token'],version=3)
                result=dict(state='published',updated=pushed,aggregate_rows=len(rows))
    except (ValueError, OSError, TypeError, KeyError, requests.RequestException) as error:
        print(json.dumps(dict(state='unavailable',reason=type(error).__name__,http_status=getattr(error,'code',None))))
        return 1
    print(json.dumps(result))
    return int(result.get('timely') is False)


if __name__=='__main__':
    raise SystemExit(main())
