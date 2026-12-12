"""Freeze, issue, and settle the private 20:00 opening-direction forecasts."""
import argparse
from contextlib import closing
from datetime import date, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from scripts import opening_delivery, opening_membership as membership
from scripts.opening_forward import fetch_bars
from scripts.prepare_paper_operations import timer
from scripts.research_opening_book import bar_receipts
from scripts.research_opening_horizons import PRICE_FIELDS
from twquant.features import build_features, observed_market_sessions, _timestamps
from twquant.horizon_paper import LOCAL, audit, cutoff_ns, make_predictions, schedules, summaries
from twquant.opening_gap import _sha
from twquant.opening_horizons import GROUPS, HORIZONS
from twquant.opening_compare import _save
from twquant.universe import TRAINING_TICKERS


TASK = '2000_future_open_above_anchor_close_v1'


def verified_sessions(paths):
    dates = set()
    years = set()
    for path in paths:
        snapshot = json.loads(path.read_bytes())
        source, payload = snapshot['source'], snapshot['data']
        year = int(payload['queryYear'])
        if (year in years or payload['stat'].casefold() != 'ok' or payload['fields'] != ['日期','名稱','說明']
                or source != f'https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule?date={year}0101&response=json'
                or int(payload['total']) != len(payload['data'])):
            raise ValueError('Expected one complete official holiday calendar per year')
        years.add(year)
        closed = {date.fromisoformat(day) for day, name, _ in payload['data']
                  if '開始交易日' not in name and '最後交易日' not in name}
        first = date(year,1,1)
        for offset in range((date(year+1,1,1)-first).days):
            day = first + timedelta(days=offset)
            if day.weekday() < 5 and day not in closed:
                dates.add(day.isoformat())
    if not years or sorted(years) != list(range(min(years),max(years)+1)):
        raise ValueError('Calendar years must be consecutive')
    return sorted(dates)


def freeze(root, research, calendars, start, now):
    if date.fromisoformat(start) <= now.astimezone(LOCAL).date() or root.exists():
        raise ValueError('Use a future start date and a new private protocol directory')
    report = json.loads((research/'report.json').read_bytes())
    model_file = research/'models.joblib'
    if (report['evidence_kind'] != 'historical_reconstruction' or report['horizons'] != list(HORIZONS)
            or tuple(report['training_tickers']) != TRAINING_TICKERS
            or report['label'] != 'future_raw_open_over_anchor_raw_close'
            or _sha(model_file) != report['artifacts']['models.joblib']):
        raise ValueError('Backtest and frozen model integrity check failed')
    sessions = verified_sessions(calendars)
    first = sessions.index(start)
    anchors = sessions[first:first+126]
    if first == 0 or len(anchors) != 126:
        raise ValueError('Expected a preceding session and 126 prospective anchors')
    schedule = schedules(sessions, anchors)
    choices = {}
    for h in HORIZONS:
        fold = report['by_horizon'][str(h)]['folds'][-1]
        choice = fold['dual_recall'] if h == 1 else dict(model=fold['model'], threshold=.5)
        choices[str(h)] = {k:choice[k] for k in ('model','threshold')}
    protocol = dict(task=TASK, trained_on=list(TRAINING_TICKERS), frozen_at=now.isoformat(),
                    market_calendar=sessions, anchors=anchors, targets=schedule, choices=choices,
                    model_sha256=_sha(model_file), research_sha256=_sha(research/'report.json'))
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        bundle = Path(tmp)/'bundle'
        bundle.mkdir(mode=0o700)
        shutil.copyfile(model_file,bundle/'models.joblib')
        (bundle/'protocol.json').write_text(json.dumps(protocol, indent=2))
        bundle.rename(root)
    return protocol


def load_protocol(root, pin):
    path = root/'protocol.json'
    protocol = json.loads(path.read_bytes())
    if (_sha(path) != pin or protocol['task'] != TASK or tuple(protocol['trained_on']) != TRAINING_TICKERS
            or protocol['targets'] != schedules(protocol['market_calendar'],protocol['anchors'])
            or set(protocol['choices']) != {str(h) for h in HORIZONS}):
        raise ValueError('Unexpected version or prospective calendar')
    return protocol


def observed_bars(path, symbols, as_of):
    """Read a previously captured official bar, subject to its actual arrival."""
    doc = json.loads(path.read_bytes())
    day = datetime.strptime(path.stem,'%Y%m%d').date()
    receipt = pd.Timestamp(doc['received_at'])
    if (doc['url'] != 'https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date='+path.stem+'&type=ALLBUT0999&response=json'
            or receipt.tzinfo is None or doc['data']['date'] != path.stem or doc['data']['stat'] != 'OK'):
        raise ValueError('Unexpected TWSE daily bar identity')
    if receipt > as_of:
        return []
    required = {'ticker':'證券代號','open':'開盤價','high':'最高價','low':'最低價','close':'收盤價','volume':'成交股數'}
    table, = [t for t in doc['data']['tables'] if set(required.values()) <= set(t.get('fields',()))]
    entries = pd.DataFrame(table['data'],columns=table['fields']).rename(
        columns={value:key for key,value in required.items()})[list(required)]
    entries = entries.loc[entries.ticker.isin(symbols)].copy()
    numerics = ['open','high','low','close','volume']
    for name in numerics:
        entries[name] = pd.to_numeric(entries[name].str.replace(',','',regex=False),errors='coerce')
    entries = entries.loc[entries[numerics].gt(0).all(axis=1)]
    # Only observations received by the current snapshot enter the trailing
    # history. Assign completed earlier bars to their exchange session.
    available = receipt if str(day) == str(as_of.date()) else pd.Timestamp(day,tz=LOCAL) + pd.Timedelta(hours=13,minutes=30)
    return entries.assign(date=pd.Timestamp(day),adj_close=entries.close,
                          available_at=available).to_dict('records')


def apply_observed_features(rows, path, day, as_of):
    external = [column for group, columns in GROUPS.items() if group != 'price' for column in columns]
    result = rows.reindex(columns=['ticker',*GROUPS['price'],*external]).copy()
    if path is None:
        return result
    events = pd.read_csv(path,dtype={'ticker':str,'date':str})
    events = events.loc[events.date.eq(day)].copy()
    events['published_at'] = _timestamps(events.published_at,'published_at')
    events['received_at'] = _timestamps(events.received_at,'received_at')
    events['value'] = pd.to_numeric(events.value,errors='raise')
    if (not events.feature.isin(external).all() or not np.isfinite(events.value).all()
            or events.published_at.gt(events.received_at).any()
            or events.duplicated(['ticker','feature','received_at']).any()):
        raise ValueError('Invalid observed features or timing')
    visible = events.loc[events.received_at.le(as_of)].sort_values('received_at')
    for name, observations in visible.groupby('feature'):
        available = observations.drop_duplicates('ticker',keep='last').set_index('ticker').value
        result[name] = result.ticker.map(available)
        if '*' in available and name in (*GROUPS['us'],*GROUPS['night'],*GROUPS['fx']):
            result[name] = result[name].fillna(available['*'])
    return result


def forecast_frame(history, market_root, symbols, day, as_of, feature_receipts, market_calendar):
    candidates = set((*symbols,*TRAINING_TICKERS,'0050'))
    old = pd.read_parquet(history,columns=[*PRICE_FIELDS,'retrieved_at'],
                          filters=[('ticker','in',sorted(candidates))])
    old['retrieved_at'] = _timestamps(old.retrieved_at,'retrieved_at')
    old = old.loc[old.retrieved_at.le(as_of) & old.date.lt(pd.Timestamp(day)),PRICE_FIELDS].copy()
    rows = [row for source in sorted(market_root.glob('????????.json')) if source.stem <= day.replace('-','')
            for row in observed_bars(source, candidates, as_of)]
    actual = pd.DataFrame(rows,columns=PRICE_FIELDS)
    if not actual.date.eq(pd.Timestamp(day)).any():
        raise ValueError('No actual same-session daily bar has arrived')
    data = pd.concat([old,actual],ignore_index=True).drop_duplicates(['date','ticker'],keep='last')
    data['available_at'] = _timestamps(data.available_at,'available_at')
    data['adj_close'] = data.close
    historical = observed_market_sessions(old)
    tail = pd.DatetimeIndex([value for value in market_calendar if str(historical[-1].date()) < value <= day])
    calendar = historical.append(tail)
    features = build_features(data,mode='postclose',calendar_dates=calendar)
    features['f_return_30'] = features.close.where(features.available_at.le(features.decision_ts) &
                                                   features.volume.gt(0)).groupby(features.ticker).pct_change(30,fill_method=None)
    latest = features.loc[features.date.eq(pd.Timestamp(day)) & features.ticker.isin(symbols)].copy()
    return apply_observed_features(latest,feature_receipts,day,as_of)


def issue(root, protocol, pin, day, history, feature_receipts=None):
    start = opening_delivery.now_ns()
    deadline = cutoff_ns(day)
    if not deadline-900*10**9 <= start < deadline:
        raise ValueError('Prepare the batch in the final 15 minutes before 20:00')
    ledger = root/'deliveries.sqlite'
    with closing(opening_delivery._open(ledger)) as inbox:
        existing = opening_delivery._batch(inbox,pin,day)
    if existing is None:
        as_of = datetime.fromtimestamp(start/10**9,LOCAL)
        prior = protocol['market_calendar'][protocol['market_calendar'].index(day)-1]
        roster = membership.for_session(root/'membership',date.fromisoformat(day),date.fromisoformat(prior),as_of=as_of)
        if roster is None:
            raise ValueError('No verified issuer roster for this session')
        model_file = root/'models.joblib'
        if _sha(model_file) != protocol['model_sha256']:
            raise ValueError('Frozen model fingerprint mismatch')
        frame = forecast_frame(history,root/'market',roster['tickers'],day,as_of,feature_receipts,
                               protocol['market_calendar'])
        rows, thresholds = make_predictions(frame,roster['tickers'],joblib.load(model_file),protocol['choices'])
        sent = opening_delivery.now_ns()
        if sent < start:
            raise ValueError('Publication clock moved backwards')
        batch = dict(protocol=pin,session=day,evidence_kind='private_local_delivery',
                     cutoff_ns=deadline,input_cutoff_ns=start,sent_ns=sent,rows=rows,
                     thresholds=thresholds,maturities=protocol['targets'][day],
                     roster_sha256=roster['receipt_sha256'])
        body = json.dumps(batch,allow_nan=False,separators=(',',':')).encode()
        with closing(opening_delivery._open(ledger)) as inbox, inbox:
            inbox.execute('INSERT OR IGNORE INTO batches VALUES (?,?,?,?)',
                          (pin,day,body,hashlib.sha256(body).hexdigest()))
    return opening_delivery._acknowledge(ledger,pin,day)


def results(root, protocol, pin, now, *, acquire=False, details=None):
    anchors = {d:targets for d, targets in protocol['targets'].items() if d <= now.date().isoformat()}
    needed = sorted({*anchors,*(d for row in anchors.values() for d in row.values() if d <= now.date().isoformat())})
    if acquire:
        for day in needed:
            if day == now.date().isoformat() and now.hour < 16:
                continue
            fetch_bars(root/'market',date.fromisoformat(day))
    actual, _ = bar_receipts(root/'market',[date.fromisoformat(day) for day in needed])
    batches = {day:opening_delivery.read_day(root/'deliveries.sqlite',pin,day) for day in anchors}
    rosters = {}
    for day, batch in batches.items():
        if batch is None:
            prior = protocol['market_calendar'][protocol['market_calendar'].index(day)-1]
            roster = membership.for_session(root/'membership',date.fromisoformat(day),date.fromisoformat(prior))
            if roster:
                rosters[day] = roster['tickers']
    return summaries(anchors,batches,{str(day):bars for day,bars in actual.items()},now,
                     rosters=rosters,details=details)


def host_units(protocol, pin, runtime, workspace, python, history):
    for path in (runtime, workspace, python, history):
        if not re.fullmatch(r'/[A-Za-z0-9._/-]+', str(path)):
            raise ValueError('Systemd requires absolute server paths without spaces')
    if not re.fullmatch(r'[a-f0-9]{64}', pin):
        raise ValueError('Invalid protocol fingerprint')
    due = sorted({*protocol['anchors'], *(date for row in protocol['targets'].values() for date in row.values())})
    units = {}
    base = f'{python} -m scripts.operate_opening_horizons --root {runtime}'
    archive = f'{python} -m scripts.archive_horizon_records --root {runtime}'
    for name, days, times, args, runtime_limit in (
        ('collect-roster', protocol['anchors'], ['08:18:00','08:24:00'], '', 90),
        ('forecast', protocol['anchors'], ['19:55:00','19:58:00'], f' --history {history}', 145),
        ('settle', due, ['16:10:00','18:30:00','20:02:00'], '', 720),
        ('publish', due, ['18:45:00','20:15:00'], '', 480),
        ('archive-records', due, ['20:35:00'], '', 90),
    ):
        unit = 'twquant-horizon-'+name
        secrets = f'EnvironmentFile={runtime}/site-publisher.env\n' if name == 'publish' else ''
        command = archive if name == 'archive-records' else f'{base} {name} --pin {pin}{args}'
        network = 'PrivateNetwork=true\n' if name == 'archive-records' else ''
        units[unit+'.service'] = f'''[Unit]
Description=0050 post-close paper {name}
After=network-online.target time-sync.target
Wants=network-online.target

[Service]
Type=oneshot
User=twquant-pilot
UMask=0077
WorkingDirectory={workspace}
Environment=PYTHONPATH={workspace}:{workspace}/src
Environment=PYTHONDONTWRITEBYTECODE=1
Environment=LOKY_MAX_CPU_COUNT=1
Environment=OPENBLAS_NUM_THREADS=1
Environment=OMP_NUM_THREADS=1
{secrets}NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
{network}ReadWritePaths={runtime}
ExecStart={command}
TimeoutStartSec={runtime_limit}
'''
        units[unit+'.timer'] = timer('post-close '+name,days,times)
    return units


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    modes = parser.add_subparsers(dest='mode',required=True)
    setup = modes.add_parser('freeze')
    setup.add_argument('--research',type=Path,required=True)
    setup.add_argument('--calendars',type=Path,nargs='+',required=True)
    setup.add_argument('--start',required=True)
    unit_export = modes.add_parser('units',help='Generate systemd files without activating them')
    unit_export.add_argument('--pin',required=True)
    for key in ('runtime','workspace','python','history','out'):
        unit_export.add_argument('--'+key,type=Path,required=True)
    for name in ('collect-roster','collect-market','forecast','settle','results','publish'):
        mode = modes.add_parser(name)
        mode.add_argument('--pin',required=True)
        if name == 'forecast':
            mode.add_argument('--history',type=Path,required=True)
            mode.add_argument('--feature-receipts',type=Path)
        elif name == 'collect-market':
            mode.add_argument('--day',type=date.fromisoformat)
    args = parser.parse_args()
    os.umask(0o077)
    now = datetime.now(LOCAL)
    if args.mode == 'freeze':
        protocol = freeze(args.root,args.research,args.calendars,args.start,now)
        print(json.dumps(dict(protocol_sha256=_sha(args.root/'protocol.json'),anchors=protocol['anchors'])))
        return
    protocol = load_protocol(args.root,args.pin)
    if args.mode == 'units':
        entries = host_units(protocol,args.pin,args.runtime,args.workspace,args.python,args.history)
        args.out.mkdir(parents=True,exist_ok=False)
        for name, unit in entries.items():
            (args.out/name).write_text(unit)
        print(json.dumps(dict(unit_files=len(entries))))
        return
    day = now.date().isoformat()
    if args.mode == 'collect-roster':
        if day not in protocol['targets']:
            parser.error('Today is outside the declared forecasting calendar')
        info = membership.fetch(args.root/'membership',protocol['market_calendar'])
        print(json.dumps(dict(effective_date=info['effective_date'],received_at=info['received_at'])))
    elif args.mode == 'collect-market':
        session = args.day or now.date()
        if str(session) not in protocol['market_calendar'] or session > now.date():
            parser.error('Expected a declared non-future session')
        return int(not fetch_bars(args.root/'market',session))
    elif args.mode == 'forecast':
        batch = issue(args.root,protocol,args.pin,day,args.history,args.feature_receipts)
        timely = batch['observed_ns'] < batch['cutoff_ns']
        print(json.dumps(dict(session=day,rows=len(batch['rows'])*len(HORIZONS),timely=timely)))
        return int(not timely)
    else:
        details = {} if args.mode == 'settle' else None
        rows = results(args.root,protocol,args.pin,now,acquire=args.mode=='settle',details=details)
        payload = dict(evidence='paper_delivery',results=rows)
        if args.mode == 'settle':
            _save(args.root/'results.json',payload)
            _save(args.root/'evaluation.json',dict(evidence='paper_delivery',targets=audit(rows,details)))
        if args.mode == 'publish':
            from scripts.publish_paper_site import publish
            changed = publish(rows,os.environ['PAPER_WRITE_KEY'],
                              service_token=os.environ.get('PAPER_SITE_SERVICE_TOKEN'),version=2)
            print(json.dumps(dict(updated=changed)))
        else:
            print(json.dumps(payload))


if __name__ == '__main__':
    raise SystemExit(main())
