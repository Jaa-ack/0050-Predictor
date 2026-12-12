"""Preserve official TWSE source receipts for isolated 20:00 research."""
import argparse
from datetime import date, datetime, time, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from uuid import uuid4

import requests

from scripts.prepare_paper_operations import timer
from twquant.horizon_paper import LOCAL
from twquant.opening_compare import _save


SNAPSHOT = time(19,55)
FLOW_FIELDS = {'證券代號','外陸資買進股數(不含外資自營商)','外陸資賣出股數(不含外資自營商)',
               '投信買進股數','投信賣出股數'}
ANNOUNCEMENT_FIELDS = {'發言日期','發言時間','公司代號','主旨 ','說明'}


def urls(day):
    return {
        'ex_rights': 'https://openapi.twse.com.tw/v1/exchangeReport/TWT48U_ALL',
        'company_notices': 'https://openapi.twse.com.tw/v1/opendata/t187ap04_L',
        'flow': f'https://www.twse.com.tw/rwd/zh/fund/T86?date={day:%Y%m%d}&selectType=ALLBUT0999&response=json',
    }


def notice_clock(row):
    day = str(row['發言日期']).replace('/','').replace('-','')
    clock = str(row['發言時間']).replace(':','').zfill(6)
    if len(day) == 7 and day.isdecimal():
        day = str(int(day[:3])+1911)+day[3:]
    if len(day) != 8 or len(clock) != 6 or not (day+clock).isascii() or not (day+clock).isdecimal():
        raise ValueError('Unexpected announcement clock')
    return datetime.strptime(day+clock,'%Y%m%d%H%M%S').replace(tzinfo=LOCAL)


def source_metadata(source, day, payload, received):
    if source == 'flow':
        if payload.get('stat') == '很抱歉，沒有符合條件的資料!':
            return 'not_ready', 0, []
        if (payload.get('stat') != 'OK' or payload.get('date') != day.strftime('%Y%m%d')
                or not FLOW_FIELDS <= set(payload.get('fields',())) or not payload.get('data')):
            raise ValueError('Invalid TWSE flow session or fields')
        return 'ready',len(payload['data']),[]
    fields = ({'Date','Code','CashDividend','Exdividend'} if source == 'ex_rights'
              else ANNOUNCEMENT_FIELDS)
    if not isinstance(payload,list) or any(not isinstance(row,dict) or not fields <= set(row) for row in payload):
        raise ValueError('Invalid official event fields')
    publications = []
    if source == 'company_notices':
        for index,item in enumerate(payload):
            try:
                stamp = notice_clock(item)
            except ValueError:
                continue
            if stamp <= received:
                publications.append({'row':index,'published_at':stamp.isoformat()})
    return 'ready',len(payload),publications


def archive_response(root, source, day, url, raw, received):
    if received.utcoffset() is None or received.astimezone(LOCAL).date() != day or url != urls(day)[source]:
        raise ValueError('Invalid receipt session, clock or source URL')
    payload = json.loads(raw)
    state, count, publications = source_metadata(source,day,payload,received)
    cutoff = datetime.combine(day,SNAPSHOT,LOCAL)
    receipt = dict(source=source,session=day.isoformat(),url=url,state=state,rows=count,
                   received_at=received.isoformat(),published_at=None,event_publications=publications,
                   before_snapshot=received < cutoff,raw_sha256=hashlib.sha256(raw).hexdigest(),
                   raw_json=raw.decode('utf-8'))
    folder = root/str(day)
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    path = folder/f'{source}-{uuid4().hex}.json'
    _save(path,receipt)
    return path


def collect(root):
    started = datetime.now(LOCAL)
    day = started.date()
    statuses = {}
    for source,url in urls(day).items():
        try:
            response = requests.get(url,timeout=(5,15),allow_redirects=False)
            received = datetime.now(timezone.utc)
            if response.status_code != 200:
                raise ValueError('Unexpected official response status')
            path = archive_response(root,source,day,response.url,response.content,received)
            document = json.loads(path.read_bytes())
            statuses[source] = {k:document[k] for k in ('state','rows','received_at','before_snapshot')}
            statuses[source]['documented_publications'] = len(document['event_publications'])
        except (ValueError, TypeError, KeyError, AttributeError, requests.RequestException) as error:
            statuses[source] = dict(state='unavailable', reason=type(error).__name__)
    folder = root/str(day)
    folder.mkdir(parents=True,mode=0o700,exist_ok=True)
    _save(folder/f'run-{uuid4().hex}.json',dict(started_at=started.isoformat(),sources=statuses))
    return statuses


def collection_units(root, workspace, python, anchors):
    for path in (root,workspace,python):
        if not re.fullmatch(r'/[A-Za-z0-9._/-]+',str(path)):
            raise ValueError('Expected absolute systemd paths without spaces')
    stem = 'twquant-horizon-factor-research'
    service = f'''[Unit]
Description=0050 official company action and institutional flow receipts
After=network-online.target time-sync.target
Wants=network-online.target

[Service]
Type=oneshot
User=twquant-pilot
UMask=0077
WorkingDirectory={workspace}
Environment=PYTHONPATH={workspace}:{workspace}/src
Environment=PYTHONDONTWRITEBYTECODE=1
Environment=OPENBLAS_NUM_THREADS=1
Environment=OMP_NUM_THREADS=1
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
ReadWritePaths={root}
ExecStart={python} -m scripts.observe_horizon_factors --root {root} collect
TimeoutStartSec=80
'''
    return {stem+'.service':service,
            stem+'.timer':timer('archive official shadow factors',anchors,['18:45:00','19:50:00'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    modes = parser.add_subparsers(dest='mode',required=True)
    modes.add_parser('collect')
    units = modes.add_parser('units')
    units.add_argument('--protocol',type=Path,required=True)
    units.add_argument('--pin',required=True)
    for key in ('workspace','python','out'):
        units.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == 'units':
        raw = args.protocol.read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.pin:
            parser.error('Unexpected frozen calendar fingerprint')
        anchors = json.loads(raw)['anchors']
        if anchors != sorted({date.fromisoformat(d).isoformat() for d in anchors}) or len(anchors) != 126:
            parser.error('Expected the bounded 126-session calendar')
        entries = collection_units(args.root,args.workspace,args.python,anchors)
        args.out.mkdir(parents=True,exist_ok=False)
        for name,unit in entries.items():
            (args.out/name).write_text(unit)
        print(json.dumps(dict(unit_files=len(entries))))
        return
    result = collect(args.root)
    print(json.dumps(result,ensure_ascii=False))
    return int(any(item['state'] != 'ready' for item in result.values()))


if __name__ == '__main__':
    raise SystemExit(main())
