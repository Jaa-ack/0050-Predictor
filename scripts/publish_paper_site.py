"""Publish only settled paper-research aggregates to the original showcase."""
import argparse
from datetime import datetime
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import time
from urllib.request import HTTPRedirectHandler, Request, build_opener

from scripts.paper_dashboard import LOCAL, SITE, project, read

FIELDS = ('target','state','expected','correct','answered','known')


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def settled_results(opening_root, intraday_root, calendar, now):
    as_of = now.astimezone(LOCAL)
    reports = project(opening_root,intraday_root,calendar,as_of.date().isoformat())
    results = []
    for day in reports['days']:
        trading_date = day['date']
        opening = read(opening_root / f'daily-opening-{trading_date}.json')
        for row in day['results']:
            if row['state'] in ('pending','not_scheduled'):
                continue
            if row['target'] == 'opening' and opening.get('official_bars_complete') is not True:
                continue
            results.append(dict(date=trading_date,**{key:row[key] for key in FIELDS}))
    return results


def publish(results, key, *, service_token=None, probe=False, version=1):
    http = build_opener(NoRedirect())
    access = {'OAI-Sites-Authorization':f'Bearer {service_token}'} if service_token else {}
    if version in (3, 4, 5):
        access['User-Agent'] = 'TWQuant-Paper-Publisher/3'
    if probe:
        pending = []
    else:
        source = {3: '/api/results?strategies=all', 4: '/api/transfer-results'}.get(version, '/api/results')
        with http.open(Request(SITE+source,headers=access),timeout=12) as response:
            latest = json.load(response)['results']
        known = {(row.get('strategy'),row['date'],row['target']):row for row in latest}
        pending = [row for row in results if any(
            known.get((row.get('strategy'),row['date'],row['target']),{}).get(k) != value for k,value in row.items())]
    batch_size = 4 if version == 5 else 20
    for start in range(0,len(pending) or 1,batch_size):
        if not pending and not probe:
            break
        chunk = pending[start:start+batch_size]
        body = json.dumps(dict(version=version,results=chunk),separators=(',',':')).encode()
        timestamp = str(int(time.time()))
        digest = hmac.new(key.encode(),timestamp.encode()+b'\n'+body,sha256).hexdigest()
        headers = {**access,'Content-Type':'application/json','X-Paper-Timestamp':timestamp,'X-Paper-Signature':digest}
        endpoint = {3: '/api/strategy-settlements', 4: '/api/transfer-settlements',
                    5: '/api/preopen-settlements'}.get(version, '/api/settlements')
        request = Request(SITE+endpoint,data=body,headers=headers,method='POST')
        with http.open(request,timeout=20) as response:
            if json.load(response).get('accepted') != len(chunk):
                raise ValueError('Site did not acknowledge the report')
    return len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--probe',action='store_true')
    args = parser.parse_args()
    try:
        key = os.environ['PAPER_WRITE_KEY']
        now = datetime.now(LOCAL)
        calendar = read(args.root/'calendar.json')
        rows = [] if args.probe else settled_results(args.root/'opening',args.root/'intraday',calendar,now)
        count = publish(rows,key,service_token=os.environ.get('PAPER_SITE_SERVICE_TOKEN'),probe=args.probe)
        print(json.dumps(dict(ok=True,updated=count)))
        return 0
    except Exception as error:
        print(json.dumps(dict(ok=False,error=type(error).__name__,http_status=getattr(error,'code',None))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
