"""Read-only loopback dashboard for daily paper-research results."""
import argparse
from datetime import datetime
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import os
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

TARGETS = {'opening':'08:59 開盤方向','60':'10:00 首次變價 · 60 秒','300':'10:00 首次變價 · 300 秒'}
STATES = {'settled':'已結算','pending':'報告待更新','missing_report':'缺報','late':'遲報',
          'unverified_roster':'名單待核對','missing_official_answers':'正式答案未齊','invalid_report':'待查核',
          'not_scheduled':'未排程','observation_incomplete':'行情待核對'}
LOCAL = ZoneInfo('Asia/Taipei')


def read(path):
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return {}


def count(value):
    return value if type(value) is int and 0 <= value <= 50 else 0


def project(opening_root, intraday_root, catalog, as_of):
    opening_days = set(catalog['opening_dates'])
    intraday_days = set(catalog['intraday_dates'])
    days = []
    for day in sorted((opening_days | intraday_days),reverse=True):
        if day > as_of:
            continue
        opening = read(opening_root/f'daily-opening-{day}.json') if day in opening_days else {}
        intraday = read(intraday_root/f'daily_evaluation_{day}.json') if day in intraday_days else {}
        pending_evidence = (intraday_root/f'daily-unsettled-{day}.json').is_file()
        results = []
        status = opening.get('state','pending') if day in opening_days else 'not_scheduled'
        results.append(dict(target='opening',state=status if status in STATES else 'invalid_report',
                            expected=50 if day in opening_days else 0,correct=count(opening.get('correct')),
                            answered=count(opening.get('answered')),known=count(opening.get('known'))))
        for target in ('60','300'):
            horizon = intraday.get('horizons',{}).get(target,{})
            if day not in intraday_days:
                status = 'not_scheduled'
            elif not horizon:
                status = 'observation_incomplete' if pending_evidence else 'pending'
            elif not intraday.get('publication_on_time'):
                status = 'late' if intraday.get('directions') else 'missing_report'
            else:
                status = 'observation_incomplete' if horizon.get('unknown') else 'settled'
            results.append(dict(target=target,state=status,expected=50 if day in intraday_days else 0,
                                correct=count(horizon.get('correct')) if intraday.get('publication_on_time') else 0,
                                answered=50-count(horizon.get('missing')) if intraday.get('publication_on_time') and horizon else 0,
                                known=50-count(horizon.get('unknown')) if horizon else 0))
        days.append(dict(date=day,results=results))
    return dict(evidence='實盤行情紙上推演',days=list(reversed(days)))


def render(view):
    rows = []
    for day in reversed(view['days']):
        for item in day['results']:
            expected = item['expected']
            result = f"{item['correct']} / {expected}" if expected and item['state']!='pending' else '—'
            coverage = f"{item['answered']} / {expected}" if expected and item['state']!='pending' else '—'
            rows.append(f"<tr><td>{escape(day['date'])}</td><td>{TARGETS[item['target']]}</td>"
                        f"<td>{STATES[item['state']]}</td><td>{result}</td><td>{coverage}</td></tr>")
    contents = ''.join(rows) or '<tr><td colspan="5">首個預定交易日尚未到期</td></tr>'
    return ("""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>0050 紙上推演</title><style>
body{margin:auto;max-width:58rem;padding:2rem;font:1rem/1.6 system-ui,sans-serif;color:#172d28;background:#f4f7f5}
h1{font-size:1.75rem;margin-bottom:.2rem}p{margin:0 0 1.25rem}
table{border-collapse:collapse;width:100%;background:white;text-align:left;font-variant-numeric:tabular-nums}
th,td{padding:.65rem .85rem;border-bottom:1px solid #d6e2dc}th{background:#dceae3}
.scroll{overflow-x:auto}td:first-child{white-space:nowrap}
</style><main><h1>0050 每日紙上推演</h1><p>實盤行情 · 盤後更新 · 台灣時間</p>
<div class="scroll"><table><thead><tr><th>交易日</th><th>目標</th><th>狀態</th><th>命中</th><th>及時作答</th>
</tr></thead><tbody>"""+contents+"</tbody></table></div></main></html>").encode()


def serve(opening, intraday, calendar, port):
    class View(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ('/','/health'):
                self.send_error(404)
                return
            today = datetime.now(LOCAL).date().isoformat()
            body = b'OK' if self.path == '/health' else render(project(opening,intraday,read(calendar),today))
            self.send_response(200)
            self.send_header('Content-Type','text/plain' if self.path=='/health' else 'text/html; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with HTTPServer(('127.0.0.1',port),View) as server:
        server.serve_forever()


def record_unsettled(root, calendar, now):
    day = now.date().isoformat()
    if day not in calendar['intraday_dates'] or now.hour < 18 or (root/f'daily_evaluation_{day}.json').is_file():
        return
    final = root/f'daily-unsettled-{day}.json'
    with NamedTemporaryFile(mode='w',dir=root,delete=False) as temp:
        path = Path(temp.name)
        try:
            json.dump(dict(date=day,as_of=now.isoformat(),state='observation_incomplete',
                           expected={'60':50,'300':50}),temp,allow_nan=False)
            temp.flush()
            os.fsync(temp.fileno())
            try:
                os.link(path,final)
            except FileExistsError:
                pass
        finally:
            path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('opening','intraday','calendar'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--port',type=int,default=8710)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    if args.record:
        record_unsettled(args.intraday,read(args.calendar),datetime.now(LOCAL))
    else:
        serve(args.opening,args.intraday,args.calendar,args.port)


if __name__ == '__main__':
    main()
