"""Read-only loopback dashboard for daily paper-research results."""
import argparse
from datetime import datetime
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import os
import re
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

TARGETS = {'opening':'08:59 開盤方向','60':'10:00 首次變價 · 60 秒','300':'10:00 首次變價 · 300 秒'}
STATES = {'settled':'已結算','pending':'報告待更新','missing_report':'缺報','late':'遲報',
          'unverified_roster':'名單待核對','missing_official_answers':'正式答案未齊','invalid_report':'待查核',
          'not_scheduled':'未排程','observation_incomplete':'行情待核對'}
LOCAL = ZoneInfo('Asia/Taipei')
SITE = 'https://tw0050-research-lab.jaaack1203.chatgpt.site'
STOCK = re.compile('[1-9][0-9]{3}')


def read(path):
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return {}


def count(value):
    return value if type(value) is int and 0 <= value <= 50 else 0


def stock_forecasts(opening, intraday):
    opening_rows = {ticker:row for ticker,row in opening.get('by_ticker',{}).items()
                    if STOCK.fullmatch(ticker) and isinstance(row,dict)}
    trades = {}
    for row in intraday.get('directions',[]):
        if (isinstance(row,list) and len(row)==3 and isinstance(row[0],str) and STOCK.fullmatch(row[0])
                and type(row[1]) is int and row[1] in (-1,1) and type(row[2]) is bool):
            trades[row[0]] = row[1:]
    rows = []
    for ticker in sorted(opening_rows.keys() | trades.keys()):
        opening_row = opening_rows.get(ticker,{})
        up, actual = opening_row.get('predicted_up'), opening_row.get('actual_up')
        trade, fallback = trades.get(ticker,(None,False))
        rows.append(dict(ticker=ticker,opening_up=up if type(up) is bool else None,
                         actual_opening_up=actual if type(actual) is bool else None,
                         trade_direction=trade,trade_fallback=fallback,
                         trade_timely=trade is not None and intraday.get('publication_on_time') is True))
    return rows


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
        days.append(dict(date=day,results=results,forecasts=stock_forecasts(opening,intraday)))
    return dict(evidence='實盤行情紙上推演',days=list(reversed(days)))


def render(view):
    rows = []
    days = list(reversed(view['days']))
    for day in days:
        for item in day['results']:
            expected = item['expected']
            result = f"{item['correct']} / {expected}" if expected and item['state']!='pending' else '—'
            coverage = f"{item['answered']} / {expected}" if expected and item['state']!='pending' else '—'
            rows.append(f"<tr><td>{escape(day['date'])}</td><td>{TARGETS[item['target']]}</td>"
                        f"<td>{STATES[item['state']]}</td><td>{result}</td><td>{coverage}</td></tr>")
    contents = ''.join(rows) or '<tr><td colspan="5">首個預定交易日尚未到期</td></tr>'
    forecast_table = ''
    if days:
        equities = []
        for row in days[0]['forecasts']:
            opening = {True:'開高',False:'未開高',None:'—'}
            trade = {1:'預測上漲',-1:'預測下跌',None:'—'}[row['trade_direction']]
            if row['trade_direction'] is not None:
                trade += ' · 遲報' if not row['trade_timely'] else ''
                trade += ' · 回退' if row['trade_fallback'] else ''
            equities.append(f"<tr><th scope='row'>{escape(row['ticker'])}</th><td>{opening[row['opening_up']]}</td>"
                            f"<td>{opening[row['actual_opening_up']]}</td><td>{trade}</td></tr>")
        date = escape(days[0]['date'])
        details = ''.join(equities) or '<tr><td colspan="4">當日逐檔結果尚未寫入日報</td></tr>'
        forecast_table = (f'<details><summary>{date} 當日逐檔預測</summary><div class="scroll"><table>'
                          '<thead><tr><th>代號</th><th>開盤預測</th><th>正式開盤</th><th>10:00 首次變價預測</th>'
                          f'</tr></thead><tbody>{details}</tbody></table></div></details>')
    return ("""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>0050 紙上推演</title><style>
body{margin:auto;max-width:58rem;padding:2rem;font:1rem/1.6 system-ui,sans-serif;color:#172d28;background:#f4f7f5}
h1{font-size:1.75rem;margin-bottom:.2rem}p{margin:0 0 1.25rem}
table{border-collapse:collapse;width:100%;background:white;text-align:left;font-variant-numeric:tabular-nums}
th,td{padding:.65rem .85rem;border-bottom:1px solid #d6e2dc}th{background:#dceae3}
.scroll{overflow-x:auto}td:first-child{white-space:nowrap}
details{margin-top:1.25rem}summary{cursor:pointer;font-weight:600;padding:.55rem .25rem}
</style><main><h1>0050 每日紙上推演</h1><p>實盤行情 · 盤後更新 · 台灣時間</p>
<div class="scroll"><table><thead><tr><th>交易日</th><th>目標</th><th>狀態</th><th>命中</th><th>及時作答</th>
</tr></thead><tbody>"""+contents+"</tbody></table></div>"+forecast_table+"</main></html>").encode()


def serve(opening, intraday, calendar, port):
    def view():
        today = datetime.now(LOCAL).date().isoformat()
        dates = read(calendar)
        return project(opening,intraday,dates,today)

    class View(BaseHTTPRequestHandler):
        timeout = 5

        def do_GET(self):
            if self.headers.get('Host') not in (f'127.0.0.1:{port}',f'localhost:{port}'):
                self.send_error(400)
                return
            if self.path not in ('/','/current.json','/health'):
                self.send_error(404)
                return
            if self.path == '/current.json':
                if self.headers.get('Origin') != SITE:
                    self.send_error(403)
                    return
                day = view()['days'][-1:]
                body = json.dumps(dict(day=day[0] if day else None),allow_nan=False).encode()
                content = 'application/json'
            elif self.path == '/health':
                body,content = b'OK','text/plain'
            else:
                body,content = render(view()),'text/html; charset=utf-8'
            self.send_response(200)
            self.send_header('Content-Type',content)
            if self.path=='/current.json':
                self.send_header('Access-Control-Allow-Origin',SITE)
                self.send_header('Vary','Origin')
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'")
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(('127.0.0.1',port),View) as server:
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
