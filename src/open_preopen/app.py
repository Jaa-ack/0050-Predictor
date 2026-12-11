"""Run the frozen pre-open model and serve the results on a local read-only website."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import sys
import webbrowser

import pandas as pd

from open_preopen.inputs import cutoff_for, demo_data, feature_prices, features, read_inputs, read_optional
from twquant.horizon_v3 import V3_TASK, predict_portable_v3
from twquant.horizon_v7_portable import V7_TASK_0830, load_portable_v7, predict_portable_v7
from twquant.opening_horizons import HORIZONS
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS

ROOT = Path(__file__).resolve().parent / 'public'
WEIGHTS = ('v3_t1_0830_portable.json', 'v3_v7_0830_portable.json.gz')
EVIDENCE = {'synthetic_demo': '合成示範', 'local_forecast': '本機行情推論', 'historical_replay': '歷史重播'}


def load_models(folder, manifest=None):
    if manifest is None:
        manifest = folder / 'manifest.json'
    files = json.loads(manifest.read_bytes())['files']
    for name in WEIGHTS:
        if sha256((folder / name).read_bytes()).hexdigest() != files[name]['sha256']:
            raise ValueError(f'Model checksum mismatch: {name}')
    models = (json.loads((folder / WEIGHTS[0]).read_bytes()), load_portable_v7(folder / WEIGHTS[1]))
    for model, task in zip(models, (V3_TASK, V7_TASK_0830), strict=True):
        if model['task'] != task or tuple(model['trained_on']) != TRAINING_TICKERS:
            raise ValueError('Unexpected model task or fixed training universe')
    return models


def forecast(models, prices, calendar, anchor, tickers, feeds=None, as_of=None):
    cutoff = cutoff_for(calendar, anchor)
    as_of = min(cutoff, as_of) if as_of is not None else cutoff
    observed = prices['volume'].gt(0) | prices['ticker'].eq('IX0001')
    history = feature_prices(prices.loc[prices['date'].le(anchor) & prices['available_at'].le(as_of) & observed])
    current = history.loc[history['date'].eq(anchor) & history['close'].gt(0)]
    if current.empty:
        raise ValueError('No eligible anchor prices by the decision cutoff')
    sources = feeds or {}
    reference = current.set_index('ticker')['close'].to_dict()
    eligible = set(current['ticker']) & set(tickers)
    probabilities = {}
    if eligible:
        short, long = features(history, calendar[calendar <= calendar[calendar.get_loc(anchor) + 1]], sources)
        short = short.loc[short['date'].eq(anchor) & short['ticker'].isin(eligible)]
        long = long.loc[long['date'].eq(anchor) & long['ticker'].isin(eligible)]
        recent_cash = sources.get('cash_yields')
        cash = {}
        if recent_cash is not None:
            cash = recent_cash.set_index(['date', 'ticker', 'horizon'])['yield'].to_dict()
        one = predict_portable_v3(models[0], short)
        predictions = pd.concat([one.loc[one['horizon'].eq(1)],
                                 predict_portable_v7(models[1], long, horizons=(5, 10, 30), cash_yields=cash)])
        probabilities = predictions.set_index(['ticker', 'horizon'])[['probability_up', 'threshold']].to_dict('index')

    pos = calendar.get_loc(anchor)
    rows = []
    for horizon in HORIZONS:
        target_day = calendar[pos + horizon].date().isoformat() if pos + horizon < len(calendar) else None
        for ticker in tickers:
            call = probabilities.get((ticker, horizon))
            direction = None if call is None else 'up' if call['probability_up'] >= call['threshold'] else 'not_up'
            rows.append(dict(ticker=ticker, horizon=horizon, target_date=target_day, direction=direction,
                             probability_up=None if call is None else call['probability_up'],
                             reference_close=reference.get(ticker), actual_up=None))
    return dict(anchor=anchor.date().isoformat(), cutoff=cutoff.isoformat(), as_of=as_of.isoformat(),
                sources=sorted(sources), rows=rows)


def settle(result, prices, calendar, as_of):
    anchor = pd.Timestamp(result['anchor'])
    if result['evidence'] == 'synthetic_demo':
        raise ValueError('Synthetic results cannot be settled using market prices')
    pos = calendar.get_loc(anchor)
    observed = prices['volume'].gt(0) | prices['ticker'].eq('IX0001')
    ready = observed & prices['open'].gt(0) & prices['available_at'].le(as_of)
    answers = prices.loc[ready].set_index(['date', 'ticker'])['open']
    for row in result['rows']:
        horizon = int(row['horizon'])
        if horizon not in HORIZONS:
            raise ValueError('Unknown forecast horizon')
        target = calendar[pos + horizon] if pos + horizon < len(calendar) else None
        target_date = target.date().isoformat() if target is not None else None
        if row['target_date'] is not None and row['target_date'] != target_date:
            raise ValueError('Settlement calendar disagrees with the original forecast')
        row['target_date'] = target_date
        opening = answers.get((target, row['ticker']))
        reference = row.get('reference_close')
        if 'reference_close' not in row:
            raise ValueError('This preview result has no saved reference close. Produce a new forecast first.')
        row['actual_up'] = (bool(opening > reference) if opening is not None and reference is not None
                            and math.isfinite(opening) and math.isfinite(reference) and reference > 0 else None)
    return result


def dashboard(result, history):
    def e(value):
        return escape(str(value))
    sections = []
    directions = {None: '缺輸入', 'up': '看漲', 'not_up': '看跌或持平'}
    for horizon in HORIZONS:
        rows = [row for row in result['rows'] if row['horizon'] == horizon]
        known = [row for row in rows if row['actual_up'] is not None]
        hits = sum(row['direction'] is not None and (row['direction'] == 'up') == row['actual_up'] for row in known)
        counts = f'{sum(row["direction"] == "up" for row in rows)} 看漲 · {len(known)} 筆已驗收'
        if known:
            counts += f' · 命中率 {hits / len(known):.2%}'
        lines = []
        for row in rows:
            probability = row['probability_up']
            answer = {True: '上漲', False: '未上漲'}.get(row['actual_up'], '待驗收')
            lines.append(f'<tr><th>{e(row["ticker"])}</th><td>{e(row["target_date"] or "待更新")}</td>'
                         f'<td>{directions[row["direction"]]}</td><td>{probability:.2%}</td><td>{answer}</td></tr>'
                         if probability is not None else
                         f'<tr><th>{e(row["ticker"])}</th><td>{e(row["target_date"] or "待更新")}</td>'
                         f'<td>缺輸入</td><td>—</td><td>{answer}</td></tr>')
        sections.append(f'<details open><summary>T+{horizon}　{counts}</summary><table><thead><tr>'
                        '<th>標的</th><th>目標開盤日</th><th>方向</th><th>上漲機率</th><th>開盤驗收</th>'
                        f'</tr></thead><tbody>{"".join(lines)}</tbody></table></details>')
    historical = ''.join(
        f'<tr><th>{e(row["label"])}</th>'
        + ''.join(f'<td>{row["rates"][str(h)]:.2%}</td>' for h in HORIZONS) + '</tr>'
        for row in history
    )
    label = EVIDENCE[result['evidence']]
    return f"""<!doctype html>
<html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self'">
<title>0050 盤前開盤方向</title><link rel="stylesheet" href="/style.css">
<main><header><p>{label}</p><h1>0050 盤前開盤方向</h1>
<p>基準日 {e(result['anchor'])}。各期限比較目標日開盤與基準日原始收盤。</p></header>
<section><h2>四期限預測</h2>{''.join(sections)}</section>
<section><h2>原凍結模型的 175 日歷史回測</h2>
<p>2026/03/23 至 12/04 的歷史基準日。依已有開盤答案的筆數計分。</p>
<table><thead><tr><th>標的</th><th>T+1</th><th>T+5</th><th>T+10</th><th>T+30</th></tr></thead>
<tbody>{historical}</tbody></table></section></main></html>"""


def serve(result, port, *, browser=True):
    history = json.loads((ROOT / 'history.json').read_text(encoding='utf-8'))
    bodies = {
        '/': ('text/html; charset=utf-8', dashboard(result, history).encode()),
        '/style.css': ('text/css; charset=utf-8', (ROOT / 'style.css').read_bytes()),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get('Host') not in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}:
                self.send_error(403)
                return
            asset = bodies.get(self.path)
            if asset is None:
                self.send_error(404)
                return
            mime, body = asset
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'none'; style-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        url = f'http://127.0.0.1:{server.server_port}/'
        print(url, flush=True)
        if browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def write_result(result, output):
    with output.open('x', encoding='utf-8') as out:
        json.dump(result, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write('\n')


def main():
    if sys.argv[1:2] == ['collect']:
        from open_preopen.collect import main as collect

        collect(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, default=ROOT / 'models')
    sub = parser.add_subparsers(dest='action')
    sub.add_parser('collect', help='download public TWSE and macro inputs')
    demo = sub.add_parser('demo', help='offline demo using the included weights')
    demo.add_argument('--out', type=Path)
    predict = sub.add_parser('predict', help='predict from point-in-time CSV inputs')
    predict.add_argument('--input', type=Path, required=True)
    predict.add_argument('--anchor', type=pd.Timestamp, required=True)
    predict.add_argument('--tickers', nargs='+', default=DEFAULT_EVALUATION_TICKERS)
    predict.add_argument('--out', type=Path, required=True)
    score = sub.add_parser('settle', help='add official opening answers to a forecast')
    score.add_argument('--input', type=Path, required=True)
    score.add_argument('--result', type=Path, required=True)
    score.add_argument('--out', type=Path, required=True)
    view = sub.add_parser('serve', help='open a local website for a saved forecast')
    view.add_argument('--result', type=Path, required=True)
    for cmd in (demo, view):
        cmd.add_argument('--port', type=int, default=8765)
        cmd.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()

    try:
        if args.action == 'serve':
            serve(json.loads(args.result.read_bytes()), args.port, browser=not args.no_browser)
        elif args.action == 'settle':
            prices, calendar = read_inputs(args.input)
            result = settle(json.loads(args.result.read_bytes()), prices, calendar, pd.Timestamp.now(tz='UTC'))
            write_result(result, args.out)
        elif args.action == 'predict':
            if any(not re.fullmatch(r'(?:[0-9]{4,6}[A-Z]?|IX0001)', ticker) for ticker in args.tickers):
                raise ValueError('Invalid ticker')
            prices, calendar = read_inputs(args.input)
            cutoff = cutoff_for(calendar, args.anchor)
            now = pd.Timestamp(datetime.now(timezone.utc))
            available = min(now, cutoff)
            feeds = read_optional(args.input, calendar, available)
            result = forecast(load_models(args.models), prices, calendar, args.anchor,
                              tuple(dict.fromkeys(args.tickers)), feeds, as_of=now)
            result['evidence'] = 'historical_replay' if now > cutoff else 'local_forecast'
            result['created_at'] = now.isoformat()
            write_result(result, args.out)
        else:
            prices, calendar, anchor = demo_data()
            result = forecast(load_models(args.models), prices, calendar, anchor, DEFAULT_EVALUATION_TICKERS)
            result['evidence'] = 'synthetic_demo'
            if args.action == 'demo' and args.out:
                write_result(result, args.out)
            else:
                serve(result, getattr(args, 'port', 8765), browser=not getattr(args, 'no_browser', False))
    except (KeyError, ValueError, OSError) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()
