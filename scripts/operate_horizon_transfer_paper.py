"""Issue and settle the five fixed transfer targets with the deployed V3 model."""
import argparse
from contextlib import closing
from datetime import date, datetime, time
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd
import requests

from scripts import opening_delivery as delivery, parallel_horizon_paper_v3 as v3
from scripts.operate_opening_horizons import observed_bars
from scripts.prepare_paper_operations import timer
from scripts.research_opening_book import bar_receipts
from scripts.research_opening_horizons import PRICE_FIELDS
from twquant.features import _timestamps, observed_market_sessions
from twquant.horizon_next.operations import locked
from twquant.horizon_next.receipts import digest, encoded, immutable_write
from twquant.horizon_paper import LOCAL, TARGETS, audit, cutoff_ns, is_price, schedules, summaries
from twquant.horizon_v3 import build_live_v3_frame, predict_portable_v3
from twquant.horizon_weight_paper import cash_yields, preview, snapshot
from twquant.opening_compare import _save
from twquant.opening_gap import _sha
from twquant.universe import DEFAULT_EVALUATION_TICKERS as SYMBOLS, MARKET_INDEX, TRAINING_TICKERS

PREFIX = 'twquant-horizon-transfer-'
INDEX_URL = 'https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST'
INDEX_FIELDS = ['日期', '開盤指數', '最高指數', '最低指數', '收盤指數']
PRICE_SYMBOLS = set(SYMBOLS) | set(TRAINING_TICKERS)


def index_bars(payload, month):
    """Validate the official OHLC table. Index levels have no individual volume."""
    if payload['stat'] != 'OK' or payload['fields'] != INDEX_FIELDS:
        raise ValueError('Unexpected index report schema')
    result = {}
    for stamp, *cells in payload['data']:
        year, m, d = map(int, stamp.split('/'))
        day = date(year + 1911, m, d)
        prices = tuple(float(cell.replace(',', '')) for cell in cells)
        if (day in result or day.replace(day=1) != month.replace(day=1) or
                len(prices) != 4 or not all(map(is_price, prices)) or
                prices[2] > min(prices[0], prices[3]) or
                prices[1] < max(prices[0], prices[3])):
            raise ValueError('Invalid index bar')
        result[day] = prices
    return result


def acquire_index(path, day, *, require_session):
    if path.is_file():
        return True
    url = f'{INDEX_URL}?date={day:%Y%m%d}&response=json'
    raw, received = v3._http_get_bounded(url, max_bytes=100_000, timeout=(5, 12))
    document = json.loads(raw)
    values = index_bars(document, day)
    if require_session and day not in values:
        return False
    immutable_write(path, encoded(dict(received_at=received.isoformat(), query=day.isoformat(), data=document)))
    return True


def read_index(path, as_of, *, day=None):
    record = json.loads(path.read_bytes())
    received = datetime.fromisoformat(record['received_at'])
    query = date.fromisoformat(record['query'])
    if received.utcoffset() is None or (day is not None and (query != day or received.astimezone(LOCAL).date() < day)):
        raise ValueError('Invalid index receipt identity')
    if received > as_of:
        return {}, received
    prices = index_bars(record['data'], query)
    return ({day: prices[day]} if day is not None else prices), received


def feature_calendar(history, frozen_sessions, day):
    observed = observed_market_sessions(history)
    tail = pd.DatetimeIndex([d for d in frozen_sessions if observed[-1].date().isoformat() < d <= day])
    return observed.append(tail)


def stage(root, reference, v3_root, start):
    pin, formal, _, _ = v3.load(v3_root, reference)
    now = datetime.now(LOCAL)
    anchors = [day for day in formal['anchors'] if start <= day]
    if root.exists() or not anchors or anchors[0] != start or now >= snapshot(start):
        raise ValueError('Require a new runtime and a declared session before its input cutoff')
    prior_sessions = [d for d in formal['market_calendar'] if d < start]
    history = pd.read_parquet(reference / v3.HISTORY, columns=['date', 'ticker'])
    warmup = feature_calendar(history, formal['market_calendar'], prior_sessions[-1])
    months = pd.period_range(warmup[0], warmup[-1], freq='M')
    with TemporaryDirectory(dir=root.parent) as folder:
        staged = Path(folder) / 'runtime'
        indices = {}
        covered = set()
        for month in months:
            day = month.start_time.date()
            path = staged / 'warmup' / f'{day:%Y%m}.json'
            acquire_index(path, day, require_session=False)
            prices, _ = read_index(path, datetime.now(LOCAL))
            covered.update(d.isoformat() for d in prices)
            indices[path.name] = _sha(path)
        if not set(warmup.strftime('%Y-%m-%d')).issubset(covered):
            raise ValueError('Official index warmup is missing a declared session')
        policy = dict(v3_pin=pin, runner_sha256=_sha(__file__), symbols=SYMBOLS, frozen_at=datetime.now(LOCAL).isoformat(),
                      anchors=anchors, index_warmup=indices, targets=schedules(formal['market_calendar'], anchors))
        if datetime.fromisoformat(policy['frozen_at']) >= snapshot(start):
            raise ValueError('The first input cutoff passed during staging')
        immutable_write(staged / 'protocol.json', encoded(policy))
        staged.rename(root)
    return dict(first=anchors[0], last=anchors[-1], anchors=len(anchors), protocol_sha256=_sha(root / 'protocol.json'))


def load(root, reference, v3_root, pin):
    v3_pin, formal, model, _ = v3.load(v3_root, reference)
    path = root / 'protocol.json'
    body = path.read_bytes()
    policy = json.loads(body)
    if (digest(body) != pin or policy['v3_pin'] != v3_pin or policy['runner_sha256'] != _sha(__file__)
            or tuple(policy['symbols']) != SYMBOLS or policy['targets'] != schedules(formal['market_calendar'], policy['anchors'])
            or not set(policy['anchors']) <= set(formal['anchors'])
            or any(not re.fullmatch(r'\d{6}\.json', name) or _sha(root / 'warmup' / name) != sha
                   for name, sha in policy['index_warmup'].items())):
        raise ValueError('Transfer protocol or its pinned inputs differ')
    return policy, formal, model


def market_receipt(reference, v3_root, day, as_of):
    for runtime in (reference, v3_root):
        path = runtime / 'market' / f'{day:%Y%m%d}.json'
        if path.is_file():
            bars, receipts = bar_receipts(path.parent, [day])
            if datetime.fromisoformat(receipts[day]['received_at']) <= as_of:
                return path, receipts[day]['sha256'], bars[day]
    return None, None, {}


def index_path(root, day):
    return root / 'index' / f'{day:%Y%m%d}.json'


def generate(root, reference, v3_root, policy, formal, model, day, *, as_of=None):
    as_of = as_of or v3._snapshot(day)
    anchor = date.fromisoformat(day)
    history = pd.read_parquet(reference / v3.HISTORY, columns=[*PRICE_FIELDS, 'retrieved_at'],
                              filters=[('ticker', 'in', sorted(PRICE_SYMBOLS))])
    history = history.loc[_timestamps(history['retrieved_at'], 'retrieved_at').le(as_of)
                          & history['date'].lt(pd.Timestamp(day)), PRICE_FIELDS]
    calendar = feature_calendar(history, formal['market_calendar'], day)
    bars, index_stamp = [], None
    for name in policy['index_warmup']:
        values, _ = read_index(root / 'warmup' / name, as_of)
        bars.extend(index_row(d, ohlc, as_of) for d, ohlc in values.items()
                    if calendar[0].date() <= d < date.fromisoformat(policy['anchors'][0]) and d < anchor)
    price_sha = None
    for d in calendar[calendar > history['date'].max()].date:
        path, receipt_sha, _ = market_receipt(reference, v3_root, d, as_of)
        if path:
            bars.extend(observed_bars(path, PRICE_SYMBOLS, as_of))
        if d == anchor:
            price_sha = receipt_sha
        path = index_path(root, d)
        if path.is_file():
            values, stamp = read_index(path, as_of, day=d)
            bars.extend(index_row(d, ohlc, as_of, receipt=stamp) for ohlc in values.values())
            if d == anchor and values:
                index_stamp = _sha(path)
    observed = pd.DataFrame(bars, columns=PRICE_FIELDS).drop_duplicates(['date', 'ticker'], keep='last')
    eligible = observed.loc[observed['date'].eq(pd.Timestamp(day)) & observed['ticker'].isin(SYMBOLS)]
    if eligible.empty:
        raise ValueError('No eligible same-session transfer prices before the cutoff')
    data = pd.concat([history, observed], ignore_index=True).drop_duplicates(['date', 'ticker'], keep='last')
    data['available_at'] = _timestamps(data['available_at'], 'available_at')
    futures, night, night_info = v3._load_taifex_and_evening(v3_root, day, as_of)
    flows, margin, macro, macro_count = v3._load_aux_tables(v3_root, day, as_of, calendar)
    panel = build_live_v3_frame(data, calendar, taifex_history=futures, live_evening=night,
                                t86_history=flows, margin_history=margin, macro_history=macro)
    latest = panel.loc[panel['date'].eq(pd.Timestamp(day)) & panel['ticker'].isin(eligible['ticker'])]
    try:
        events, action_sha = preview((v3_root / 'factors',), day)
    except (ValueError, KeyError, TypeError, OSError):
        events, action_sha = [], None
    closes = eligible.set_index('ticker')['close'].to_dict()
    cash = {(pd.Timestamp(day), symbol, h): value for h in (5, 10)
            for symbol, value in cash_yields(events, day, policy['targets'][day][str(h)], closes).items()
            if symbol != MARKET_INDEX}
    forecast = predict_portable_v3(model, latest, cash_yields=cash)
    rows = {symbol: {} for symbol in eligible['ticker']}
    thresholds = {}
    for item in forecast.itertuples(index=False):
        rows[item.ticker][str(item.horizon)] = item.probability_up
        thresholds[str(item.horizon)] = item.threshold
    if not rows or any(set(p) != set(TARGETS) for p in rows.values()):
        raise ValueError('Invalid transfer forecast grid')
    return rows, thresholds, dict(share_bars_sha256=price_sha, index_bars_sha256=index_stamp,
                                  action_sha256=action_sha, night=night_info['state'], macro_symbols=macro_count)


def index_row(day, prices, as_of, *, receipt=None):
    opening, high, low, close = prices
    # A historical bar already in hand uses its exchange-session close as feature time.
    stamp = receipt if as_of.date() == day else datetime.combine(day, time(13, 30), LOCAL)
    return dict(date=pd.Timestamp(day), ticker=MARKET_INDEX, open=opening, high=high, low=low,
                close=close, adj_close=close, volume=0, available_at=stamp)


def issue(root, pin, policy, day, predict):
    deadline = cutoff_ns(day)
    if day not in policy['targets'] or not deadline - 600 * 10**9 <= delivery.now_ns() < deadline:
        raise ValueError('Require a declared session between 19:50 and 20:00')
    ledger = root / 'deliveries.sqlite'
    with locked(root), closing(delivery._open(ledger)) as inbox:
        if delivery._batch(inbox, pin, day) is None:
            rows, thresholds, details = predict()
            if (not rows or not set(rows) <= set(SYMBOLS) or set(thresholds) != set(TARGETS)
                    or any(set(row) != set(TARGETS) for row in rows.values())):
                raise ValueError('Unexpected transfer delivery grid')
            body = encoded(dict(protocol=pin, session=day, evidence_kind='private_local_delivery',
                                cutoff_ns=deadline, input_cutoff_ns=deadline - 600 * 10**9,
                                sent_ns=delivery.now_ns(), rows=rows, thresholds=thresholds,
                                maturities=policy['targets'][day], details=details))
            with inbox:
                inbox.execute('INSERT OR IGNORE INTO batches VALUES (?,?,?,?)', (pin, day, body, digest(body)))
        return delivery._acknowledge(ledger, pin, day)


def settle(root, reference, v3_root, policy, pin, now):
    dates = v3.inputs(policy, now.date().isoformat())
    market = {}
    for day in sorted(dates):
        _, _, stocks = market_receipt(reference, v3_root, day, now)
        path = index_path(root, day)
        values, _ = read_index(path, now, day=day) if path.is_file() else ({}, None)
        market[str(day)] = {s: stocks[s] for s in SYMBOLS if s in stocks}
        if day in values:
            market[str(day)][MARKET_INDEX] = (values[day][0], values[day][3])
    batches = {day: delivery.read_day(root / 'deliveries.sqlite', pin, day)
               for day in policy['anchors'] if day <= now.date().isoformat()}
    details = {}
    results = summaries(policy['targets'], batches, market, now,
                        rosters=dict.fromkeys(policy['anchors'], SYMBOLS), details=details,
                        expected_per_anchor=len(SYMBOLS))
    _save(root / 'results.json', dict(evidence='paper_delivery_transfer', results=results))
    _save(root / 'evaluation.json', dict(evidence='paper_delivery_transfer', horizons=audit(results, details)))
    return dict(rows=len(results))


def units(root, reference, v3_root, app, python, pin, policy):
    if not all(re.fullmatch(r'/[A-Za-z0-9._/-]+', str(p)) for p in (root, reference, v3_root, app, python)):
        raise ValueError('Expected trusted absolute systemd paths')
    due = [str(d) for d in sorted(v3.inputs(policy, '9999-12-31'))]
    config = {}
    for action, days, clocks, timeout in (
        ('collect', due, ('16:03:00', '19:25:00'), 30),
        ('forecast', policy['anchors'], ('19:54:00', '19:59:00'), 55),
        ('settle', due, ('16:36:00', '20:39:00'), 150),
    ):
        config[PREFIX + action + '.timer'] = timer('V3 transfer ' + action, days, clocks)
        config[PREFIX + action + '.service'] = f'''[Unit]
Description=0050 V3 transfers {action}
After=network-online.target time-sync.target

[Service]
Type=oneshot
User=twquant-pilot
UMask=0077
WorkingDirectory={app}
Environment=PYTHONPATH={app}:{app}/src
Environment=PYTHONDONTWRITEBYTECODE=1
Environment=OMP_NUM_THREADS=1
Environment=OPENBLAS_NUM_THREADS=1
Environment=LOKY_MAX_CPU_COUNT=1
Nice=10
NoNewPrivileges=true
ProtectHome=true
ProtectSystem=strict
PrivateTmp=true
ReadWritePaths={root}
ExecStart={python} -m scripts.operate_horizon_transfer_paper --root {root} --reference {reference} --v3-root {v3_root} --pin {pin} {action}
TimeoutStartSec={timeout}
'''
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'reference', 'v3-root'):
        parser.add_argument('--' + arg, required=True, type=Path)
    parser.add_argument('--pin')
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('stage').add_argument('--start', required=True)
    for action in ('check', 'collect', 'forecast', 'settle'):
        sub.add_parser(action)
    unit_parser = sub.add_parser('units')
    for arg in ('app', 'python', 'out'):
        unit_parser.add_argument('--' + arg, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root, reference, v3_root = args.root, args.reference, args.v3_root
    try:
        if args.action == 'stage':
            result = stage(root, reference, v3_root, args.start)
        else:
            policy, formal, model = load(root, reference, v3_root, args.pin)
            now = datetime.now(LOCAL)
            day = now.date().isoformat()
            if args.action == 'check':
                result = dict(state='verified', first=policy['anchors'][0], expected_per_anchor=len(SYMBOLS)*len(TARGETS))
            elif args.action == 'units':
                config = units(root, reference, v3_root, args.app, args.python, args.pin, policy)
                for name, body in config.items():
                    immutable_write(args.out / name, body.encode())
                result = dict(unit_files=len(config))
            elif args.action == 'collect':
                if now.date() not in v3.inputs(policy, day):
                    raise ValueError('Expected a declared transfer date')
                with locked(root):
                    captured = acquire_index(index_path(root, now.date()), now.date(), require_session=True)
                result = dict(captured=captured)
            elif args.action == 'forecast':
                batch = issue(root, args.pin, policy, day,
                              lambda: generate(root, reference, v3_root, policy, formal, model, day))
                result = dict(slots=sum(map(len, batch['rows'].values())), timely=v3._timely(batch, day))
            else:
                with locked(root):
                    result = settle(root, reference, v3_root, policy, args.pin, now)
        print(json.dumps(result))
        return int(result.get('timely') is False or result.get('captured') is False)
    except (OSError, ValueError, TypeError, KeyError, requests.RequestException) as error:
        print(json.dumps(dict(state='unavailable', reason=type(error).__name__)))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
