"""Download public market inputs on demand into a user-owned CSV directory."""

import argparse
from datetime import date
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import requests

from open_preopen.inputs import LOCAL, PRICE_COLS, day_values
from twquant.horizon_v7_portable import parse_yahoo_domain_bars
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS

TWSE = 'https://www.twse.com.tw/rwd/zh'
MACRO = ('SMH', 'TSM', 'SPY', 'XLF', '^SOX', 'NVDA', 'AVGO', '^VIX', '^TYX', '^TNX', '^FVX', '^IRX', 'TWD=X')
CN_PRICES = dict(zip(('開盤價', '最高價', '最低價', '收盤價', '成交股數'), PRICE_COLS[2:6] + ['volume'], strict=True))


def response(session, url, params, *, raw=False):
    with session.get(url, params=params, timeout=(5, 25), stream=True, allow_redirects=False) as result:
        result.raise_for_status()
        if result.status_code != 200:
            raise ValueError('Unexpected market-data response')
        body = bytearray()
        for chunk in result.iter_content(65536):
            body.extend(chunk)
            if len(body) > 24_000_000:
                raise ValueError('Oversized market-data response')
        return bytes(body) if raw else json.loads(body)


def read_index(payload, month):
    if payload['stat'] != 'OK' or payload['fields'] != ['日期', '開盤指數', '最高指數', '最低指數', '收盤指數']:
        raise ValueError('Unexpected TWSE index schema')
    index = {}
    for stamp, *cells in payload['data']:
        yy, mm, dd = map(int, stamp.split('/'))
        day = pd.Timestamp(date(yy + 1911, mm, dd))
        rates = tuple(float(str(x).replace(',', '')) for x in cells)
        if day in index or day.to_period('M') != month.to_period('M') or not all(np.isfinite(x) and x > 0 for x in rates):
            raise ValueError('Invalid official index row')
        index[day] = rates
    return index


def read_stocks(payload, day, tickers):
    if payload.get('stat') != 'OK' or payload.get('date') != day.strftime('%Y%m%d'):
        raise ValueError('Unexpected TWSE stock report date or status')
    columns = {'證券代號': 'ticker', **CN_PRICES}
    table, = [item for item in payload['tables'] if set(columns).issubset(item.get('fields', []))]
    data = pd.DataFrame(table['data'], columns=table['fields'])[list(columns)].rename(columns=columns)
    data = data.loc[data['ticker'].isin(tickers)].copy()
    for name in CN_PRICES.values():
        data[name] = pd.to_numeric(data[name].astype(str).str.replace(',', '', regex=False), errors='coerce')
    return data.dropna().loc[data['open'].gt(0) & data['close'].gt(0) & data['volume'].gt(0)]


def collect_prices(session, folder, start, end, tickers):
    index = {}
    for month in pd.date_range(start.replace(day=1), end, freq='MS'):
        payload = response(session, TWSE + '/TAIEX/MI_5MINS_HIST', dict(date=month.strftime('%Y%m%d'), response='json'))
        index.update(read_index(payload, month))
        time.sleep(1)
    today = pd.Timestamp.now(tz=LOCAL).tz_localize(None).normalize()
    sessions = sorted(day for day in index if start <= day <= end and day <= today)
    if not sessions:
        raise ValueError('No official exchange sessions in the requested period')
    if len(sessions) > 40:
        print(f'Downloading {len(sessions)} daily reports. Existing CSV rows are kept.')
    price_path = folder / 'prices.csv'
    existing = pd.read_csv(price_path, dtype={'ticker': str}) if price_path.exists() else pd.DataFrame(columns=PRICE_COLS)
    existing['date'] = day_values(existing['date'])
    groups = existing.groupby('date')['ticker'].agg(set).to_dict()
    blocks = []
    for day in sessions:
        needed = set(tickers) - groups.get(day, set())
        if not needed:
            continue
        payload = response(session, TWSE + '/afterTrading/MI_INDEX', dict(date=day.strftime('%Y%m%d'), type='ALL', response='json'))
        stocks = read_stocks(payload, day, needed)
        if 'IX0001' in needed:
            bar = dict(zip(PRICE_COLS[2:6], index[day], strict=True))
            stocks = pd.concat([stocks, pd.DataFrame([dict(ticker='IX0001', volume=0, **bar)])], ignore_index=True)
        stocks['date'] = day
        stocks['adj_close'] = stocks['close']
        assumed = (day.tz_localize(LOCAL) + pd.Timedelta(hours=17)).tz_convert('UTC')
        stocks['available_at'] = (pd.Timestamp.now(tz='UTC') if day == today else assumed).isoformat()
        blocks.append(stocks[PRICE_COLS])
        time.sleep(2)
    if blocks:
        prices = pd.concat([existing, *blocks], ignore_index=True).sort_values(['date', 'ticker'])
        prices['date'] = prices['date'].dt.strftime('%Y-%m-%d')
        prices.to_csv(price_path, index=False)
    calendar_path = folder / 'calendar.csv'
    old = pd.read_csv(calendar_path)['date'].tolist() if calendar_path.exists() else []
    pd.DataFrame({'date': sorted(set(old) | {day.date().isoformat() for day in sessions})}).to_csv(calendar_path, index=False)


def main(argv=None):
    from urllib.parse import quote

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--start', type=pd.Timestamp)
    parser.add_argument('--end', type=pd.Timestamp)
    parser.add_argument('--tickers', nargs='+', default=DEFAULT_EVALUATION_TICKERS)
    parser.add_argument('--macro', action='store_true')
    args = parser.parse_args(argv)
    if not args.macro and not (args.start and args.end):
        parser.error('Supply --start and --end, or --macro')
    if bool(args.start is not None) != bool(args.end is not None) or (args.start is not None and args.start > args.end):
        parser.error('Supply a valid start and end date')
    tickers = tuple(dict.fromkeys((*TRAINING_TICKERS, *args.tickers)))
    if any(not re.fullmatch(r'[0-9]{4,6}[A-Z]?|IX0001', ticker) for ticker in tickers):
        parser.error('Invalid ticker')
    args.input.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.trust_env = False
        session.headers['User-Agent'] = 'Mozilla/5.0 (compatible; 0050-Preopen/1.0)'
        if args.start is not None:
            collect_prices(session, args.input, args.start, args.end, tickers)
        if args.macro:
            provider = 'https://query1.finance.yahoo.com/v8/finance/chart/'
            raw = {}
            for symbol in MACRO:
                try:
                    raw[symbol] = response(session, provider + quote(symbol, safe=''), dict(range='5y', interval='1d'), raw=True)
                except requests.RequestException:
                    print(f'Macro source unavailable for {symbol}')
                time.sleep(0.25)
            frame = parse_yahoo_domain_bars(raw, as_of_utc=pd.Timestamp.now(tz='UTC').to_pydatetime())
            if frame.empty:
                raise ValueError('No completed macro bars available')
            frame.to_csv(args.input / 'macro.csv', index=False)


if __name__ == '__main__':
    main()
