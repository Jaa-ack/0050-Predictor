"""Acquire strictly receipted historical PIT domain data for single-stock >=75% specialist research:
  1. FinMind TaiwanStockDividendResult (TWSE TWT49U statutory ex-rights / ex-dividend, 2015-2026)
  2. FinMind TaiwanStockPER (daily TWSE P/E, P/B, dividend yield, 2015-2026; lagged T-1 in features)
  3. FinMind TaiwanStockShareholding (daily TWSE foreign ownership ratio, 2015-2026; lagged T-1)
  4. Yahoo Finance global bond/rate/FX/insurance/bank/AI-supply-chain daily bars (2014-2026, UTC-gated)

All outputs are stored privately under artifacts/horizon-next/specialist-75-20261209/sources/.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from twquant.universe import TRAINING_TICKERS

FIN_PEERS = ('2882', '2886', '2892', '2884', '2885', '2883', '2880', '2890', '5880')
EXTRA_TRANSFERS = ('2412', '1216', '2002')
TARGET_STOCKS = tuple(sorted(set(TRAINING_TICKERS) | set(FIN_PEERS) | set(EXTRA_TRANSFERS)))

YAHOO_SYMBOLS = (
    # US Bonds & Yield Curve
    'TLT', 'IEF', 'LQD', 'HYG', '^TYX', '^FVX', '^TNX', '^IRX',
    # FX & Vol
    'DX-Y.NYB', 'JPY=X', 'TWD=X', '^VIX',
    # Global Life Insurers & Financials (incl. Japan life-insurer twins!)
    'KIE', 'KRE', 'XLF', 'JPM', 'MET', 'PRU', 'AFL', '8766.T', '8750.T',
    # AI Server / Semi Supply Chain
    'NVDA', 'AVGO', 'ANET', '^SOX', 'ASML',
)


def _fetch_json(url: str, timeout: int = 25, retries: int = 3) -> tuple[dict, str]:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            return json.loads(raw), hashlib.sha256(raw).hexdigest()
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f'Failed to fetch {url}: {last_err}')


def fetch_finmind_dataset(dataset: str, stocks: tuple[str, ...], start_date: str, end_date: str) -> tuple[pd.DataFrame, list[dict]]:
    frames = []
    receipts = []
    for idx, tk in enumerate(stocks, 1):
        params = urllib.parse.urlencode(dict(dataset=dataset, data_id=tk, start_date=start_date, end_date=end_date))
        url = f'https://api.finmindtrade.com/api/v4/data?{params}'
        payload, sha = _fetch_json(url)
        rows = payload.get('data', [])
        receipts.append(dict(dataset=dataset, stock_id=tk, rows=len(rows), sha256=sha, fetched_at=datetime.now(timezone.utc).isoformat()))
        if rows:
            frames.append(pd.DataFrame(rows))
        if idx % 6 == 0:
            time.sleep(0.4)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return df, receipts


def fetch_yahoo_bars(symbols: tuple[str, ...], start_date: str = '2014-01-01', end_date: str = '2026-12-09') -> tuple[pd.DataFrame, list[dict]]:
    p1 = int(pd.Timestamp(start_date, tz='UTC').timestamp())
    p2 = int(pd.Timestamp(end_date, tz='UTC').timestamp())
    frames = []
    receipts = []
    for sym in symbols:
        enc = urllib.parse.quote(sym, safe='')
        url = f'https://query1.finance.yahoo.com/v8/finance/chart/{enc}?period1={p1}&period2={p2}&interval=1d&includeAdjustedClose=true'
        payload, sha = _fetch_json(url)
        res = payload.get('chart', {}).get('result', [])
        if not res:
            receipts.append(dict(symbol=sym, rows=0, sha256=sha, error='empty_result'))
            continue
        r0 = res[0]
        meta = r0.get('meta', {})
        tz_name = meta.get('exchangeTimezoneName', 'America/New_York')
        gmtoffset = int(meta.get('gmtoffset', -18000))
        ts = r0.get('timestamp', [])
        q = r0.get('indicators', {}).get('quote', [{}])[0]
        adj = r0.get('indicators', {}).get('adjclose', [{}])[0].get('adjclose', q.get('close', []))
        sub = pd.DataFrame(
            dict(
                symbol=sym,
                timestamp_utc=pd.to_datetime(ts, unit='s', utc=True),
                exchange_tz=tz_name,
                gmtoffset=gmtoffset,
                open=pd.to_numeric(q.get('open'), errors='coerce'),
                high=pd.to_numeric(q.get('high'), errors='coerce'),
                low=pd.to_numeric(q.get('low'), errors='coerce'),
                close=pd.to_numeric(q.get('close'), errors='coerce'),
                adj_close=pd.to_numeric(adj, errors='coerce'),
                volume=pd.to_numeric(q.get('volume'), errors='coerce'),
            )
        )
        # Compute strict close-available UTC timestamp:
        # US equities/ETFs/indices: close at 16:00 local (+ 60m safety buffer = 17:00 local -> UTC)
        # Tokyo equities (.T): close at 15:00 JST (14:00 TST, + 30m buffer = 15:30 JST -> 06:30 UTC)
        # FX (=X / DX-Y.NYB): daily bar closes 17:00 NY (22:00 UTC); use +1 day safety on date-bar close!
        local_dt = (sub['timestamp_utc'] + pd.to_timedelta(gmtoffset, unit='s')).dt.date
        sub['bar_date'] = pd.to_datetime(local_dt).astype('datetime64[ns]')
        if sym.endswith('.T'):
            avail_utc = pd.to_datetime(local_dt).dt.tz_localize('Asia/Tokyo') + pd.Timedelta(hours=15, minutes=30)
            sub['available_utc'] = avail_utc.dt.tz_convert('UTC')
        elif sym.endswith('=X') or sym == 'DX-Y.NYB':
            # Conservative: FX daily bar only available at 17:30 New York time of bar_date (06:30 TST next day!)
            avail_utc = pd.to_datetime(local_dt).dt.tz_localize('America/New_York', ambiguous='NaT', nonexistent='shift_forward') + pd.Timedelta(hours=17, minutes=30)
            sub['available_utc'] = avail_utc.dt.tz_convert('UTC')
        else:
            # US regular close 16:00 NY + 60 min safety buffer -> 17:00 NY (05:00/06:00 TST next day, strictly < 19:50 TST!)
            avail_utc = pd.to_datetime(local_dt).dt.tz_localize('America/New_York', ambiguous='NaT', nonexistent='shift_forward') + pd.Timedelta(hours=17, minutes=0)
            sub['available_utc'] = avail_utc.dt.tz_convert('UTC')
        sub = sub.dropna(subset=['close']).drop_duplicates(['symbol', 'bar_date'], keep='last')
        frames.append(sub)
        receipts.append(dict(symbol=sym, rows=len(sub), min_date=str(sub['bar_date'].min().date()), max_date=str(sub['bar_date'].max().date()), sha256=sha))
        time.sleep(0.25)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return df, receipts


def main():
    out_dir = Path('artifacts/horizon-next/specialist-75-20261209/sources')
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(acquired_at=datetime.now(timezone.utc).isoformat(), datasets={})

    tasks = [
        ('statutory_dividends', 'TaiwanStockDividendResult', '2015-01-01', '2026-12-08'),
        ('valuation_per_pbr', 'TaiwanStockPER', '2015-01-01', '2026-12-08'),
        ('foreign_shareholding', 'TaiwanStockShareholding', '2015-01-01', '2026-12-08'),
    ]
    for fname, dset, sd, ed in tasks:
        p = out_dir / f'{fname}.parquet'
        if p.exists():
            df = pd.read_parquet(p)
            print(f'[CACHED] {fname}: {len(df)} rows', flush=True)
            manifest['datasets'][fname] = dict(rows=len(df), cached=True)
            continue
        t0 = time.time()
        df, recs = fetch_finmind_dataset(dset, TARGET_STOCKS, sd, ed)
        df.to_parquet(p, index=False)
        print(f'[FETCHED] {fname}: {len(df)} rows across {df["stock_id"].nunique() if not df.empty else 0} stocks in {time.time()-t0:.1f}s', flush=True)
        manifest['datasets'][fname] = dict(rows=len(df), receipts=recs)

    yp = out_dir / 'global_domain_macro.parquet'
    if yp.exists():
        ydf = pd.read_parquet(yp)
        print(f'[CACHED] global_domain_macro: {len(ydf)} rows', flush=True)
        manifest['datasets']['global_domain_macro'] = dict(rows=len(ydf), cached=True)
    else:
        t0 = time.time()
        ydf, yrecs = fetch_yahoo_bars(YAHOO_SYMBOLS)
        ydf.to_parquet(yp, index=False)
        print(f'[FETCHED] global_domain_macro: {len(ydf)} rows across {ydf["symbol"].nunique() if not ydf.empty else 0} symbols in {time.time()-t0:.1f}s', flush=True)
        manifest['datasets']['global_domain_macro'] = dict(rows=len(ydf), receipts=yrecs)

    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print('Acquisition complete ->', out_dir / 'manifest.json', flush=True)


if __name__ == '__main__':
    main()
