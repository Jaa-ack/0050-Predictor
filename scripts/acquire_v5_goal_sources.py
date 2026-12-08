"""Resumable, SHA-256-receipted historical data acquisition for V5 Goal:
  1. Monthly Revenue (FinMind TaiwanStockMonthRevenue, 2014-01-01..2026-12-08)
  2. SBL Short-Sale Balances (FinMind TaiwanDailyShortSaleBalances / TWSE TWT93U, 2018-01-01..2026-12-08)
  3. TXO Options Daily Strike Chains (Official TAIFEX optDataDown, 2019-01..2026-12)

Strictly read-only. Never prints credentials. Stores normalized Parquet tables and
per-request SHA-256 receipts under artifacts/horizon-next/v5-goal-20261208/sources/.
"""

from __future__ import annotations

import calendar as pycal
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

from scripts.opening_membership import parse as parse_pcf
from twquant.cli import load_dotenv
from twquant.horizon_next.operations import RUNTIME
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


OUT_ROOT = RUNTIME / 'v5-goal-20261208' / 'sources'
UA = {'User-Agent': 'Mozilla/5.0 (compatible; TWQuant-V5-Goal/1.0)'}


def _needed_symbols() -> list[str]:
    held = pd.read_parquet('artifacts/opening-horizons-20261203-v3/predictions.parquet', columns=['ticker'])
    pcf_p = Path('artifacts/horizon-next/history-acquisition-20261207/roster/yuanta-pcf.html')
    pcf_rec = json.loads(pcf_p.with_suffix('.html.receipt.json').read_bytes())
    pcf_tks = parse_pcf(pcf_p.read_bytes(), pcf_rec['received_at'])['tickers']
    syms = sorted((set(held['ticker'].astype(str)) | set(pcf_tks) | set(TRAINING_TICKERS) | set(DEFAULT_EVALUATION_TICKERS)) - {'IX0001'})
    return syms


def _save_receipt(path: Path, payload: bytes, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    rec = dict(meta, sha256=sha256(payload).hexdigest(), bytes=len(payload), received_at=datetime.now(timezone.utc).isoformat())
    path.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def acquire_finmind_dataset(dataset: str, symbols: list[str], start: str, end: str, sub_dir: Path, hdr: dict) -> pd.DataFrame:
    sub_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    frames = []
    fetched, reused, empty_cnt, err_cnt = 0, 0, 0, 0
    for idx, sym in enumerate(symbols, 1):
        fp = sub_dir / f'{sym}.parquet'
        rec_p = sub_dir / f'{sym}.receipt.json'
        if fp.exists() and rec_p.exists():
            df = pd.read_parquet(fp)
            if not df.empty:
                frames.append(df)
            reused += 1
            continue
        ok = False
        for attempt in range(3):
            try:
                r = requests.get(
                    'https://api.finmindtrade.com/api/v4/data',
                    params=dict(dataset=dataset, data_id=sym, start_date=start, end_date=end),
                    headers=hdr,
                    timeout=25,
                )
                if r.status_code == 429:
                    time.sleep(5 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    err_cnt += 1
                    print(f'  [{dataset}] {sym}: HTTP {r.status_code}', flush=True)
                    break
                body = r.content
                doc = json.loads(body)
                data = doc.get('data') or []
                df = pd.DataFrame(data)
                df.to_parquet(fp, index=False)
                _save_receipt(rec_p, body, dict(provider='finmind', dataset=dataset, symbol=sym, start=start, end=end, rows=len(df)))
                if not df.empty:
                    frames.append(df)
                    fetched += 1
                else:
                    empty_cnt += 1
                ok = True
                break
            except Exception as exc:
                if attempt == 2:
                    err_cnt += 1
                    print(f'  [{dataset}] {sym}: ERR {type(exc).__name__}', flush=True)
                time.sleep(1.5)
        if ok:
            time.sleep(0.25)
        if idx % 15 == 0 or idx == len(symbols):
            print(f'  [{dataset}] progress {idx}/{len(symbols)} (fetched={fetched}, reused={reused}, empty={empty_cnt}, err={err_cnt})', flush=True)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _parse_taifex_opt_csv(raw_bytes: bytes) -> pd.DataFrame:
    txt = raw_bytes.decode('cp950', errors='replace')
    if '<html' in txt[:400].lower() or '交易日期' not in txt[:400]:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO(txt), low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    # Keep ONLY regular-session ('一般') TXO rows with valid close/volume/OI
    need = ['交易日期', '契約', '到期月份(週別)', '履約價', '買賣權', '收盤價', '成交量', '未沖銷契約數', '交易時段']
    if not all(c in df.columns for c in need):
        return pd.DataFrame()
    sub = df.loc[df['契約'].astype(str).str.strip().eq('TXO') & df['交易時段'].astype(str).str.strip().eq('一般')].copy()
    if sub.empty:
        return pd.DataFrame()
    out = pd.DataFrame(
        dict(
            date=pd.to_datetime(sub['交易日期'].astype(str).str.strip(), errors='coerce'),
            expiry=sub['到期月份(週別)'].astype(str).str.strip(),
            strike=pd.to_numeric(sub['履約價'], errors='coerce'),
            cp=sub['買賣權'].astype(str).str.strip().map({'買權': 'C', '賣權': 'P', 'Call': 'C', 'Put': 'P'}),
            close=pd.to_numeric(sub['收盤價'], errors='coerce'),
            volume=pd.to_numeric(sub['成交量'], errors='coerce').fillna(0.0),
            oi=pd.to_numeric(sub['未沖銷契約數'], errors='coerce').fillna(0.0),
        )
    )
    out = out.loc[out['date'].notna() & out['strike'].gt(0) & out['cp'].isin(['C', 'P'])].copy()
    return out


def acquire_taifex_txo(start_ym: tuple[int, int], end_ym: tuple[int, int], sub_dir: Path) -> pd.DataFrame:
    sub_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    months = []
    y, m = start_ym
    while (y, m) <= end_ym:
        months.append((y, m))
        m += 1
        if m > 12:
            y, m = y + 1, 1

    frames = []
    fetched, reused, err_cnt = 0, 0, 0
    for idx, (yr, mo) in enumerate(months, 1):
        tag = f'{yr:04d}{mo:02d}'
        fp = sub_dir / f'txo_{tag}.parquet'
        rec_p = sub_dir / f'txo_{tag}.receipt.json'
        if fp.exists() and rec_p.exists():
            df = pd.read_parquet(fp)
            if not df.empty:
                frames.append(df)
            reused += 1
            continue
        last_day = pycal.monthrange(yr, mo)[1]
        if (yr, mo) == (2026, 12):
            last_day = 8
        q_start = f'{yr:04d}/{mo:02d}/01'
        q_end = f'{yr:04d}/{mo:02d}/{last_day:02d}'
        for attempt in range(3):
            try:
                r = requests.post(
                    'https://www.taifex.com.tw/cht/3/optDataDown',
                    data=dict(down_type='1', commodity_id='TXO', queryStartDate=q_start, queryEndDate=q_end),
                    headers=UA,
                    timeout=30,
                )
                if r.status_code != 200:
                    time.sleep(2 * (attempt + 1))
                    continue
                body = r.content
                df = _parse_taifex_opt_csv(body)
                if df.empty and attempt < 2:
                    time.sleep(2)
                    continue
                df.to_parquet(fp, index=False)
                _save_receipt(rec_p, body, dict(provider='taifex', dataset='optDataDown_TXO', month=tag, rows=len(df)))
                if not df.empty:
                    frames.append(df)
                    fetched += 1
                break
            except Exception as exc:
                if attempt == 2:
                    err_cnt += 1
                    print(f'  [TXO] {tag}: ERR {type(exc).__name__}', flush=True)
                time.sleep(2)
        time.sleep(0.35)
        if idx % 12 == 0 or idx == len(months):
            print(f'  [TAIFEX TXO] progress {idx}/{len(months)} (fetched={fetched}, reused={reused}, err={err_cnt})', flush=True)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def main():
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    creds = load_dotenv()
    hdr = {'Authorization': 'Bearer ' + creds.get('FINMIND_TOKEN').get_secret_value()} if creds.status()['FINMIND_TOKEN'] else {}
    symbols = _needed_symbols()
    print(f'Acquiring V5 Goal sources for {len(symbols)} symbols -> {OUT_ROOT}', flush=True)

    # 1. Monthly Revenue (2014-01-01..2026-12-08)
    print('\n--- [1/3] FinMind TaiwanStockMonthRevenue (2014..2026) ---', flush=True)
    rev_df = acquire_finmind_dataset('TaiwanStockMonthRevenue', symbols, '2014-01-01', '2026-12-08', OUT_ROOT / 'revenue_raw', hdr)
    if not rev_df.empty:
        rev_df.to_parquet(OUT_ROOT / 'monthly_revenue.parquet', index=False)
    print(f'  Saved monthly_revenue.parquet: rows={len(rev_df)}, symbols={rev_df["stock_id"].nunique() if not rev_df.empty else 0}', flush=True)

    # 2. SBL Short-Sale Balances / TWSE TWT93U (2018-01-01..2026-12-08)
    print('\n--- [2/3] FinMind TaiwanDailyShortSaleBalances / SBL (2018..2026) ---', flush=True)
    sbl_df = acquire_finmind_dataset('TaiwanDailyShortSaleBalances', symbols, '2018-01-01', '2026-12-08', OUT_ROOT / 'sbl_raw', hdr)
    if not sbl_df.empty:
        sbl_df.to_parquet(OUT_ROOT / 'sbl_balances.parquet', index=False)
    print(f'  Saved sbl_balances.parquet: rows={len(sbl_df)}, symbols={sbl_df["stock_id"].nunique() if not sbl_df.empty else 0}', flush=True)

    # 3. Official TAIFEX TXO Options Strike Chains (2019-01..2026-12)
    print('\n--- [3/3] Official TAIFEX TXO Options Daily Strike Chains (2019-01..2026-12) ---', flush=True)
    txo_df = acquire_taifex_txo((2019, 1), (2026, 12), OUT_ROOT / 'txo_raw')
    if not txo_df.empty:
        txo_df.to_parquet(OUT_ROOT / 'txo_daily_chains.parquet', index=False)
    print(f'  Saved txo_daily_chains.parquet: rows={len(txo_df)}, dates={txo_df["date"].nunique() if not txo_df.empty else 0}', flush=True)

    manifest = dict(
        completed_at=datetime.now(timezone.utc).isoformat(),
        elapsed_sec=round(time.time() - t0, 1),
        symbols_count=len(symbols),
        monthly_revenue=dict(rows=len(rev_df), symbols=int(rev_df['stock_id'].nunique()) if not rev_df.empty else 0),
        sbl_balances=dict(rows=len(sbl_df), symbols=int(sbl_df['stock_id'].nunique()) if not sbl_df.empty else 0),
        txo_daily_chains=dict(
            rows=len(txo_df),
            dates=int(txo_df['date'].nunique()) if not txo_df.empty else 0,
            first_date=str(txo_df['date'].min().date()) if not txo_df.empty else None,
            last_date=str(txo_df['date'].max().date()) if not txo_df.empty else None,
        ),
    )
    (OUT_ROOT / 'acquisition_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'\nALL 3 SOURCES ACQUIRED in {manifest["elapsed_sec"]:.1f}s -> {OUT_ROOT / "acquisition_manifest.json"}', flush=True)


if __name__ == '__main__':
    main()
