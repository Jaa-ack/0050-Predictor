"""Acquire strictly receipted historical PIT domain data for V7 full 50-constituent research.

Completes the remaining 33 TWSE constituents (reusing the 22 already cached under
artifacts/horizon-next/specialist-75-20261209/sources/) for:
  1. FinMind TaiwanStockPER (daily TWSE P/E, P/B, dividend yield, 2014-2026; strictly T-1 lagged)
  2. FinMind TaiwanStockShareholding (daily TWSE foreign ownership ratio, 2014-2026; strictly T-1 lagged)
  3. FinMind TaiwanStockDividendResult (historical TWSE TWT49U ex-dividend/ex-rights, 2014-2026)
  4. FinMind TaiwanFuturesInstitutionalInvestors (daily TAIFEX TX & MTX institutional net OI, 2014-2026;
     published ~15:00 Asia/Taipei, strictly < 20:00 cutoff)

All outputs and SHA-256 receipts are stored privately under
artifacts/horizon-next/v7-pyramid-20261209/sources/.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

import pandas as pd

MISSING_STOCKS = (
    '1301', '2059', '2207', '2301', '2303', '2327', '2344', '2345', '2357',
    '2360', '2368', '2382', '2395', '2408', '2449', '2603', '2887', '3008',
    '3017', '3045', '3231', '3443', '3653', '3661', '3665', '4904', '4958',
    '6446', '6505', '6669', '6919', '7769', '8046',
)

FUTURES_IDS = ('TX', 'MTX')


def _fetch_json(url: str, timeout: int = 30, retries: int = 3) -> tuple[dict, str]:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            return json.loads(raw), hashlib.sha256(raw).hexdigest()
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f'Failed to fetch {url}: {last_err}')


def fetch_finmind_batch(
    dataset: str,
    ids: tuple[str, ...],
    start_date: str = '2014-01-01',
    end_date: str = '2026-12-09',
) -> tuple[pd.DataFrame, list[dict]]:
    frames = []
    receipts = []
    for idx, item_id in enumerate(ids, 1):
        params = urllib.parse.urlencode(
            dict(dataset=dataset, data_id=item_id, start_date=start_date, end_date=end_date)
        )
        url = f'https://api.finmindtrade.com/api/v4/data?{params}'
        payload, sha = _fetch_json(url)
        rows = payload.get('data', [])
        receipts.append(
            dict(
                dataset=dataset,
                data_id=item_id,
                rows=len(rows),
                sha256=sha,
                fetched_at=datetime.now(timezone.utc).isoformat(),
            )
        )
        if rows:
            frames.append(pd.DataFrame(rows))
        if idx % 8 == 0:
            time.sleep(0.35)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return df, receipts


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    prior_dir = repo / 'artifacts/horizon-next/specialist-75-20261209/sources'
    out_dir = repo / 'artifacts/horizon-next/v7-pyramid-20261209/sources'
    out_dir.mkdir(parents=True, exist_ok=True)

    all_receipts: list[dict] = []

    # 1. TaiwanStockPER (merge existing 22 + missing 33)
    per_path = out_dir / 'valuation_per_pbr_all55.parquet'
    prior_per = pd.read_parquet(prior_dir / 'valuation_per_pbr.parquet')
    have_per = set(prior_per['stock_id'].astype(str).unique())
    todo_per = tuple(t for t in MISSING_STOCKS if t not in have_per)
    print(f'[1/4] Fetching TaiwanStockPER for {len(todo_per)} missing stocks...', flush=True)
    new_per, r1 = fetch_finmind_batch('TaiwanStockPER', todo_per)
    all_receipts.extend(r1)
    merged_per = pd.concat([prior_per, new_per], ignore_index=True).drop_duplicates(['date', 'stock_id'], keep='last')
    merged_per.to_parquet(per_path, index=False)
    print(f'      Saved {per_path.name}: {len(merged_per)} rows, {merged_per["stock_id"].nunique()} stocks', flush=True)

    # 2. TaiwanStockShareholding (merge existing 22 + missing 33)
    fsh_path = out_dir / 'foreign_shareholding_all55.parquet'
    prior_fsh = pd.read_parquet(prior_dir / 'foreign_shareholding.parquet')
    have_fsh = set(prior_fsh['stock_id'].astype(str).unique())
    todo_fsh = tuple(t for t in MISSING_STOCKS if t not in have_fsh)
    print(f'[2/4] Fetching TaiwanStockShareholding for {len(todo_fsh)} missing stocks...', flush=True)
    new_fsh, r2 = fetch_finmind_batch('TaiwanStockShareholding', todo_fsh)
    all_receipts.extend(r2)
    merged_fsh = pd.concat([prior_fsh, new_fsh], ignore_index=True).drop_duplicates(['date', 'stock_id'], keep='last')
    merged_fsh.to_parquet(fsh_path, index=False)
    print(f'      Saved {fsh_path.name}: {len(merged_fsh)} rows, {merged_fsh["stock_id"].nunique()} stocks', flush=True)

    # 3. TaiwanStockDividendResult (merge existing 22 + missing 33)
    div_path = out_dir / 'statutory_dividends_all55.parquet'
    prior_div = pd.read_parquet(prior_dir / 'statutory_dividends.parquet')
    have_div = set(prior_div['stock_id'].astype(str).unique())
    todo_div = tuple(t for t in MISSING_STOCKS if t not in have_div)
    print(f'[3/4] Fetching TaiwanStockDividendResult for {len(todo_div)} missing stocks...', flush=True)
    new_div, r3 = fetch_finmind_batch('TaiwanStockDividendResult', todo_div)
    all_receipts.extend(r3)
    merged_div = pd.concat([prior_div, new_div], ignore_index=True).drop_duplicates(['date', 'stock_id'], keep='last')
    merged_div.to_parquet(div_path, index=False)
    print(f'      Saved {div_path.name}: {len(merged_div)} rows, {merged_div["stock_id"].nunique()} stocks', flush=True)

    # 4. TAIFEX Institutional Futures Positioning (TX + MTX, 2014-2026)
    fut_path = out_dir / 'taifex_futures_inst.parquet'
    print(f'[4/4] Fetching TaiwanFuturesInstitutionalInvestors for {FUTURES_IDS}...', flush=True)
    fut_df, r4 = fetch_finmind_batch('TaiwanFuturesInstitutionalInvestors', FUTURES_IDS)
    all_receipts.extend(r4)
    if not fut_df.empty:
        fut_df.to_parquet(fut_path, index=False)
    print(f'      Saved {fut_path.name}: {len(fut_df)} rows', flush=True)

    receipt_path = out_dir / 'acquisition_receipts.json'
    receipt_path.write_text(json.dumps(all_receipts, indent=2, ensure_ascii=False))
    print(f'All receipts saved to {receipt_path}', flush=True)


if __name__ == '__main__':
    main()
