"""Freeze, operate, rehearse, and settle the standalone parallel V3 20:00 paper strategy.

Completely independent of V1 (/opt/twquant-opening-paper) and V2
(/opt/twquant-opening-paper-v2). Shares read-only official TWSE market bars,
verified Yuanta 50-stock rosters, and ex-rights pre-announcements while
maintaining its own immutable portable JSON model, live TAIFEX/TWSE/Yahoo
receipt archives, SQLite delivery ledger, systemd timers, and 3-way matched
V1/V2/V3 evaluation reports.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

from scripts import opening_delivery, operate_opening_horizons as v1, operate_opening_horizons_v2 as v2
from scripts.operate_horizon_weight_paper import collect as collect_actions
from scripts.prepare_paper_operations import timer
from scripts.research_opening_book import bar_receipts
from scripts.research_opening_horizons import PRICE_FIELDS
from twquant import horizon_structural, horizon_structural_combo, horizon_v3
from twquant.features import _timestamps, observed_market_sessions
from twquant.horizon_next.operations import locked
from twquant.horizon_next.receipts import digest, encoded, immutable_write
from twquant.horizon_paper import LOCAL, TARGETS, cutoff_ns, is_price, schedules, summaries
from twquant.horizon_v3 import (
    V3_TASK,
    build_live_v3_frame,
    export_portable_v3,
    parse_taifex_mis_night,
    parse_taifex_openapi_fut,
    parse_twse_margin,
    parse_twse_t86,
    parse_yahoo_macro,
    predict_portable_v3,
)
from twquant.horizon_weight_paper import cash_yields as compute_cash_yields, matched_summary, preview, snapshot
from twquant.opening_compare import _save
from twquant.opening_gap import _sha
from twquant.opening_horizons import HORIZONS
from twquant.universe import TRAINING_TICKERS


PREFIX = 'twquant-horizon-v3-'
HISTORY = 'warmup-history.parquet'
TAIFEX_OPENAPI_URL = 'https://openapi.taifex.com.tw/v1/DailyMarketReportFut'
TAIFEX_MIS_URL = 'https://mis.taifex.com.tw/futures/api/getQuoteList'
TWSE_T86_URL = 'https://www.twse.com.tw/rwd/zh/fund/T86?date={compact}&selectType=ALLBUT0999&response=json'
TWSE_MARGIN_URL = 'https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN?date={compact}&selectType=ALL&response=json'
YAHOO_CHART_URL = 'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=1mo&interval=1d'
YAHOO_SYMBOLS = ('SMH', 'TSM', 'SPY', 'XLF', '^VIX', '^TNX', '^IRX', 'TWD=X')
HTTP_HEADERS = {'User-Agent': 'Mozilla/5.0 (compatible; TWQuant-V3-Paper/1.0)'}


def fingerprint() -> str:
    """Return deterministic SHA-256 fingerprint of all V3 strategy and runner modules."""
    return digest(
        encoded(
            [
                _sha(horizon_structural.__file__),
                _sha(horizon_structural_combo.__file__),
                _sha(horizon_v3.__file__),
                _sha(__file__),
            ]
        )
    )


def inputs(formal: dict, date_limit: str) -> set[date]:
    return {
        date.fromisoformat(day)
        for day in {*formal['anchors'], *(target for row in formal['targets'].values() for target in row.values())}
        if day <= date_limit
    }


def _timely(batch: dict | None, day: str) -> bool:
    return bool(batch and batch['observed_ns'] < cutoff_ns(day))


def _snapshot(day: str) -> datetime:
    return snapshot(day) - timedelta(microseconds=1)


# ---------------------------------------------------------------------------
# Portable Model Export (Local Research -> Zero-Pickle Portable JSON)
# ---------------------------------------------------------------------------

def export_v3_from_study(study_dir: Path, baseline_dir: Path, official_bars: Path, inst_path: Path, margin_path: Path, sector_path: Path, out_path: Path) -> dict:
    """Re-fit the exact dev-optimal V3 experts from an audited combo study and export pure JSON."""
    from scripts.freeze_horizon_weight_paper import verified_input
    from scripts.research_horizon_structural import build_evening_multi_contract
    from scripts.research_opening_horizons import load_input
    from twquant.horizon_next.research import _reference
    from twquant.horizon_structural_combo import (
        ComboConfig,
        add_combo_features,
        build_futures_structure_features,
        build_slow_flow_macro_features,
        fit_combo_suite,
    )
    from twquant.opening_horizons import build_targets

    report_path = study_dir / 'report.json'
    report = json.loads(report_path.read_bytes())
    if (
        report.get('evidence') != 'historical_reconstruction'
        or report.get('actual_issue_days') != 0
        or tuple(report.get('training_tickers', ())) != TRAINING_TICKERS
        or not report.get('prefix_audit', {}).get('passed')
    ):
        raise ValueError('Study integrity or causal prefix audit check failed')

    held, manifest = _reference(baseline_dir)
    inp = SimpleNamespace(
        history=verified_input(manifest, 'response_lag2.parquet', 'inputs'),
        transfer_bars=verified_input(manifest, '/roster-transfer-', 'inputs'),
        calendar=verified_input(manifest, 'retrospective_sessions.csv', 'inputs'),
        official_bars=official_bars,
    )
    night_path = verified_input(manifest, 'futures_selected_', 'inputs')
    events_path = verified_input(manifest, '/events.csv', 'inputs')
    fx_path = verified_input(manifest, '/currency.json', 'inputs')

    prices, maturity, calendar, _, _ = load_input(inp)
    symbols = sorted(set(held['ticker']) | set(TRAINING_TICKERS))
    usable = prices.loc[prices['ticker'].isin(symbols)].copy()
    evening_df = build_evening_multi_contract(night_path, calendar)
    futures_df = build_futures_structure_features(night_path, usable, calendar)
    slow_mkt_df, slow_stock_df = build_slow_flow_macro_features(
        inst_path, margin_path, events_path, sector_path, fx_path, usable, calendar
    )
    panel = add_combo_features(
        usable, calendar, evening=evening_df, futures_struct=futures_df, slow_market=slow_mkt_df, slow_stock=slow_stock_df
    )
    targets = build_targets(maturity, calendar, symbols)
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

    held_dates = pd.DatetimeIndex(sorted(held['date'].unique()))
    test_start = held_dates[0]

    # Select STRICT #1 Fixed-10 DEV Brier winner per horizon across all 43 study candidates
    bin_weights = report['bin_weights']
    variants = report['variants']
    ranking = report['ranking_by_horizon']
    bin_dev = variants['OPT_BIN_ENSEMBLE']['dev_summary']

    spec_by_h: dict[int, list[tuple[str, float]]] = {}
    summary_spec = {}
    for h in HORIZONS:
        hs = str(h)
        best_single = ranking[hs][0]
        single_brier = float(variants[best_single]['dev_summary'][hs]['mean_brier'])
        bin_brier = float(bin_dev[hs]['mean_brier'])
        if bin_brier < single_brier:
            spec_by_h[h] = [(name, float(w)) for name, w in bin_weights[hs].items()]
            summary_spec[hs] = dict(kind='OPT_BIN_ENSEMBLE', dev_brier=bin_brier, members=bin_weights[hs])
        else:
            spec_by_h[h] = [(best_single, 1.0)]
            summary_spec[hs] = dict(kind=best_single, dev_brier=single_brier, members={best_single: 1.0})

    # Fit each unique required ComboConfig strictly prior to test_start (Fixed-10 only)
    needed_names = sorted({name for entries in spec_by_h.values() for name, _ in entries})
    fitted_suites = {}
    with threadpool_limits(limits=1):
        for name in needed_names:
            cfg = ComboConfig(**variants[name]['config'])
            fitted_suites[name] = fit_combo_suite(frame, calendar, test_start, cfg)

    members_by_h = {
        h: [(name, fitted_suites[name], weight) for name, weight in spec_by_h[h]]
        for h in HORIZONS
    }
    portable = export_portable_v3(
        members_by_h,
        metadata=dict(
            study_sha256=_sha(report_path),
            study_code_sha256=report['code_sha256'],
            trained_prior_to=str(test_start.date()),
            selection_basis='fixed_ten_dev_brier_number_one_per_horizon',
            selected_spec=summary_spec,
        ),
    )
    portable['code_sha256'] = fingerprint()

    # Mandatory parity check: verify pure-JSON portable inference matches study holdout metrics!
    reloaded = json.loads(encoded(portable))
    hist_rows = frame.loc[frame['date'].isin(held_dates)].copy()
    p_hist = predict_portable_v3(reloaded, hist_rows)
    parity = {}
    for h in HORIZONS:
        hs = str(h)
        sub_h = held.loc[held['horizon'].eq(h), ['date', 'ticker', 'actual_return']].merge(
            p_hist.loc[p_hist['horizon'].eq(h)], on=['date', 'ticker'], validate='one_to_one'
        )
        y = sub_h['actual_return'].gt(0.0).to_numpy(dtype=float)
        p = sub_h['probability_up'].to_numpy(dtype=float)
        acc = float(np.mean((p >= 0.5) == (y == 1.0)))
        brier = float(np.mean((p - y) ** 2))
        expected_key = summary_spec[hs]['kind']
        ref_m = variants[expected_key]['historical_vs_sealed'][hs]
        if abs(brier - float(ref_m['brier'])) > 5e-5 or abs(acc - float(ref_m['accuracy'])) > 5e-4:
            raise ValueError(f'Portable V3 parity mismatch on H={h}: got acc={acc:.5f} brier={brier:.6f} vs ref acc={ref_m["accuracy"]:.5f} brier={ref_m["brier"]:.6f}')
        parity[hs] = dict(kind=expected_key, holdout_acc=round(acc, 5), holdout_brier=round(brier, 6))

    portable['metadata']['verified_holdout_parity'] = parity
    out_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    immutable_write(out_path, encoded(portable))
    return dict(
        out=str(out_path),
        portable_sha256=_sha(out_path),
        bytes=out_path.stat().st_size,
        selected_spec=summary_spec,
        parity=parity,
    )


# ---------------------------------------------------------------------------
# VM Staging, Protocol Verification & Systemd Units
# ---------------------------------------------------------------------------

def stage(root: Path, reference: Path, portable: Path, start: str, now: datetime, *, v2_reference: Path | None = None) -> dict:
    """Freeze verified portable V3 model against VM V1 official calendar & warmup history."""
    model_bytes = portable.read_bytes()
    model = json.loads(model_bytes)
    formal_pin = _sha(reference / 'protocol.json')
    base = v1.load_protocol(reference, formal_pin)
    history = reference / HISTORY
    if (
        root.exists()
        or start <= now.date().isoformat()
        or start not in base['market_calendar']
        or model.get('task') != V3_TASK
        or tuple(model.get('trained_on', ())) != TRAINING_TICKERS
        or model.get('code_sha256') != fingerprint()
    ):
        raise ValueError('Expected a verified portable V3 model, future start session, and new runtime directory')

    calendar = base['market_calendar']
    first = calendar.index(start)
    anchors = calendar[first:first + 126]
    if len(anchors) != 126:
        raise ValueError('Expected 126 scheduled V3 anchors')

    v2_pin = _sha(v2_reference / 'protocol.json') if (v2_reference and (v2_reference / 'protocol.json').is_file()) else None
    frozen = now.isoformat()
    root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=root.parent) as folder:
        staged = Path(folder) / 'runtime'
        staged.mkdir(mode=0o700, parents=True)
        model_path = staged / 'v3_model.json'
        immutable_write(model_path, model_bytes)
        protocol = dict(
            task=V3_TASK,
            trained_on=list(TRAINING_TICKERS),
            frozen_at=frozen,
            market_calendar=calendar,
            anchors=anchors,
            targets=schedules(calendar, anchors),
            model_sha256=_sha(model_path),
            warmup_sha256=_sha(history),
            code_sha256=fingerprint(),
            reference_pin=formal_pin,
            v2_reference_pin=v2_pin,
            selected_spec=model.get('metadata', {}).get('selected_spec', {}),
        )
        immutable_write(staged / 'protocol.json', encoded(protocol))
        load(staged, reference)
        staged.rename(root)

    return dict(
        state='frozen',
        protocol_sha256=_sha(root / 'protocol.json'),
        model_sha256=_sha(root / 'v3_model.json'),
        start=start,
        last=anchors[-1],
        anchors=len(anchors),
        common_v1_anchors=len(set(anchors) & set(base['anchors'])),
    )


def load(root: Path, reference: Path):
    """Verify V3 protocol, model, code, and V1 reference integrity."""
    proto_path = root / 'protocol.json'
    pin = _sha(proto_path)
    protocol = json.loads(proto_path.read_bytes())
    model_path = root / 'v3_model.json'
    if (
        protocol.get('task') != V3_TASK
        or tuple(protocol.get('trained_on', ())) != TRAINING_TICKERS
        or protocol.get('code_sha256') != fingerprint()
        or _sha(model_path) != protocol.get('model_sha256')
        or _sha(reference / HISTORY) != protocol.get('warmup_sha256')
        or protocol.get('targets') != schedules(protocol['market_calendar'], protocol['anchors'])
    ):
        raise ValueError('V3 protocol, model, code, or warmup fingerprint mismatch')
    v1_proto = v1.load_protocol(reference, protocol['reference_pin'])
    model = json.loads(model_path.read_bytes())
    if model.get('task') != V3_TASK or tuple(model.get('trained_on', ())) != TRAINING_TICKERS:
        raise ValueError('V3 portable model contract mismatch')
    return pin, protocol, model, v1_proto


def units(root: Path, reference: Path, app: Path, python: Path, formal: dict, legacy: dict, *, v2_reference: Path | None = None) -> dict[str, str]:
    """Generate hardened systemd service & timer files staggered cleanly around V1 and V2."""
    paths = [root, reference, app, python] + ([v2_reference] if v2_reference else [])
    if not all(re.fullmatch(r'/[A-Za-z0-9._/-]+', str(p)) for p in paths):
        raise ValueError('Expected trusted absolute systemd paths')
    trading = formal['anchors']
    due = sorted(str(d) for d in inputs(formal, '9999-12-31'))
    v2_flag = f' --v2-reference {v2_reference}' if v2_reference else ''
    work = [
        ('roster', trading, ('08:42:00', '08:54:00'), 45),
        ('aux', trading, ('19:36:00', '19:41:00'), 90),
        ('night', trading, ('19:46:30', '19:48:30'), 35),
        ('forecast', trading, ('19:52:00', '19:56:30'), 110),
        ('settle', due, ('16:31:00', '18:49:00', '20:24:00'), 160),
    ]
    result = {}
    for name, dates, clocks, limit in work:
        unit = PREFIX + name
        result[unit + '.timer'] = timer('parallel v3 ' + name, dates, clocks)
        result[unit + '.service'] = f'''[Unit]
Description=0050 parallel V3 {name}
After=network-online.target time-sync.target

[Service]
Type=oneshot
User=twquant-pilot
UMask=0077
WorkingDirectory={app}
Environment=PYTHONPATH={app}:{app}/src
Environment=PYTHONDONTWRITEBYTECODE=1
Environment=OPENBLAS_NUM_THREADS=1
Environment=OMP_NUM_THREADS=1
Environment=LOKY_MAX_CPU_COUNT=1
Nice=9
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
ReadWritePaths={root}
ExecStart={python} -m scripts.parallel_horizon_paper_v3 --root {root} --reference {reference}{v2_flag} {name}
TimeoutStartSec={limit}
'''
    return result


# ---------------------------------------------------------------------------
# Live Source Synchronization & Public Feed Collection
# ---------------------------------------------------------------------------

def _copy_day(source: Path, target: Path, pattern: str):
    if not source.is_dir():
        return
    for path in sorted(source.glob(pattern)):
        if path.is_file() and not (target / path.name).exists():
            immutable_write(target / path.name, path.read_bytes())


def sync_sources(root: Path, reference: Path, day: str, *, v2_reference: Path | None = None):
    _copy_day(reference / 'membership' / day, root / 'membership' / day, '[a-f0-9]' * 64 + '.json')
    factor_sources = [reference.parent / 'factor-research', reference.parents[1] / 'twquant-horizon-weight-paper' / 'runtime' / 'factors']
    if v2_reference is not None:
        factor_sources.append(v2_reference / 'factors')
    for src in factor_sources:
        _copy_day(src / day, root / 'factors' / day, 'ex_rights-*.json')


def sync_market(root: Path, reference: Path, dates, today: date):
    for session in sorted(dates):
        name = f'{session:%Y%m%d}.json'
        src = reference / 'market' / name
        dst = root / 'market' / name
        if src.is_file() and not dst.exists():
            immutable_write(dst, src.read_bytes())
        elif not dst.exists() and session == today:
            v1.fetch_bars(root / 'market', session)


def _http_get_bounded(url: str, max_bytes: int = 3_000_000, timeout=(5, 12)) -> tuple[bytes, datetime]:
    with requests.get(url, headers=HTTP_HEADERS, allow_redirects=False, timeout=timeout, stream=True) as resp:
        if resp.status_code != 200:
            raise ValueError(f'HTTP {resp.status_code}')
        buf = bytearray()
        for chunk in resp.iter_content(16384):
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError('Oversized response')
    return bytes(buf), datetime.now(LOCAL)


def _http_post_bounded(url: str, payload: dict, max_bytes: int = 1_000_000, timeout=(4, 8)) -> tuple[bytes, datetime]:
    with requests.post(url, json=payload, headers=HTTP_HEADERS, allow_redirects=False, timeout=timeout, stream=True) as resp:
        if resp.status_code != 200:
            raise ValueError(f'HTTP {resp.status_code}')
        buf = bytearray()
        for chunk in resp.iter_content(16384):
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError('Oversized response')
    return bytes(buf), datetime.now(LOCAL)


def collect_aux(root: Path, reference: Path, formal: dict, now: datetime, *, v2_reference: Path | None = None, backfill_days: int = 12) -> dict:
    """Collect public official TAIFEX daily, T-1 TWSE T86/MI_MARGN, Yahoo macro, and ex-rights."""
    day = now.astimezone(LOCAL).date().isoformat()
    sync_sources(root, reference, day, v2_reference=v2_reference)
    status: dict = {}

    # 1. Ex-rights pre-announcement (share if already present, else fetch official TWSE TWT48U_ALL)
    _, action_sha = preview((root / 'factors',), day)
    if action_sha is not None:
        status['cash'] = 'shared'
    else:
        try:
            collect_actions(root, formal, now)
            status['cash'] = 'collected'
        except Exception as err:
            status['cash'] = f'unavailable:{type(err).__name__}'

    # 2. TAIFEX OpenAPI DailyMarketReportFut (TX/TE regular 13:45 + prior completed night 05:00)
    try:
        raw_tf, stamp = _http_get_bounded(TAIFEX_OPENAPI_URL, max_bytes=4_000_000)
        parsed_tf = parse_taifex_openapi_fut(raw_tf)
        if not parsed_tf.empty:
            rep_day = str(parsed_tf['trade_date'].max().date())
            h12 = digest(raw_tf)[:12]
            out_file = root / 'taifex' / f'{rep_day}-{h12}.json'
            if not out_file.exists():
                immutable_write(out_file, encoded(dict(received_at=stamp.isoformat(), trade_date=rep_day, raw_json=raw_tf.decode('utf-8'))))
            status['taifex_daily'] = f'ok:{rep_day}:{len(parsed_tf)}'
        else:
            status['taifex_daily'] = 'empty'
    except Exception as err:
        status['taifex_daily'] = f'unavailable:{type(err).__name__}'

    # 3. Strictly T-1 trailing TWSE T86 (institutional flow) & MI_MARGN (margin/short)
    cal = formal['market_calendar']
    past_sessions = [d for d in cal if d < day][-backfill_days:]
    t86_ok, margin_ok = 0, 0
    for prev_day in past_sessions:
        compact = prev_day.replace('-', '')
        t86_path = root / 'flow' / f'{compact}.json'
        if not t86_path.is_file():
            # Try copying from shared V1 factor-research first if present
            copied = False
            fr_dir = reference.parent / 'factor-research' / prev_day
            if fr_dir.is_dir():
                for fp in sorted(fr_dir.glob('flow-*.json')):
                    doc = json.loads(fp.read_bytes())
                    if doc.get('state') == 'ready' and doc.get('raw_json'):
                        immutable_write(t86_path, encoded(dict(date=prev_day, received_at=doc['received_at'], raw_json=doc['raw_json'])))
                        copied = True
                        break
            if not copied:
                try:
                    raw, stamp = _http_get_bounded(TWSE_T86_URL.format(compact=compact), max_bytes=3_000_000)
                    if not parse_twse_t86(raw, prev_day).empty:
                        immutable_write(t86_path, encoded(dict(date=prev_day, received_at=stamp.isoformat(), raw_json=raw.decode('utf-8'))))
                except Exception:
                    pass
        if t86_path.is_file():
            t86_ok += 1

        mg_path = root / 'margin' / f'{compact}.json'
        if not mg_path.is_file():
            try:
                raw, stamp = _http_get_bounded(TWSE_MARGIN_URL.format(compact=compact), max_bytes=3_000_000)
                if not parse_twse_margin(raw, prev_day).empty:
                    immutable_write(mg_path, encoded(dict(date=prev_day, received_at=stamp.isoformat(), raw_json=raw.decode('utf-8'))))
            except Exception:
                pass
        if mg_path.is_file():
            margin_ok += 1
    status['t86_lag_days'] = t86_ok
    status['margin_lag_days'] = margin_ok

    # 4. Yahoo Finance PIT US equity & macro bundle
    payloads = {}
    for sym in YAHOO_SYMBOLS:
        try:
            raw, _ = _http_get_bounded(YAHOO_CHART_URL.format(symbol=sym), max_bytes=500_000, timeout=(4, 8))
            payloads[sym] = raw.decode('utf-8')
        except Exception:
            continue
    if payloads:
        stamp = datetime.now(LOCAL)
        body = encoded(dict(day=day, received_at=stamp.isoformat(), symbols=payloads))
        immutable_write(root / 'macro' / f'{day}-{digest(body)[:12]}.json', body)
        status['macro'] = f'ok:{len(payloads)}/{len(YAHOO_SYMBOLS)}'
    else:
        status['macro'] = 'unavailable'
    return status


def collect_night(root: Path, day: str, now: datetime) -> dict:
    """Collect official live TAIFEX MIS night quotes (TXF & EXF) strictly before 19:50 snapshot."""
    local_now = now.astimezone(LOCAL)
    if not (15 <= local_now.hour < 20) or local_now >= snapshot(day):
        return {'night': 'outside_snapshot'}
    captured = {}
    for cid in ('TXF', 'EXF'):
        try:
            raw, stamp = _http_post_bounded(
                TAIFEX_MIS_URL,
                dict(MarketType='1', SymbolType='F', KindID='1', CID=cid, ExpireMonth='', RowSize='全部', PageNo='', SortColumn='', AscDesc='A'),
            )
            if stamp >= snapshot(day):
                return {'night': 'late_receipt'}
            captured[cid] = dict(received_at=stamp.isoformat(), raw_json=raw.decode('utf-8'))
        except Exception as err:
            captured[cid] = dict(error=type(err).__name__)
    body = encoded(dict(day=day, captured_at=datetime.now(LOCAL).isoformat(), quotes=captured))
    immutable_write(root / 'night' / day / f'mis-{digest(body)[:12]}.json', body)
    ok_cids = [k for k, v in captured.items() if 'raw_json' in v]
    return {'night': 'taifex_mis' if ok_cids else 'unavailable', 'contracts': ok_cids}


# ---------------------------------------------------------------------------
# Live Feature Assembly, Forecast Generation & Immutable Delivery
# ---------------------------------------------------------------------------

def _load_taifex_and_evening(root: Path, day: str, as_of: datetime) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict]:
    tf_parts = []
    if (root / 'taifex').is_dir():
        for fp in sorted((root / 'taifex').glob('*.json')):
            try:
                doc = json.loads(fp.read_bytes())
                if datetime.fromisoformat(doc['received_at']) <= as_of:
                    tf_parts.append(parse_taifex_openapi_fut(doc['raw_json'].encode('utf-8')))
            except Exception:
                continue
    taifex_df = pd.concat(tf_parts, ignore_index=True).drop_duplicates(['trade_date', 'contract', 'expiry', 'session'], keep='last') if tf_parts else None

    # Regular session closes for today (needed to compute 15:00 evening open return)
    reg_close_map = {}
    if taifex_df is not None and not taifex_df.empty:
        day_ts = pd.Timestamp(day)
        sub_reg = taifex_df.loc[taifex_df['trade_date'].eq(day_ts) & taifex_df['session'].eq('regular') & taifex_df['expiry'].ge(day[:7].replace('-', ''))]
        for code in ('TX', 'TE'):
            c_rows = sub_reg.loc[sub_reg['contract'].eq(code)].sort_values('expiry')
            if not c_rows.empty:
                reg_close_map[code] = float(c_rows.iloc[0]['close'])

    # Read live TAIFEX MIS night quotes captured strictly before 19:50 snapshot
    ev_info = dict(state='missing', tx_open=None, te_open=None, tx_latest=None, te_latest=None)
    ev_df = None
    night_dir = root / 'night' / day
    if night_dir.is_dir():
        best_tx, best_te = None, None
        for fp in sorted(night_dir.glob('mis-*.json')):
            try:
                doc = json.loads(fp.read_bytes())
                qmap = doc.get('quotes', {})
                for cid, code in (('TXF', 'TX'), ('EXF', 'TE')):
                    entry = qmap.get(cid, {})
                    if 'raw_json' not in entry:
                        continue
                    rec_at = datetime.fromisoformat(entry['received_at'])
                    if rec_at > as_of:
                        continue
                    # Use official same-day regular close, or MIS CRefPrice (settlement ref) if OpenAPI delayed
                    ref_px = reg_close_map.get(code, np.nan)
                    if not np.isfinite(ref_px):
                        # Extract CRefPrice from first matching front-month symbol
                        tmp_doc = json.loads(entry['raw_json'])
                        for q in tmp_doc.get('RtData', {}).get('QuoteList', []):
                            if re.fullmatch(rf'^{cid}[A-L][0-9]-M$', str(q.get('SymbolID', '')).strip()):
                                try:
                                    ref_px = float(str(q.get('CRefPrice', '')).replace(',', ''))
                                except ValueError:
                                    ref_px = np.nan
                                break
                    parsed = parse_taifex_mis_night(entry['raw_json'].encode('utf-8'), cid, ref_px, day)
                    if parsed is not None:
                        if code == 'TX':
                            best_tx = parsed
                        else:
                            best_te = parsed
            except Exception:
                continue
        if best_tx is not None or best_te is not None:
            tx_op = best_tx['evening_open_ret'] if best_tx else np.nan
            te_op = best_te['evening_open_ret'] if best_te else np.nan
            ev_df = pd.DataFrame(
                [
                    dict(
                        date=pd.Timestamp(day),
                        f_evening_tx_open=tx_op,
                        f_evening_te_open=te_op,
                        f_evening_te_minus_tx=(te_op - tx_op) if (np.isfinite(tx_op) and np.isfinite(te_op)) else np.nan,
                    )
                ]
            )
            ev_info = dict(
                state='taifex_mis',
                tx_open=float(tx_op) if np.isfinite(tx_op) else None,
                te_open=float(te_op) if np.isfinite(te_op) else None,
                tx_latest=float(best_tx['latest_ret']) if best_tx else None,
                te_latest=float(best_te['latest_ret']) if best_te else None,
                tx_symbol=best_tx['symbol'] if best_tx else None,
                te_symbol=best_te['symbol'] if best_te else None,
            )
    return taifex_df, ev_df, ev_info


def _load_aux_tables(root: Path, day: str, as_of: datetime, calendar: pd.DatetimeIndex):
    t86_parts, mg_parts = [], []
    if (root / 'flow').is_dir():
        for fp in sorted((root / 'flow').glob('????????.json')):
            try:
                doc = json.loads(fp.read_bytes())
                if doc['date'] < day and datetime.fromisoformat(doc['received_at']) <= as_of:
                    t86_parts.append(parse_twse_t86(doc['raw_json'].encode('utf-8'), doc['date']))
            except Exception:
                continue
    if (root / 'margin').is_dir():
        for fp in sorted((root / 'margin').glob('????????.json')):
            try:
                doc = json.loads(fp.read_bytes())
                if doc['date'] < day and datetime.fromisoformat(doc['received_at']) <= as_of:
                    mg_parts.append(parse_twse_margin(doc['raw_json'].encode('utf-8'), doc['date']))
            except Exception:
                continue
    t86_df = pd.concat(t86_parts, ignore_index=True) if t86_parts else None
    mg_df = pd.concat(mg_parts, ignore_index=True) if mg_parts else None

    macro_df = None
    macro_symbols = 0
    if (root / 'macro').is_dir():
        # Pick latest valid macro bundle received <= as_of
        candidates = []
        for fp in sorted((root / 'macro').glob('*.json')):
            try:
                doc = json.loads(fp.read_bytes())
                rec = datetime.fromisoformat(doc['received_at'])
                if rec <= as_of and doc.get('day', '') <= day:
                    candidates.append((rec, doc))
            except Exception:
                continue
        if candidates:
            _, latest_doc = max(candidates, key=lambda x: x[0])
            raw_map = {k: v.encode('utf-8') for k, v in latest_doc.get('symbols', {}).items()}
            macro_symbols = len(raw_map)
            macro_df = parse_yahoo_macro(raw_map, calendar, as_of.astimezone(timezone.utc))
    return t86_df, mg_df, macro_df, macro_symbols


def generate(root: Path, protocol: dict, model: dict, day: str, history: Path, verified: dict, *, as_of: datetime | None = None):
    """Build strictly causal live V3 features & generate 200 finite probabilities for anchor `day`."""
    if _sha(history) != protocol['warmup_sha256']:
        raise ValueError('Private warmup inputs differ from pinned V3 protocol')
    session = date.fromisoformat(day)
    cutoff_as_of = as_of or _snapshot(day)
    market, receipts = bar_receipts(root / 'market', [session])
    receipt = receipts.get(session)
    if receipt is None or datetime.fromisoformat(receipt['received_at']) > cutoff_as_of:
        raise ValueError('Official same-session close is unavailable at the 19:50 snapshot')

    tickers = verified['tickers']
    candidates = sorted(set((*tickers, *TRAINING_TICKERS, '0050')))
    old = pd.read_parquet(history, columns=[*PRICE_FIELDS, 'retrieved_at'], filters=[('ticker', 'in', candidates)])
    old['retrieved_at'] = _timestamps(old['retrieved_at'], 'retrieved_at')
    old = old.loc[old['retrieved_at'].le(cutoff_as_of) & old['date'].lt(pd.Timestamp(day)), PRICE_FIELDS].copy()

    bar_rows = [
        row
        for source in sorted((root / 'market').glob('????????.json'))
        if source.stem <= day.replace('-', '')
        for row in v1.observed_bars(source, set(candidates), cutoff_as_of)
    ]
    actual = pd.DataFrame(bar_rows, columns=PRICE_FIELDS)
    if not actual['date'].eq(pd.Timestamp(day)).any():
        raise ValueError('No actual same-session TWSE daily bar available')

    data = pd.concat([old, actual], ignore_index=True).drop_duplicates(['date', 'ticker'], keep='last')
    data['available_at'] = _timestamps(data['available_at'], 'available_at')
    data['adj_close'] = data['close']

    historical_cal = observed_market_sessions(old)
    tail_cal = pd.DatetimeIndex([value for value in protocol['market_calendar'] if str(historical_cal[-1].date()) < value <= day])
    calendar = historical_cal.append(tail_cal)

    taifex_df, ev_df, ev_info = _load_taifex_and_evening(root, day, cutoff_as_of)
    t86_df, mg_df, macro_df, macro_syms = _load_aux_tables(root, day, cutoff_as_of, calendar)

    panel = build_live_v3_frame(
        data,
        calendar,
        taifex_history=taifex_df,
        live_evening=ev_df,
        t86_history=t86_df,
        margin_history=mg_df,
        macro_history=macro_df,
    )
    latest = panel.loc[panel['date'].eq(pd.Timestamp(day)) & panel['ticker'].isin(tickers)].copy()
    if len(latest) != len(tickers):
        # Pad any missing/suspended ticker cleanly with NaN features so full 50-stock grid is preserved!
        present = set(latest['ticker'])
        missing_rows = pd.DataFrame([dict(date=pd.Timestamp(day), ticker=tk) for tk in tickers if tk not in present])
        latest = pd.concat([latest, missing_rows], ignore_index=True)

    # Zero-parameter physical cash-dividend hurdle on T+5 and T+10
    closes = {sym: vals[1] for sym, vals in market[session].items() if sym in tickers and is_price(vals[1])}
    try:
        events, action_sha = preview((root / 'factors',), day)
        action_state = 'received' if action_sha is not None else 'missing'
    except (ValueError, KeyError, TypeError, OSError):
        events, action_sha, action_state = [], None, 'invalid_receipt'

    cash_map = {}
    cash_slots = {}
    day_ts = pd.Timestamp(day)
    day_targets = protocol['targets'][day]
    for h in (5, 10):
        yields = compute_cash_yields(events, day, day_targets[str(h)], closes)
        cash_slots[str(h)] = len(yields)
        for tk, yval in yields.items():
            if np.isfinite(yval) and yval > 0.0:
                cash_map[(day_ts, tk, h)] = float(yval)

    pred_df = predict_portable_v3(model, latest, cash_yields=cash_map)
    rows_out = {tk: {} for tk in tickers}
    thresholds = {str(h): 0.5 for h in HORIZONS}
    for row in pred_df.itertuples(index=False):
        rows_out[str(row.ticker)][str(int(row.horizon))] = float(row.probability_up)
        thresholds[str(int(row.horizon))] = float(row.threshold)

    details = dict(
        prices_sha256=receipt['sha256'],
        price_receipt_at=receipt['received_at'],
        observed_price_rows=len(closes),
        action_sha256=action_sha,
        action_state=action_state,
        cash_slots=cash_slots,
        sources=dict(
            night=ev_info['state'],
            taifex_rows=int(len(taifex_df)) if taifex_df is not None else 0,
            t86_days=int(t86_df['date'].nunique()) if t86_df is not None else 0,
            margin_days=int(mg_df['date'].nunique()) if mg_df is not None else 0,
            macro_symbols=macro_syms,
        ),
        evening=ev_info,
    )
    return rows_out, thresholds, details


def issue(root: Path, protocol: dict, model: dict, pin: str, day: str, history: Path) -> dict:
    """Issue and immutably commit V3's 200-slot forecast batch strictly inside [19:50, 20:00)."""
    armed = opening_delivery.now_ns()
    deadline = cutoff_ns(day)
    if day not in protocol['targets'] or not (deadline - 600 * 10**9 <= armed < deadline):
        raise ValueError('Issue V3 on a declared session strictly between 19:50 and 20:00')
    ledger = root / 'deliveries.sqlite'
    with locked(root), closing(opening_delivery._open(ledger)) as inbox:
        if opening_delivery._batch(inbox, pin, day) is None:
            verified = v2.roster(root, protocol, day)
            if verified is None:
                raise ValueError('No verified 50-stock issuer roster at 19:50')
            rows, thresholds, details = generate(root, protocol, model, day, history, verified)
            sent = opening_delivery.now_ns()
            if sent < armed:
                raise ValueError('Publication clock moved backwards')
            payload = encoded(
                dict(
                    protocol=pin,
                    session=day,
                    evidence_kind='private_local_delivery',
                    cutoff_ns=deadline,
                    input_cutoff_ns=deadline - 600 * 10**9,
                    sent_ns=sent,
                    rows=rows,
                    thresholds=thresholds,
                    maturities=protocol['targets'][day],
                    roster_sha256=verified['receipt_sha256'],
                    details=details,
                )
            )
            with inbox:
                inbox.execute('INSERT OR IGNORE INTO batches VALUES (?,?,?,?)', (pin, day, payload, digest(payload)))
        return opening_delivery._acknowledge(ledger, pin, day)


def rehearse(root: Path, protocol: dict, model: dict, day: str, history: Path, *, as_of: datetime | None = None, reference: Path | None = None) -> dict:
    """Run full read-only live rehearsal for a trading day WITHOUT writing to deliveries.sqlite."""
    t0 = time.perf_counter()
    # Allow rehearsing a recent trading day even if slightly prior to anchors[0]
    cal = protocol['market_calendar']
    day_targets = protocol['targets'].get(day)
    if day_targets is None:
        day_targets = schedules(cal, [day])[day]
    proto_r = dict(protocol, targets={**protocol['targets'], day: day_targets})
    prior = cal[cal.index(day) - 1]
    cut = as_of or _snapshot(day)
    verified = v1.membership.for_session(root / 'membership', date.fromisoformat(day), date.fromisoformat(prior), as_of=cut)
    if verified is None and reference is not None:
        verified = v1.membership.for_session(reference / 'membership', date.fromisoformat(day), date.fromisoformat(prior), as_of=cut)
    if verified is None:
        raise ValueError(f'No verified 50-stock roster available to rehearse {day}')
    rows, thresholds, details = generate(root, proto_r, model, day, history, verified, as_of=cut)
    elapsed = time.perf_counter() - t0
    up_counts = {h: sum(1 for tk in rows if rows[tk][h] >= thresholds[h]) for h in TARGETS}
    prob_ranges = {h: [round(min(rows[tk][h] for tk in rows), 4), round(max(rows[tk][h] for tk in rows), 4)] for h in TARGETS}
    return dict(
        mode='rehearsal_no_ledger_write',
        day=day,
        elapsed_sec=round(elapsed, 3),
        slots=sum(len(v) for v in rows.values()),
        timely_ready=all(1e-6 <= rows[tk][h] <= 1.0 - 1e-6 for tk in rows for h in TARGETS) and len(rows) == 50,
        predicted_up_by_horizon=up_counts,
        prob_range_by_horizon=prob_ranges,
        sources=details['sources'],
        cash_slots=details['cash_slots'],
    )


# ---------------------------------------------------------------------------
# 3-Way Settlement & Matched V1 / V2 / V3 Evaluation
# ---------------------------------------------------------------------------

def _read_strategy_batches(directory: Path, bundle: dict, identity: str, day_limit: str):
    rosters, batches = {}, {}
    for anchor in (x for x in bundle['anchors'] if x <= day_limit):
        verified = v2.roster(directory, bundle, anchor)
        record = opening_delivery.read_day(directory / 'deliveries.sqlite', identity, anchor)
        names = verified['tickers'] if verified else []
        rosters[anchor] = names
        if (
            record
            and verified
            and record['roster_sha256'] == verified['receipt_sha256']
            and set(record['rows']) == set(names)
            and record['maturities'] == bundle['targets'][anchor]
        ):
            batches[anchor] = record
    return rosters, batches


def settle_report(
    root: Path,
    reference: Path,
    v2_reference: Path | None,
    formal: dict,
    v1_formal: dict,
    pin: str,
    now: datetime,
):
    """Settle V3 deliveries and compute matched 3-way V3 vs V1 and V3 vs V2 comparisons."""
    day = now.astimezone(LOCAL).date().isoformat()
    dates = sorted(inputs(formal, day) | inputs(v1_formal, day))
    market = {}
    sources = [reference, root] + ([v2_reference] if v2_reference and v2_reference.is_dir() else [])
    for src in sources:
        bars, receipts = bar_receipts(src / 'market', dates)
        market.update({str(d): v for d, v in bars.items() if datetime.fromisoformat(receipts[d]['received_at']) <= now})

    v3_rosters, v3_batches = _read_strategy_batches(root, formal, pin, day)
    v1_rosters, v1_batches = _read_strategy_batches(reference, v1_formal, formal['reference_pin'], day)

    # V3 self-summary
    v3_targets_due = {d: t for d, t in formal['targets'].items() if d <= day}
    v3_self = matched_summary(v3_targets_due, dict(candidate=v3_batches, reference=v3_batches), market, v3_rosters, now)

    # Matched V3 vs V1
    shared_v1 = {d: t for d, t in formal['targets'].items() if d <= day and t == v1_formal['targets'].get(d)}
    names_v1 = {d: v3_rosters.get(d) or v1_rosters.get(d) or [] for d in shared_v1}
    v3_vs_v1 = matched_summary(
        shared_v1,
        dict(
            candidate={d: b for d, b in v3_batches.items() if d in names_v1 and set(b['rows']) == set(names_v1[d])},
            reference={d: b for d, b in v1_batches.items() if d in names_v1 and set(b['rows']) == set(names_v1[d])},
        ),
        market,
        names_v1,
        now,
    )

    # Optional matched V3 vs V2
    v3_vs_v2 = None
    if v2_reference and (v2_reference / 'protocol.json').is_file() and (v2_reference / 'baseline' / 'protocol.json').is_file():
        try:
            v2_pin = _sha(v2_reference / 'protocol.json')
            v2_formal = json.loads((v2_reference / 'baseline' / 'protocol.json').read_bytes())
            v2_rosters, v2_batches = _read_strategy_batches(v2_reference, v2_formal, v2_pin, day)
            shared_v2 = {d: t for d, t in formal['targets'].items() if d <= day and t == v2_formal['targets'].get(d)}
            names_v2 = {d: v3_rosters.get(d) or v2_rosters.get(d) or [] for d in shared_v2}
            v3_vs_v2 = matched_summary(
                shared_v2,
                dict(
                    candidate={d: b for d, b in v3_batches.items() if d in names_v2 and set(b['rows']) == set(names_v2[d])},
                    reference={d: b for d, b in v2_batches.items() if d in names_v2 and set(b['rows']) == set(names_v2[d])},
                ),
                market,
                names_v2,
                now,
            )
        except Exception:
            v3_vs_v2 = None

    # Public aggregate rows for V3
    rows_v3 = summaries(formal['targets'], v3_batches, market, now, rosters=v3_rosters)
    for row in rows_v3:
        d, h = row['date'], row['target']
        b = v3_batches.get(d)
        c1 = v1_batches.get(d)
        calls = None
        changes = None
        if _timely(b, d):
            calls = {tk: p[h] >= b['thresholds'][h] for tk, p in b['rows'].items()}
            if _timely(c1, d) and set(c1['rows']) == set(calls) and c1['roster_sha256'] == b['roster_sha256']:
                changes = sum(val != (c1['rows'][s][h] >= c1['thresholds'][h]) for s, val in calls.items())
        row.update(
            strategy='v3',
            predicted_up=sum(calls.values()) if calls is not None else None,
            changed_calls=changes,
            night_input=b.get('details', {}).get('sources', {}).get('night') if (_timely(b, d) and h == '1') else None,
        )

    evaluation = dict(
        evidence='paper_delivery',
        strategy='v3',
        protocol=pin,
        as_of=now.isoformat(),
        v3=v3_self['candidate'],
        v3_vs_v1=v3_vs_v1,
        v3_vs_v2=v3_vs_v2,
    )
    return evaluation, sorted(rows_v3, key=lambda r: (r['date'], int(r['target'])))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--v2-reference', type=Path)
    commands = parser.add_subparsers(dest='action', required=True)

    exp = commands.add_parser('export-portable')
    exp.add_argument('--study', type=Path, required=True)
    exp.add_argument('--baseline', type=Path, default=Path('artifacts/opening-horizons-20261203-v3'))
    exp.add_argument('--official-bars', type=Path, default=Path('artifacts/opening-horizons-inputs-20261203/twse'))
    exp.add_argument('--inst-path', type=Path, default=Path('artifacts/institutional-flow-research-20261108/institutional_history.csv'))
    exp.add_argument('--margin-path', type=Path, default=Path('artifacts/margin-research-20261108/margin_history.csv'))
    exp.add_argument('--sector-path', type=Path, default=Path('artifacts/sector-context-research-20261107/sector_prices.csv'))
    exp.add_argument('--out', type=Path, required=True)

    stg = commands.add_parser('stage')
    stg.add_argument('--portable', type=Path, required=True)
    stg.add_argument('--start', required=True)

    un = commands.add_parser('units')
    for key in ('app', 'python', 'out'):
        un.add_argument('--' + key, type=Path, required=True)

    reh = commands.add_parser('rehearse')
    reh.add_argument('--day', required=True)

    for act in ('check', 'roster', 'aux', 'night', 'forecast', 'settle'):
        commands.add_parser(act)

    args = parser.parse_args()
    os.umask(0o077)
    now = datetime.now(LOCAL)
    day = now.date().isoformat()

    try:
        if args.action == 'export-portable':
            result = export_v3_from_study(
                args.study, args.baseline, args.official_bars, args.inst_path, args.margin_path, args.sector_path, args.out
            )
            print(json.dumps(result, ensure_ascii=False))
            return 0

        root, reference = args.root, args.reference
        if root is None or reference is None:
            raise ValueError('--root and --reference are required')

        if args.action == 'stage':
            result = stage(root, reference, args.portable, args.start, now, v2_reference=args.v2_reference)
        else:
            pin, formal, model, v1_formal = load(root, reference)
            action = args.action
            if action == 'units':
                files = units(root, reference, args.app, args.python, formal, v1_formal, v2_reference=args.v2_reference)
                for name, text in files.items():
                    immutable_write(args.out / name, text.encode())
                result = dict(unit_files=len(files))
            elif action == 'check':
                result = dict(
                    state='verified',
                    protocol_sha256=pin,
                    model_sha256=formal['model_sha256'],
                    first_anchor=formal['anchors'][0],
                    last_anchor=formal['anchors'][-1],
                    anchors=len(formal['anchors']),
                )
            elif action == 'aux':
                result = collect_aux(root, reference, formal, now, v2_reference=args.v2_reference)
            elif action == 'night':
                result = collect_night(root, day, now) if day in formal['anchors'] else {'night': 'off_calendar'}
            elif action == 'roster':
                if day not in formal['targets']:
                    raise ValueError('Expected a declared V3 session')
                sync_sources(root, reference, day, v2_reference=args.v2_reference)
                if v2.roster(root, formal, day) is None:
                    v1.membership.fetch(root / 'membership', formal['market_calendar'])
                if v2.roster(root, formal, day) is None:
                    raise ValueError('Verified V3 roster is unavailable')
                result = {'roster': 'verified'}
            elif action == 'forecast':
                if day not in formal['targets']:
                    raise ValueError('Expected a declared V3 session')
                sync_sources(root, reference, day, v2_reference=args.v2_reference)
                sync_market(root, reference, inputs(formal, day), now.date())
                batch = issue(root, formal, model, pin, day, reference / HISTORY)
                result = dict(
                    timely=_timely(batch, day),
                    slots=sum(map(len, batch['rows'].values())),
                    sources=batch['details']['sources'],
                    cash_slots=batch['details']['cash_slots'],
                )
            elif action == 'rehearse':
                sync_sources(root, reference, args.day, v2_reference=args.v2_reference)
                sync_market(root, reference, {date.fromisoformat(args.day)}, date.fromisoformat(args.day))
                result = rehearse(root, formal, model, args.day, reference / HISTORY, as_of=now, reference=reference)
            else:
                with locked(root):
                    sync_market(root, reference, inputs(formal, day), now.date())
                    evaluation, rows_v3 = settle_report(root, reference, args.v2_reference, formal, v1_formal, pin, now)
                    _save(root / 'evaluation.json', evaluation)
                    _save(root / 'results.json', dict(evidence='paper_delivery', strategy='v3', results=rows_v3))
                result = dict(state='settled', rows=len(rows_v3))
    except (ValueError, OSError, TypeError, KeyError, requests.RequestException) as error:
        print(json.dumps(dict(state='unavailable', reason=type(error).__name__, detail=str(error)[:200])))
        return 1

    print(json.dumps(result, ensure_ascii=False))
    return int(result.get('timely') is False)


if __name__ == '__main__':
    raise SystemExit(main())
