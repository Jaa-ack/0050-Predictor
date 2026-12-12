"""Unified Top-3 Paper Strategy Runner (New V1 20:00, New V2 20:00 V7, New V3 08:30 Pre-Open).

Manages the consolidated three-strategy production roster starting from cohort 2026-12-10:
  - v1: T 20:00 Five-Direction Structural (zero-pickle portable JSON, twquant.horizon_v3)
  - v2: T 20:00 V7 Dual/CDF3 Macro Pyramid + PureFlowCAPM (zero-pickle portable JSON.gz, twquant.horizon_v7_portable)
  - v3: T+1 08:30 Pre-Open All-Weather Flagship:
        T+1 via 08:30 post-US + full TAIFEX night ST__B (portable JSON),
        T+5/10/30 via Clean Unified-08:30 V7 Pyramid (portable JSON.gz, zero single-night equity noise).

Runs cleanly on 1 GB RAM e2-micro with ZERO lightgbm/catboost/pickle runtime dependencies.
All legacy directories and historical ledgers remain untouched for audit.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import time
from typing import Any
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import requests

from scripts import opening_delivery, operate_horizon_transfer_paper as transfer
from scripts import operate_opening_horizons as v1_ops, operate_opening_horizons_v2 as v2_ops
from scripts.operate_horizon_weight_paper import collect as collect_actions
from scripts.prepare_paper_operations import timer
from scripts.publish_paper_site import publish as publish_site
from scripts.research_opening_book import bar_receipts
from scripts.research_opening_horizons import PRICE_FIELDS
from twquant.features import _timestamps, observed_market_sessions
from twquant.horizon_next.operations import locked
from twquant.horizon_next.receipts import digest, encoded, immutable_write
from twquant.horizon_paper import LOCAL, TARGETS, cutoff_ns, is_price, schedules, summaries
from twquant.horizon_v3 import (
    V3_TASK,
    build_live_v3_frame,
    parse_taifex_openapi_fut,
    parse_twse_margin,
    parse_twse_t86,
    parse_yahoo_macro,
    predict_portable_v3,
)
from twquant.horizon_v7_portable import (
    V7_TASK_0830,
    V7_TASK_2000,
    build_live_v7_frame,
    load_portable_v7,
    parse_taifex_mis_night_full,
    parse_twse_bwibbu,
    parse_twse_qfiis,
    parse_twse_twt93u,
    parse_yahoo_domain_bars,
    predict_portable_v7,
)
from twquant.horizon_weight_paper import cash_yields as compute_cash_yields, matched_summary, preview, snapshot
from twquant.opening_compare import _save
from twquant.opening_gap import _sha
from twquant.opening_horizons import HORIZONS
from twquant.universe import DEFAULT_EVALUATION_TICKERS, MARKET_INDEX, TRAINING_TICKERS


PREFIX = 'twquant-top3-'
TOP3_TASK = 'top3_consolidated_v1_2000_v2_v7_2000_v3_0830'
STRATEGIES = ('v1', 'v2', 'v3')
TRANSFER_SYMBOLS = DEFAULT_EVALUATION_TICKERS

TAIFEX_OPENAPI_URL = 'https://openapi.taifex.com.tw/v1/DailyMarketReportFut'
TAIFEX_MIS_URL = 'https://mis.taifex.com.tw/futures/api/getQuoteList'
TWSE_T86_URL = 'https://www.twse.com.tw/rwd/zh/fund/T86?date={compact}&selectType=ALLBUT0999&response=json'
TWSE_MARGIN_URL = 'https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN?date={compact}&selectType=ALL&response=json'
TWSE_BWIBBU_URL = 'https://www.twse.com.tw/rwd/zh/afterTrading/BWIBBU_d?date={compact}&selectType=ALL&response=json'
TWSE_QFIIS_URL = 'https://www.twse.com.tw/rwd/zh/fund/MI_QFIIS?date={compact}&selectType=ALLBUT0999&response=json'
TWSE_TWT93U_URL = 'https://www.twse.com.tw/rwd/zh/marginTrading/TWT93U?date={compact}&response=json'
YAHOO_CHART_URL = 'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=1mo&interval=1d'

YAHOO_ALL_SYMBOLS = (
    'SMH', 'TSM', 'SPY', 'XLF', '^SOX', 'NVDA', 'AVGO',
    '^VIX', '^TYX', '^TNX', '^FVX', '^IRX', 'TWD=X',
)
HTTP_HEADERS = {'User-Agent': 'Mozilla/5.0 (compatible; TWQuant-Top3-Paper/1.0)'}

STRATEGY_FIELDS = frozenset((
    'strategy', 'date', 'target', 'target_date', 'matured', 'state',
    'expected', 'correct', 'answered', 'known',
    'predicted_up', 'changed_calls', 'night_input',
))


# ---------------------------------------------------------------------------
# Timing, Protocol & Ledger Helpers
# ---------------------------------------------------------------------------

def strategy_ledger_key(pin: str, strategy: str) -> str:
    return f'{pin}:{strategy}'


def cutoff_0830_dt(next_trading_day: str) -> datetime:
    d = date.fromisoformat(next_trading_day)
    return datetime(d.year, d.month, d.day, 8, 30, 0, tzinfo=LOCAL)


def cutoff_0830_ns(next_trading_day: str) -> int:
    return int(cutoff_0830_dt(next_trading_day).timestamp() * 1_000_000_000)


def _snapshot_2000(day: str) -> datetime:
    return snapshot(day) - timedelta(microseconds=1)


def _snapshot_0830(next_day: str) -> datetime:
    return cutoff_0830_dt(next_day) - timedelta(minutes=2)


def _next_session(cal: list[str], anchor: str) -> str | None:
    try:
        idx = cal.index(anchor)
    except ValueError:
        return None
    return cal[idx + 1] if idx + 1 < len(cal) else None


def _prev_session(cal: list[str], session_day: str) -> str | None:
    try:
        idx = cal.index(session_day)
    except ValueError:
        return None
    return cal[idx - 1] if idx - 1 >= 0 else None


def _timely_for(batch: dict | None, strategy: str, anchor: str, cal: list[str]) -> bool:
    if not batch:
        return False
    if strategy == 'v3':
        nxt = _next_session(cal, anchor)
        return bool(nxt and batch['observed_ns'] < cutoff_0830_ns(nxt))
    return bool(batch['observed_ns'] < cutoff_ns(anchor))


def _due_dates(formal: dict, date_limit: str) -> set[date]:
    return {
        date.fromisoformat(day)
        for day in {*formal['anchors'], *(target for row in formal['targets'].values() for target in row.values())}
        if day <= date_limit
    }


def _http_get_bounded(url: str, max_bytes: int = 4_000_000, timeout=(5, 12)) -> tuple[bytes, datetime]:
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


# ---------------------------------------------------------------------------
# 1. Local Release Exporter (Runs on Dev Machine with lightgbm/catboost)
# ---------------------------------------------------------------------------

def historical_overnight(calendar, cal_ext, dom_raw):
    """Rebuild the pre-open inputs used when the deployed short model was frozen."""
    from scripts.run_v4_backtest_and_monday import _verified_raw
    from twquant.taifex_history import parse_taifex_history

    A = Path('artifacts')
    D = A / 'horizon-next/history-acquisition-20261207'
    all_cal = pd.DatetimeIndex(sorted(set(calendar) | set(cal_ext)))
    next_s = {left: right for left, right in zip(all_cal[:-1], all_cal[1:], strict=True)}
    prev_s = {right: left for left, right in next_s.items()}

    fut_archive = A / 'taifex-night-research-20261107/futures_selected_2017_2026.csv'
    expanded_raw = [_verified_raw(p_f) for p_f in sorted((D / 'taifex-daily').glob('??????-*.csv'))]
    fut_all = pd.concat([parse_taifex_history(x) for x in [fut_archive.read_bytes(), *expanded_raw]], ignore_index=True)
    fut_all = fut_all.drop_duplicates(['trade_date', 'expiry', 'contract', 'session'], keep='last')
    reg_lu = fut_all.loc[fut_all['session'].eq('regular') & fut_all['close'].gt(0) & fut_all['volume'].gt(0)].set_index(['trade_date', 'contract', 'expiry'])['close'].to_dict()

    night_feats: dict[tuple[pd.Timestamp, str], dict[str, tuple[float, float]]] = {}
    for row in fut_all.loc[fut_all['session'].eq('night') & fut_all['close'].gt(0) & fut_all['open'].gt(0) & fut_all['volume'].gt(0)].itertuples(index=False):
        anchor_t = prev_s.get(row.trade_date)
        if anchor_t is None or row.contract not in ('TX', 'TE') or row.expiry < anchor_t.strftime('%Y%m'):
            continue
        ref_c = reg_lu.get((anchor_t, row.contract, row.expiry), np.nan)
        if np.isfinite(ref_c) and ref_c > 0:
            night_feats.setdefault((anchor_t, row.contract), {})[row.expiry] = (
                float(row.close / ref_c - 1.0),
                float(row.close / row.open - 1.0),
            )
    ov_rows = []
    for d in all_cal[:-1]:
        r: dict[str, Any] = {'date': d}
        for code in ('TX', 'TE'):
            lc = code.lower()
            m = night_feats.get((d, code))
            if m:
                gap, drift = m[min(m)]
                r[f'ov_{lc}_ret'] = float(np.clip(gap, -0.10, 0.10))
                r[f'ov_{lc}_drift'] = float(np.clip(drift, -0.10, 0.10))
            else:
                r[f'ov_{lc}_ret'] = np.nan
                r[f'ov_{lc}_drift'] = np.nan
        r['ov_te_minus_tx'] = r['ov_te_ret'] - r['ov_tx_ret']
        ov_rows.append(r)
    ov_fut = pd.DataFrame(ov_rows)

    g = dom_raw.copy()
    g['avail'] = pd.to_datetime(g['available_utc'], utc=True).astype('datetime64[ns, UTC]')
    cut_0830 = pd.DataFrame([
        {'date': d, 'cut_utc': (pd.Timestamp(next_s[d]).tz_localize('Asia/Taipei') + pd.Timedelta(hours=8, minutes=30)).tz_convert('UTC')}
        for d in all_cal[:-1]
    ]).sort_values('cut_utc')
    cut_0830['cut_utc'] = pd.to_datetime(cut_0830['cut_utc'], utc=True).astype('datetime64[ns, UTC]')
    us_ov = pd.DataFrame({'date': all_cal[:-1]}).set_index('date')
    for sym, col_out in (('^SOX', 'ov_sox_ret'), ('XLF', 'ov_xlf_ret'), ('^VIX', 'ov_vix_chg'), ('TWD=X', 'ov_twd_ret')):
        s_g = g.loc[g['symbol'].eq(sym), ['avail', 'close']].dropna().sort_values('avail')
        s_g['val'] = s_g['close'].pct_change(1)
        m = pd.merge_asof(cut_0830, s_g[['avail', 'val']].dropna(), left_on='cut_utc', right_on='avail', direction='backward', allow_exact_matches=True, tolerance=pd.Timedelta(days=5))
        us_ov[col_out] = m.set_index('date')['val']
    ov_all = ov_fut.merge(us_ov.reset_index(), on='date', how='left')

    def apply_overnight(df_in: pd.DataFrame) -> pd.DataFrame:
        out = df_in.merge(ov_all, on='date', how='left', validate='many_to_one')
        out['f_evening_tx_open'] = out['ov_tx_ret'].fillna(out.get('f_evening_tx_open', np.nan))
        out['f_evening_te_open'] = out['ov_te_ret'].fillna(out.get('f_evening_te_open', np.nan))
        out['f_evening_te_minus_tx'] = out['ov_te_minus_tx'].fillna(out.get('f_evening_te_minus_tx', np.nan))
        if 'f_prev_tx_night_ret' in out.columns:
            out['f_prev_tx_night_ret'] = out['ov_tx_drift'].fillna(out['f_prev_tx_night_ret'])
        if 'f_prev_te_night_ret' in out.columns:
            out['f_prev_te_night_ret'] = out['ov_te_drift'].fillna(out['f_prev_te_night_ret'])
        for tgt, src in (
            ('f_macro_smh_1d', 'ov_sox_ret'),
            ('f_macro_tsm_1d', 'ov_sox_ret'),
            ('f_macro_spy_1d', 'ov_xlf_ret'),
            ('f_macro_xlf_1d', 'ov_xlf_ret'),
            ('f_macro_vix_1d', 'ov_vix_chg'),
            ('f_macro_usdtwd_1d', 'ov_twd_ret'),
        ):
            if tgt in out.columns:
                out[tgt] = out[src].clip(-0.20, 0.20).fillna(out[tgt])
        return out

    return fut_all, apply_overnight


def export_release_bundles(
    out_dir: Path,
    *,
    v1_portable_source: Path,
    v7_root: Path = Path('artifacts/horizon-next/v7-pyramid-20261209'),
    test_start_str: str = '2026-03-23',
) -> dict:
    """Fit/copy all 4 frozen portable bundles + compact 2.5Y warmup parquets with strict parity checks."""
    from threadpoolctl import threadpool_limits
    from scripts.run_v7_optimization import _attach_v7_joint, _build_full_panels
    from twquant.horizon_structural_combo import ComboConfig, fit_combo_suite, predict_combo_suite
    from twquant.horizon_v3 import export_portable_v3
    from twquant.horizon_v7 import V7PyramidEnsemble
    from twquant.horizon_v7_portable import export_portable_v7, save_portable_v7

    out_dir.mkdir(parents=True, exist_ok=True)
    warmup_dir = out_dir / 'warmup'
    warmup_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy verified New V1 portable model (prior V3 20:00 five-direction structural)
    v1_src = Path(v1_portable_source)
    v1_doc = json.loads(v1_src.read_bytes())
    if v1_doc.get('task') != V3_TASK or tuple(v1_doc.get('trained_on', ())) != TRAINING_TICKERS:
        raise ValueError('Invalid V1 portable source model')
    v1_dst = out_dir / 'v1_2000_portable.json'
    v1_dst.write_bytes(v1_src.read_bytes())

    with threadpool_limits(limits=1):
        frame_126_raw, frame_ext_raw, calendar, cal_ext, core50, held, dom_raw, val_raw, fsh_raw, actions_all = _build_full_panels(v7_root)
        frame_126, frame_ext = _attach_v7_joint(frame_126_raw, frame_ext_raw, dom_raw, val_raw, fsh_raw, actions_all)
        test_start = pd.Timestamp(test_start_str)
        ev_sample = frame_ext.loc[frame_ext['date'].eq(frame_ext['date'].max())].copy()

        # 2. Fit & export New V2 (20:00 V7 Pyramid across all 4 horizons: 1, 5, 10, 30)
        v2_ensembles = {h: V7PyramidEnsemble.fit(frame_126, calendar, test_start, horizon=h) for h in HORIZONS}
        v2_doc = export_portable_v7(
            v2_ensembles,
            task=V7_TASK_2000,
            cutoff_label='20:00',
            metadata=dict(trained_prior_to=test_start_str, strategy_role='new_v2_2000_v7_pyramid'),
        )
        v2_path = save_portable_v7(v2_doc, out_dir / 'v2_v7_2000_portable.json.gz')
        v2_reloaded = load_portable_v7(v2_path)
        v2_pred_port = predict_portable_v7(v2_reloaded, ev_sample)
        v2_parity = {}
        for h in HORIZONS:
            live_p = v2_ensembles[h].predict_proba(ev_sample)
            port_p = v2_pred_port.loc[v2_pred_port['horizon'].eq(h), 'probability_up'].to_numpy(dtype=float)
            diff = float(np.max(np.abs(live_p - port_p)))
            if diff > 1e-10:
                raise ValueError(f'V2 portable parity failed on H={h}: max_abs_diff={diff}')
            v2_parity[str(h)] = diff

        # 3. Build strictly causal T+1 08:30 panel for New V3 T+1 (ST__B)
        A = Path('artifacts')
        D = A / 'horizon-next/history-acquisition-20261207'
        fut_all, apply_overnight = historical_overnight(calendar, cal_ext, dom_raw)

        f126_0830 = apply_overnight(frame_126)
        cfg_t1 = ComboConfig(use_futures_struct=True, formulation='student_t_hurdle', use_evening=True)
        suite_t1 = fit_combo_suite(f126_0830, calendar, test_start, cfg_t1)
        v3_t1_doc = export_portable_v3(
            {h: [('ST__B_0830', suite_t1, 1.0)] for h in HORIZONS},
            metadata=dict(trained_prior_to=test_start_str, strategy_role='new_v3_0830_t1_st_b', cutoff_label='08:30'),
        )
        v3_t1_path = out_dir / 'v3_t1_0830_portable.json'
        v3_t1_path.write_bytes(encoded(v3_t1_doc))
        ev_0830 = apply_overnight(ev_sample)
        live_t1 = predict_combo_suite(suite_t1, ev_0830, horizons=(1,))
        port_t1 = predict_portable_v3(json.loads(v3_t1_path.read_bytes()), ev_0830)
        port_t1 = port_t1.loc[port_t1['horizon'].eq(1)].reset_index(drop=True)
        m_t1 = live_t1.merge(port_t1, on=['date', 'ticker', 'horizon'], suffixes=('_live', '_port'))
        t1_diff = float(np.max(np.abs(m_t1['probability_up_live'] - m_t1['probability_up_port'])))
        if t1_diff > 1e-10:
            raise ValueError(f'V3 T+1 08:30 portable parity failed: max_abs_diff={t1_diff}')

        # 4. Fit & export New V3 Long-Horizons (Clean Unified-08:30 V7 Pyramid for H in {5, 10, 30})
        dom_0830 = dom_raw.copy()
        dom_0830['available_utc'] = pd.to_datetime(dom_0830['available_utc'], utc=True) - pd.Timedelta(hours=12, minutes=30)
        f126_v7_08, fext_v7_08 = _attach_v7_joint(frame_126_raw, frame_ext_raw, dom_0830, val_raw, fsh_raw, actions_all)
        v3_v7_ens = {h: V7PyramidEnsemble.fit(f126_v7_08, calendar, test_start, horizon=h) for h in (5, 10, 30)}
        v3_v7_doc = export_portable_v7(
            v3_v7_ens,
            task=V7_TASK_0830,
            cutoff_label='08:30',
            metadata=dict(trained_prior_to=test_start_str, strategy_role='new_v3_0830_clean_v7_long'),
        )
        v3_v7_path = save_portable_v7(v3_v7_doc, out_dir / 'v3_v7_0830_portable.json.gz')
        v3_v7_reloaded = load_portable_v7(v3_v7_path)
        ev_v7_08 = fext_v7_08.loc[fext_v7_08['date'].eq(fext_v7_08['date'].max())].copy()
        v3_v7_pred = predict_portable_v7(v3_v7_reloaded, ev_v7_08, horizons=(5, 10, 30))
        v3_parity = {'1': t1_diff}
        for h in (5, 10, 30):
            live_p = v3_v7_ens[h].predict_proba(ev_v7_08)
            port_p = v3_v7_pred.loc[v3_v7_pred['horizon'].eq(h), 'probability_up'].to_numpy(dtype=float)
            diff = float(np.max(np.abs(live_p - port_p)))
            if diff > 1e-10:
                raise ValueError(f'V3 V7 08:30 portable parity failed on H={h}: max_abs_diff={diff}')
            v3_parity[str(h)] = diff

        # 5. Export compact 3-year warmup parquets (>= 2023-06-01 so 504d rolling z-scores are 100% full!)
        w_start = pd.Timestamp('2023-06-01')
        w_utc = pd.Timestamp('2023-06-01', tz='UTC')

        # Global macro (yield curve + FX + US indices + AVGO)
        dom_sub = dom_raw.copy()
        dom_sub['available_utc'] = pd.to_datetime(dom_sub['available_utc'], utc=True)
        dom_sub = dom_sub.loc[dom_sub['available_utc'].ge(w_utc)].copy()
        dom_sub.to_parquet(warmup_dir / 'global_macro.parquet', index=False)

        # Valuation & Foreign Shareholding
        val_sub = val_raw.copy()
        val_sub['date'] = pd.to_datetime(val_sub['date'])
        val_sub.loc[val_sub['date'].ge(w_start)].to_parquet(warmup_dir / 'valuation.parquet', index=False)

        fsh_sub = fsh_raw.copy()
        fsh_sub['date'] = pd.to_datetime(fsh_sub['date'])
        fsh_sub.loc[fsh_sub['date'].ge(w_start)].to_parquet(warmup_dir / 'shareholding.parquet', index=False)

        # SBL, Inst, TAIFEX, TXO skew, M2 YoY, Actions prior
        src_v5 = Path('artifacts/horizon-next/v5-goal-20261208/sources')
        sbl_sub = pd.read_parquet(src_v5 / 'sbl_balances.parquet')
        sbl_sub['date'] = pd.to_datetime(sbl_sub['date'])
        sbl_sub.loc[sbl_sub['date'].ge(w_start)].to_parquet(warmup_dir / 'sbl.parquet', index=False)

        from scripts.run_v7_optimization import _load_inst_all
        inst_all = _load_inst_all(A / 'institutional-flow-research-20261108/institutional_history.csv', D)
        inst_sub = inst_all.loc[inst_all['date'].ge(w_start)].copy()
        inst_piv = inst_sub.groupby(['date', 'ticker', 'party'])['net'].sum().unstack(fill_value=0.0).reset_index()
        inst_wide = inst_piv.rename(columns=dict(foreign='foreign_net', trust='trust_net', dealer='dealer_net'))
        for c in ('foreign_net', 'trust_net', 'dealer_net'):
            if c not in inst_wide.columns:
                inst_wide[c] = 0.0
        inst_wide['total_net'] = inst_wide['foreign_net'] + inst_wide['trust_net'] + inst_wide['dealer_net']
        inst_wide[['date', 'ticker', 'foreign_net', 'trust_net', 'dealer_net', 'total_net']].to_parquet(warmup_dir / 'inst.parquet', index=False)

        fut_sub = fut_all.loc[fut_all['trade_date'].ge(w_start) & fut_all['contract'].isin(('TX', 'TE', 'TF'))].copy()
        fut_sub.to_parquet(warmup_dir / 'taifex.parquet', index=False)

        # Daily M2 YoY & TXO skew from frame_126 + frame_ext
        m_all = pd.concat([
            frame_126[['date', 'f_macro_m2_yoy', 'f_txo_skew_10d']].drop_duplicates('date'),
            frame_ext[['date', 'f_macro_m2_yoy', 'f_txo_skew_10d']].drop_duplicates('date'),
        ], ignore_index=True).drop_duplicates('date', keep='last').sort_values('date')
        m_all = m_all.loc[m_all['date'].ge(w_start)]
        m_all[['date', 'f_macro_m2_yoy']].dropna().to_parquet(warmup_dir / 'm2_yoy.parquet', index=False)
        m_all[['date', 'f_txo_skew_10d']].dropna().to_parquet(warmup_dir / 'txo_skew.parquet', index=False)

        actions_all.to_parquet(warmup_dir / 'actions_prior.parquet', index=False)

    manifest = dict(
        exported_at=datetime.now(LOCAL).isoformat(),
        trained_prior_to=test_start_str,
        files={
            'v1_2000_portable.json': dict(sha256=_sha(v1_dst), bytes=v1_dst.stat().st_size),
            'v2_v7_2000_portable.json.gz': dict(sha256=_sha(v2_path), bytes=v2_path.stat().st_size),
            'v3_t1_0830_portable.json': dict(sha256=_sha(v3_t1_path), bytes=v3_t1_path.stat().st_size),
            'v3_v7_0830_portable.json.gz': dict(sha256=_sha(v3_v7_path), bytes=v3_v7_path.stat().st_size),
        },
        parity=dict(v2_max_abs_diff=v2_parity, v3_max_abs_diff=v3_parity),
    )
    (out_dir / 'release_manifest.json').write_bytes(encoded(manifest))
    return manifest


# ---------------------------------------------------------------------------
# 2. Protocol Staging, Loading & Systemd Unit Generation
# ---------------------------------------------------------------------------

def stage(
    root: Path,
    reference: Path,
    bundle_dir: Path,
    start: str,
    now: datetime,
) -> dict:
    """Freeze immutable Top-3 protocol & copy verified portable bundles + warmup into `root`."""
    formal_pin = _sha(reference / 'protocol.json')
    base = v1_ops.load_protocol(reference, formal_pin)
    calendar = base['market_calendar']
    if root.exists():
        raise ValueError(f'Runtime directory already exists: {root}')
    if start not in calendar:
        raise ValueError(f'Start date {start} not in official market_calendar')
    first = calendar.index(start)
    anchors = calendar[first:first + 126]
    if len(anchors) != 126:
        raise ValueError(f'Expected 126 scheduled anchors from {start}, got {len(anchors)}')

    required_models = (
        'v1_2000_portable.json',
        'v2_v7_2000_portable.json.gz',
        'v3_t1_0830_portable.json',
        'v3_v7_0830_portable.json.gz',
    )
    for name in required_models:
        if not (bundle_dir / name).is_file():
            raise ValueError(f'Missing required portable model bundle: {name}')

    # Validate model contracts before staging
    m_v1 = json.loads((bundle_dir / 'v1_2000_portable.json').read_bytes())
    m_v2 = load_portable_v7(bundle_dir / 'v2_v7_2000_portable.json.gz')
    m_v3_t1 = json.loads((bundle_dir / 'v3_t1_0830_portable.json').read_bytes())
    m_v3_v7 = load_portable_v7(bundle_dir / 'v3_v7_0830_portable.json.gz')
    for m in (m_v1, m_v2, m_v3_t1, m_v3_v7):
        if tuple(m.get('trained_on', ())) != TRAINING_TICKERS:
            raise ValueError('Portable bundle violates Fixed-10 training universe contract')
    if m_v1.get('task') != V3_TASK or m_v2.get('task') != V7_TASK_2000 or m_v3_v7.get('task') != V7_TASK_0830:
        raise ValueError('Portable bundle task mismatch')

    root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=root.parent) as folder:
        staged = Path(folder) / 'runtime'
        staged.mkdir(mode=0o700, parents=True)
        models_dir = staged / 'models'
        models_dir.mkdir(mode=0o700, parents=True)
        model_hashes = {}
        for name in required_models:
            dst = models_dir / name
            immutable_write(dst, (bundle_dir / name).read_bytes())
            model_hashes[name] = _sha(dst)

        if (bundle_dir / 'warmup').is_dir():
            shutil.copytree(bundle_dir / 'warmup', staged / 'warmup')
            os.chmod(staged / 'warmup', 0o700)

        protocol = dict(
            task=TOP3_TASK,
            cohort_start=start,
            strategies=list(STRATEGIES),
            trained_on=list(TRAINING_TICKERS),
            frozen_at=now.isoformat(),
            market_calendar=calendar,
            anchors=anchors,
            targets=schedules(calendar, anchors),
            model_sha256=model_hashes,
            warmup_prices_sha256=_sha(reference / 'warmup-history.parquet'),
            reference_pin=formal_pin,
        )
        immutable_write(staged / 'protocol.json', encoded(protocol))
        staged.rename(root)

    return dict(
        state='frozen',
        protocol_sha256=_sha(root / 'protocol.json'),
        cohort_start=start,
        last_anchor=anchors[-1],
        anchors=len(anchors),
        models=model_hashes,
    )


def load_protocol(root: Path, reference: Path, *, model_names=None) -> tuple[str, dict, dict]:
    proto_path = root / 'protocol.json'
    pin = _sha(proto_path)
    protocol = json.loads(proto_path.read_bytes())
    if (
        protocol.get('task') != TOP3_TASK
        or tuple(protocol.get('trained_on', ())) != TRAINING_TICKERS
        or _sha(reference / 'warmup-history.parquet') != protocol.get('warmup_prices_sha256')
        or protocol.get('targets') != schedules(protocol['market_calendar'], protocol['anchors'])
    ):
        raise ValueError('Top-3 protocol or warmup fingerprint mismatch')
    for name in protocol['model_sha256'] if model_names is None else model_names:
        expected_sha = protocol['model_sha256'][name]
        if _sha(root / 'models' / name) != expected_sha:
            raise ValueError(f'Model SHA-256 mismatch for {name}')
    v1_proto = v1_ops.load_protocol(reference, protocol['reference_pin'])
    return pin, protocol, v1_proto


def stage_transfers(root: Path, archive: Path, pin: str, protocol: dict, first: str, now: datetime):
    """Freeze a separate transfer policy against the already deployed models."""
    dest = root / 'transfer'
    if dest.exists() or first not in protocol['anchors'] or now >= _snapshot_2000(first):
        raise ValueError('Transfers must start on an unissued anchor before its cutoff')
    archived = json.loads((archive / 'protocol.json').read_bytes())
    if tuple(archived['symbols']) != TRANSFER_SYMBOLS:
        raise ValueError('Unexpected archived transfer symbols')
    with TemporaryDirectory(dir=root) as folder:
        staged = Path(folder) / 'transfer'
        index = {}
        for name, expected in archived['index_warmup'].items():
            source = archive / 'warmup' / name
            if not re.fullmatch(r'\d{6}\.json', name) or _sha(source) != expected:
                raise ValueError('Archived index history fingerprint mismatch')
            relative = f'warmup/{name}'
            immutable_write(staged / relative, source.read_bytes())
            index[relative] = expected
        for source in sorted((archive / 'index').glob('[0-9]' * 8 + '.json')):
            session = datetime.strptime(source.stem, '%Y%m%d').date()
            if session.isoformat() < first:
                transfer.read_index(source, now, day=session)
                relative = f'index/{source.name}'
                immutable_write(staged / relative, source.read_bytes())
                index[relative] = _sha(staged / relative)
        body = encoded(dict(top3_pin=pin, first=first, symbols=TRANSFER_SYMBOLS, index=index,
                            frozen_at=now.isoformat()))
        immutable_write(staged / 'protocol.json', body)
        staged.rename(dest)
    return dict(first=first, symbols=TRANSFER_SYMBOLS, index_receipts=len(index), pin=digest(body))


def load_transfers(root: Path, pin: str, protocol: dict) -> dict | None:
    folder = root / 'transfer'
    path = folder / 'protocol.json'
    if not path.is_file():
        return None
    body = path.read_bytes()
    policy = json.loads(body)
    if (policy['top3_pin'] != pin or tuple(policy['symbols']) != TRANSFER_SYMBOLS
            or policy['first'] not in protocol['anchors']
            or datetime.fromisoformat(policy['frozen_at']) >= _snapshot_2000(policy['first'])
            or any(not re.fullmatch(r'(?:warmup/\d{6}|index/\d{8})\.json', name)
                   or _sha(folder / name) != sha for name, sha in policy['index'].items())):
        raise ValueError('Transfer policy or its pinned inputs differ')
    return dict(policy, pin=digest(body))


def _index_observations(root: Path, day: str, as_of: datetime) -> dict:
    folder = root / 'transfer'
    anchor = date.fromisoformat(day)
    observations = {}
    for path in sorted((folder / 'warmup').glob('??????.json')):
        values, _ = transfer.read_index(path, as_of)
        observations.update({d: transfer.index_row(d, p, as_of) for d, p in values.items() if d < anchor})
    for path in sorted((folder / 'index').glob('????????.json')):
        if path.stem > day.replace('-', ''):
            continue
        d = datetime.strptime(path.stem, '%Y%m%d').date()
        values, stamp = transfer.read_index(path, as_of, day=d)
        if values:
            row = transfer.index_row(d, values[d], as_of, receipt=stamp)
            if d == anchor:
                row['available_at'] = stamp
            observations[d] = row
    return observations


def generate_units(
    root: Path,
    reference: Path,
    app: Path,
    python: Path,
    credential: Path,
    formal: dict,
) -> dict[str, str]:
    """Generate 9 clean, hardened systemd service+timer pairs for New V1 / V2 / V3."""
    for p in (root, reference, app, python, credential):
        if not re.fullmatch(r'/[A-Za-z0-9._/-]+', str(p)):
            raise ValueError(f'Untrusted systemd path: {p}')

    cal = formal['market_calendar']
    anchors = formal['anchors']
    next_days = sorted({d for a in anchors if (d := _next_session(cal, a)) is not None})
    due = sorted(str(d) for d in _due_dates(formal, '9999-12-31'))

    def _service(desc: str, cmd: str, timeout: int, *, read_write: bool = True, with_cred: bool = False) -> str:
        rw_line = f'ReadWritePaths={root}\n' if read_write else ''
        cred_line = f'LoadCredential=site:{credential}\n' if with_cred else ''
        return f'''[Unit]
Description={desc}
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
{rw_line}{cred_line}ExecStart={python} -m scripts.operate_top3_paper --root {root} --reference {reference} {cmd}
TimeoutStartSec={timeout}
'''

    jobs = [
        # Pre-open T+1 pipeline for New V3 (08:30)
        ('night-close', '0050 Top-3 V3 05:00 night close capture', 'collect-night-close', next_days, ('04:56:00', '05:05:00'), 45, True, False),
        ('preopen', '0050 Top-3 pre-open US/roster/night collect', 'collect-preopen', sorted(set(anchors) | set(next_days)), ('08:15:30', '08:19:30'), 90, True, False),
        ('v3-forecast', '0050 Top-3 V3 08:30 pre-open forecast', 'forecast --strategy v3', next_days, ('08:23:00', '08:26:30'), 270, True, False),
        # Evening T pipeline for New V1 & New V2 (20:00)
        ('aux', '0050 Top-3 evening auxiliary feeds collect', 'collect-aux', anchors, ('19:36:00', '19:41:00'), 160, True, False),
        ('evening-night', '0050 Top-3 evening TAIFEX MIS night open capture', 'collect-evening-night', anchors, ('19:46:30', '19:48:30'), 40, True, False),
        ('v1-forecast', '0050 Top-3 V1 20:00 structural forecast', 'forecast --strategy v1', anchors, ('19:51:30', '19:56:00'), 120, True, False),
        ('v2-forecast', '0050 Top-3 V2 20:00 V7 pyramid forecast', 'forecast --strategy v2', anchors, ('19:53:30', '19:57:00'), 180, True, False),
        # Settlement & Showcase Site Sync (all 3 strategies)
        ('settle', '0050 Top-3 V1/V2/V3 settlement', 'settle', due, ('08:31:30', '16:33:00', '18:50:00', '20:05:00'), 180, True, False),
        ('publish', '0050 Top-3 V1/V2/V3 showcase site publish', 'publish', due, ('08:35:00', '16:42:00', '18:58:00', '20:10:00'), 120, False, True),
    ]

    result: dict[str, str] = {}
    for name, desc, cmd, dates, clocks, limit, rw, cred in jobs:
        unit = PREFIX + name
        result[unit + '.service'] = _service(desc, cmd, limit, read_write=rw, with_cred=cred)
        result[unit + '.timer'] = timer(f'top3 {name}', dates, clocks)
    return result


# ---------------------------------------------------------------------------
# 3. Live Public Feed Collection (Evening + Pre-Open)
# ---------------------------------------------------------------------------

def _sync_shared_membership_and_bars(root: Path, reference: Path, dates: set[date], today: date):
    for d in sorted(dates):
        ds = d.isoformat()
        src_m = reference / 'membership' / ds
        if src_m.is_dir():
            for p in sorted(src_m.glob('[a-f0-9]' * 64 + '.json')):
                dst = root / 'membership' / ds / p.name
                if not dst.exists():
                    immutable_write(dst, p.read_bytes())
        name = f'{d:%Y%m%d}.json'
        src_b = reference / 'market' / name
        dst_b = root / 'market' / name
        if src_b.is_file() and not dst_b.exists():
            immutable_write(dst_b, src_b.read_bytes())
        elif not dst_b.exists() and d <= today:
            try:
                v1_ops.fetch_bars(root / 'market', d)
            except Exception:
                pass


def _capture_taifex_mis(root: Path, subdir: str, key_day: str) -> dict:
    captured: dict[str, dict] = {}
    for cid in ('TXF', 'EXF'):
        try:
            raw, stamp = _http_post_bounded(
                TAIFEX_MIS_URL,
                dict(MarketType='1', SymbolType='F', KindID='1', CID=cid, ExpireMonth='', RowSize='全部', PageNo='', SortColumn='', AscDesc='A'),
            )
            captured[cid] = dict(received_at=stamp.isoformat(), raw_json=raw.decode('utf-8'))
        except Exception as err:
            captured[cid] = dict(error=type(err).__name__)
    body = encoded(dict(day=key_day, captured_at=datetime.now(LOCAL).isoformat(), quotes=captured))
    immutable_write(root / subdir / key_day / f'mis-{digest(body)[:12]}.json', body)
    ok_cids = [k for k, v in captured.items() if 'raw_json' in v]
    return dict(night='taifex_mis' if ok_cids else 'unavailable', contracts=ok_cids)


def _capture_yahoo_bundle(root: Path, subdir: str, key_day: str) -> str:
    payloads: dict[str, str] = {}
    for sym in YAHOO_ALL_SYMBOLS:
        try:
            raw, _ = _http_get_bounded(YAHOO_CHART_URL.format(symbol=sym), max_bytes=500_000, timeout=(4, 8))
            payloads[sym] = raw.decode('utf-8')
        except Exception:
            continue
    if payloads:
        stamp = datetime.now(LOCAL)
        body = encoded(dict(day=key_day, received_at=stamp.isoformat(), symbols=payloads))
        immutable_write(root / subdir / f'{key_day}-{digest(body)[:12]}.json', body)
        return f'ok:{len(payloads)}/{len(YAHOO_ALL_SYMBOLS)}'
    return 'unavailable'


def collect_night_close(root: Path, formal: dict, now: datetime) -> dict:
    """Capture completed 05:00 TAIFEX night close on T+1 morning for anchor T."""
    today = now.astimezone(LOCAL).date().isoformat()
    anchor = _prev_session(formal['market_calendar'], today)
    if anchor is None:
        return {'state': 'off_calendar'}
    return {'anchor': anchor, **_capture_taifex_mis(root, 'night_close', anchor)}


def collect_preopen(root: Path, reference: Path, formal: dict, now: datetime) -> dict:
    """Run at 08:16/08:20 on trading day: fetch US 06:00 close, retry night close, and fetch today's roster."""
    today = now.astimezone(LOCAL).date().isoformat()
    cal = formal['market_calendar']
    status: dict[str, Any] = {'today': today}

    # 1. Roster for today (if today is a declared session)
    if today in formal['targets']:
        _sync_shared_membership_and_bars(root, reference, {date.fromisoformat(today)}, now.astimezone(LOCAL).date())
        if v2_ops.roster(root, formal, today) is None:
            try:
                v1_ops.membership.fetch(root / 'membership', cal)
            except Exception:
                pass
        status['roster'] = 'verified' if v2_ops.roster(root, formal, today) is not None else 'pending'

    # 2. Pre-open US 06:00 close + TAIFEX night close retry for prior anchor T
    anchor = _prev_session(cal, today)
    if anchor is not None and anchor in formal['targets']:
        status['anchor'] = anchor
        status['macro_preopen'] = _capture_yahoo_bundle(root, 'macro_preopen', anchor)
        nc_dir = root / 'night_close' / anchor
        has_nc = nc_dir.is_dir() and any(nc_dir.glob('mis-*.json'))
        if not has_nc:
            status['night_close_retry'] = _capture_taifex_mis(root, 'night_close', anchor)['night']
        else:
            status['night_close_retry'] = 'already_captured'
    return status


def collect_aux(root: Path, reference: Path, formal: dict, now: datetime, *, backfill_days: int = 8) -> dict:
    """Collect evening TWSE/TAIFEX/Yahoo feeds for V1 and V2 (strictly T-1 for TWSE institutional/val/fshr/SBL)."""
    day = now.astimezone(LOCAL).date().isoformat()
    status: dict[str, Any] = {'day': day}
    _sync_shared_membership_and_bars(root, reference, {date.fromisoformat(day)}, now.astimezone(LOCAL).date())

    # 1. Ex-rights pre-announcement (TWSE TWT48U)
    _, action_sha = preview((root / 'factors',), day)
    if action_sha is not None:
        status['cash'] = 'shared'
    else:
        try:
            collect_actions(root, formal, now)
            status['cash'] = 'collected'
        except Exception as err:
            status['cash'] = f'unavailable:{type(err).__name__}'

    # 2. TAIFEX OpenAPI DailyMarketReportFut
    try:
        raw_tf, stamp = _http_get_bounded(TAIFEX_OPENAPI_URL, max_bytes=4_000_000)
        parsed_tf = parse_taifex_openapi_fut(raw_tf)
        if not parsed_tf.empty:
            rep_day = str(parsed_tf['trade_date'].max().date())
            out_file = root / 'taifex' / f'{rep_day}-{digest(raw_tf)[:12]}.json'
            if not out_file.exists():
                immutable_write(out_file, encoded(dict(received_at=stamp.isoformat(), trade_date=rep_day, raw_json=raw_tf.decode('utf-8'))))
            status['taifex_daily'] = f'ok:{rep_day}:{len(parsed_tf)}'
        else:
            status['taifex_daily'] = 'empty'
    except Exception as err:
        status['taifex_daily'] = f'unavailable:{type(err).__name__}'

    # 3. Strictly T-1 trailing TWSE feeds (T86, MI_MARGN, BWIBBU_d, MI_QFIIS, TWT93U)
    cal = formal['market_calendar']
    past_sessions = [d for d in cal if d < day][-backfill_days:]
    feeds = [
        ('flow', TWSE_T86_URL, parse_twse_t86),
        ('margin', TWSE_MARGIN_URL, parse_twse_margin),
        ('valuation', TWSE_BWIBBU_URL, parse_twse_bwibbu),
        ('shareholding', TWSE_QFIIS_URL, parse_twse_qfiis),
        ('sbl', TWSE_TWT93U_URL, parse_twse_twt93u),
    ]
    for folder, url_tmpl, parser_fn in feeds:
        ok_cnt = 0
        for prev_day in past_sessions:
            compact = prev_day.replace('-', '')
            fp = root / folder / f'{compact}.json'
            if not fp.is_file():
                try:
                    raw, stamp = _http_get_bounded(url_tmpl.format(compact=compact), max_bytes=3_500_000, timeout=(5, 12))
                    if not parser_fn(raw, prev_day).empty:
                        immutable_write(fp, encoded(dict(date=prev_day, received_at=stamp.isoformat(), raw_json=raw.decode('utf-8'))))
                except Exception:
                    pass
            if fp.is_file():
                ok_cnt += 1
        status[f'{folder}_lag_days'] = ok_cnt

    # 4. Yahoo Finance PIT macro + yield-curve bundle
    status['macro'] = _capture_yahoo_bundle(root, 'macro', day)
    return status


def collect_evening_night(root: Path, day: str, now: datetime) -> dict:
    """Capture TAIFEX MIS 15:00 evening open strictly before 19:50 snapshot."""
    local_now = now.astimezone(LOCAL)
    if not (15 <= local_now.hour < 20) or local_now >= snapshot(day):
        return {'night': 'outside_snapshot'}
    return _capture_taifex_mis(root, 'night', day)


# ---------------------------------------------------------------------------
# 4. Feature Assembly & Inference for New V1, New V2, New V3
# ---------------------------------------------------------------------------

def _load_prices_and_calendar(
    root: Path,
    reference: Path,
    protocol: dict,
    day: str,
    tickers: list[str],
    cutoff_as_of: datetime,
    *,
    include_transfers: bool = False,
) -> tuple[pd.DataFrame, pd.DatetimeIndex, dict]:
    session = date.fromisoformat(day)
    market, receipts = bar_receipts(root / 'market', [session])
    receipt = receipts.get(session)
    if receipt is None or datetime.fromisoformat(receipt['received_at']) > cutoff_as_of:
        raise ValueError(f'Official same-session close for {day} is unavailable at cutoff')

    candidates = sorted(set((*tickers, *TRAINING_TICKERS, '0050',
                             *(TRANSFER_SYMBOLS if include_transfers else ()))))
    old = pd.read_parquet(
        reference / 'warmup-history.parquet',
        columns=[*PRICE_FIELDS, 'retrieved_at'],
        filters=[('ticker', 'in', candidates)],
    )
    old['retrieved_at'] = _timestamps(old['retrieved_at'], 'retrieved_at')
    old = old.loc[old['retrieved_at'].le(cutoff_as_of) & old['date'].lt(pd.Timestamp(day)), PRICE_FIELDS].copy()

    bar_rows = [
        row
        for source in sorted((root / 'market').glob('????????.json'))
        if source.stem <= day.replace('-', '')
        for row in v1_ops.observed_bars(source, set(candidates), cutoff_as_of)
    ]
    actual = pd.DataFrame(bar_rows, columns=PRICE_FIELDS)
    if not actual['date'].eq(pd.Timestamp(day)).any():
        raise ValueError(f'No actual TWSE daily bar for {day}')

    data = pd.concat([old, actual], ignore_index=True).drop_duplicates(['date', 'ticker'], keep='last')
    data['available_at'] = _timestamps(data['available_at'], 'available_at')
    data['adj_close'] = data['close']

    historical_cal = observed_market_sessions(old)
    tail_cal = pd.DatetimeIndex([v for v in protocol['market_calendar'] if str(historical_cal[-1].date()) < v <= day])
    calendar = historical_cal.append(tail_cal)
    closes = {sym: vals[1] for sym, vals in market[session].items() if sym in tickers and is_price(vals[1])}
    if include_transfers:
        index = _index_observations(root, day, cutoff_as_of)
        index_rows = [index[d] for d in calendar.date if d in index]
        if index_rows:
            data = pd.concat([data.loc[data['ticker'].ne(MARKET_INDEX)], pd.DataFrame(index_rows)],
                             ignore_index=True)
            data['available_at'] = _timestamps(data['available_at'], 'available_at')
        closes.update({s: market[session][s][1] for s in TRANSFER_SYMBOLS
                       if s != MARKET_INDEX and s in market[session] and is_price(market[session][s][1])})
    meta = dict(prices_sha256=receipt['sha256'], price_receipt_at=receipt['received_at'], observed_price_rows=len(closes), closes=closes)
    return data, calendar, meta


def _load_cash_map(root: Path, protocol: dict, day: str, closes: dict[str, float], horizons: tuple[int, ...]) -> tuple[dict, dict, str | None, str]:
    try:
        events, action_sha = preview((root / 'factors',), day)
        action_state = 'received' if action_sha is not None else 'missing'
    except (ValueError, KeyError, TypeError, OSError):
        events, action_sha, action_state = [], None, 'invalid_receipt'
    cash_map: dict[tuple[pd.Timestamp, str, int], float] = {}
    cash_slots: dict[str, int] = {}
    day_ts = pd.Timestamp(day)
    day_targets = protocol['targets'][day]
    for h in horizons:
        yields = compute_cash_yields(events, day, day_targets[str(h)], closes)
        cash_slots[str(h)] = len(yields)
        for tk, yval in yields.items():
            if np.isfinite(yval) and yval > 0.0:
                cash_map[(day_ts, tk, h)] = float(yval)
    return cash_map, cash_slots, action_sha, action_state


def _load_taifex_and_mis(root: Path, day: str, as_of: datetime, *, night_subdir: str = 'night', use_night_close: bool = False):
    tf_parts = []
    if (root / 'warmup' / 'taifex.parquet').is_file():
        tf_parts.append(pd.read_parquet(root / 'warmup' / 'taifex.parquet'))
    if (root / 'taifex').is_dir():
        for fp in sorted((root / 'taifex').glob('*.json')):
            try:
                doc = json.loads(fp.read_bytes())
                if datetime.fromisoformat(doc['received_at']) <= as_of:
                    tf_parts.append(parse_taifex_openapi_fut(doc['raw_json'].encode('utf-8')))
            except Exception:
                continue
    taifex_df = pd.concat(tf_parts, ignore_index=True).drop_duplicates(['trade_date', 'contract', 'expiry', 'session'], keep='last') if tf_parts else None

    reg_close_map: dict[str, float] = {}
    if taifex_df is not None and not taifex_df.empty:
        day_ts = pd.Timestamp(day)
        sub_reg = taifex_df.loc[taifex_df['trade_date'].eq(day_ts) & taifex_df['session'].eq('regular') & taifex_df['expiry'].ge(day[:7].replace('-', ''))]
        for code in ('TX', 'TE'):
            c_rows = sub_reg.loc[sub_reg['contract'].eq(code)].sort_values('expiry')
            if not c_rows.empty:
                reg_close_map[code] = float(c_rows.iloc[0]['close'])

    ev_info: dict[str, Any] = dict(state='missing', tx_val=None, te_val=None)
    ev_df = None
    night_dir = root / night_subdir / day
    if night_dir.is_dir():
        best_tx, best_te = None, None
        for fp in sorted(night_dir.glob('mis-*.json')):
            try:
                doc = json.loads(fp.read_bytes())
                qmap = doc.get('quotes', {})
                for cid, code in (('TXF', 'TX'), ('EXF', 'TE')):
                    entry = qmap.get(cid, {})
                    if 'raw_json' not in entry or datetime.fromisoformat(entry['received_at']) > as_of:
                        continue
                    ref_px = reg_close_map.get(code, np.nan)
                    if not np.isfinite(ref_px):
                        tmp_doc = json.loads(entry['raw_json'])
                        for q in tmp_doc.get('RtData', {}).get('QuoteList', []):
                            if re.fullmatch(rf'^{cid}[A-L][0-9]-M$', str(q.get('SymbolID', '')).strip()):
                                try:
                                    ref_px = float(str(q.get('CRefPrice', '')).replace(',', ''))
                                except ValueError:
                                    ref_px = np.nan
                                break
                    parsed = parse_taifex_mis_night_full(entry['raw_json'].encode('utf-8'), cid, ref_px, day)
                    if parsed is not None:
                        if code == 'TX':
                            best_tx = parsed
                        else:
                            best_te = parsed
            except Exception:
                continue
        if best_tx is not None or best_te is not None:
            field_key = 'latest_ret' if use_night_close else 'evening_open_ret'
            tx_v = best_tx[field_key] if best_tx else np.nan
            te_v = best_te[field_key] if best_te else np.nan
            row_ev = dict(
                date=pd.Timestamp(day),
                f_evening_tx_open=tx_v,
                f_evening_te_open=te_v,
                f_evening_te_minus_tx=(te_v - tx_v) if (np.isfinite(tx_v) and np.isfinite(te_v)) else np.nan,
            )
            if use_night_close:
                row_ev['f_prev_tx_night_ret'] = best_tx['night_drift_ret'] if best_tx else np.nan
                row_ev['f_prev_te_night_ret'] = best_te['night_drift_ret'] if best_te else np.nan
            ev_df = pd.DataFrame([row_ev])
            ev_info = dict(
                state='taifex_mis',
                tx_val=float(tx_v) if np.isfinite(tx_v) else None,
                te_val=float(te_v) if np.isfinite(te_v) else None,
            )
    return taifex_df, ev_df, ev_info


def _load_macro_raw_map(root: Path, day: str, as_of: datetime, *, subdir: str = 'macro') -> dict[str, bytes]:
    folder = root / subdir
    if not folder.is_dir():
        return {}
    cands = []
    for fp in sorted(folder.glob('*.json')):
        try:
            doc = json.loads(fp.read_bytes())
            rec = datetime.fromisoformat(doc['received_at'])
            if rec <= as_of and doc.get('day', '') <= day:
                cands.append((rec, doc))
        except Exception:
            continue
    if not cands:
        return {}
    _, latest = max(cands, key=lambda x: x[0])
    return {k: v.encode('utf-8') for k, v in latest.get('symbols', {}).items()}


def _load_lagged_tables(root: Path, day: str, as_of: datetime):
    def _load_feed(folder: str, warmup_name: str, parser_fn):
        parts = []
        wp = root / 'warmup' / warmup_name
        if wp.is_file():
            wdf = pd.read_parquet(wp)
            wdf['date'] = pd.to_datetime(wdf['date']).astype('datetime64[ns]')
            parts.append(wdf.loc[wdf['date'].lt(pd.Timestamp(day))])
        fdir = root / folder
        if fdir.is_dir():
            for fp in sorted(fdir.glob('????????.json')):
                try:
                    doc = json.loads(fp.read_bytes())
                    if doc['date'] < day and datetime.fromisoformat(doc['received_at']) <= as_of:
                        parsed = parser_fn(doc['raw_json'].encode('utf-8'), doc['date'])
                        if not parsed.empty:
                            parts.append(parsed)
                except Exception:
                    continue
        return pd.concat(parts, ignore_index=True) if parts else None

    t86_df = _load_feed('flow', 'inst.parquet', parse_twse_t86)
    mg_df = _load_feed('margin', 'margin_none.parquet', parse_twse_margin)
    val_df = _load_feed('valuation', 'valuation.parquet', parse_twse_bwibbu)
    fsh_df = _load_feed('shareholding', 'shareholding.parquet', parse_twse_qfiis)
    sbl_df = _load_feed('sbl', 'sbl.parquet', parse_twse_twt93u)
    return t86_df, mg_df, val_df, fsh_df, sbl_df


def _load_global_macro(root: Path, day: str, as_of: datetime, *, macro_subdir: str = 'macro') -> tuple[pd.DataFrame | None, int]:
    parts = []
    wp = root / 'warmup' / 'global_macro.parquet'
    if wp.is_file():
        wdf = pd.read_parquet(wp)
        wdf['available_utc'] = pd.to_datetime(wdf['available_utc'], utc=True).astype('datetime64[ns, UTC]')
        parts.append(wdf.loc[wdf['available_utc'].le(pd.Timestamp(as_of.astimezone(timezone.utc)))])
    raw_map = _load_macro_raw_map(root, day, as_of, subdir=macro_subdir)
    if not raw_map and macro_subdir != 'macro':
        raw_map = _load_macro_raw_map(root, day, as_of, subdir='macro')
    if raw_map:
        live_bars = parse_yahoo_domain_bars(raw_map, as_of_utc=as_of.astimezone(timezone.utc))
        if not live_bars.empty:
            parts.append(live_bars)
    if not parts:
        return None, 0
    out = pd.concat(parts, ignore_index=True).sort_values(['symbol', 'available_utc']).drop_duplicates(['symbol', 'available_utc'], keep='last')
    return out, len(raw_map)


def _pad_tickers(latest: pd.DataFrame, day: str, tickers: list[str]) -> pd.DataFrame:
    if len(latest) == len(tickers):
        return latest
    present = set(latest['ticker'])
    missing = pd.DataFrame([dict(date=pd.Timestamp(day), ticker=tk) for tk in tickers if tk not in present])
    return pd.concat([latest, missing], ignore_index=True)


def generate_strategy(
    strategy: str,
    root: Path,
    reference: Path,
    protocol: dict,
    day: str,
    verified: dict,
    *,
    as_of: datetime | None = None,
    transfer_policy: dict | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, float], dict]:
    """Generate 200 finite probabilities for strategy in {'v1', 'v2', 'v3'} on anchor `day`."""
    if strategy not in STRATEGIES:
        raise ValueError(f'Unknown strategy: {strategy}')
    cal = protocol['market_calendar']
    nxt = _next_session(cal, day)
    if strategy == 'v3':
        if nxt is None:
            raise ValueError(f'No next trading session after anchor {day} for V3')
        cutoff_as_of = as_of or _snapshot_0830(nxt)
    else:
        cutoff_as_of = as_of or _snapshot_2000(day)

    tickers = list(verified['tickers'])
    data, calendar, price_meta = _load_prices_and_calendar(
        root, reference, protocol, day, tickers, cutoff_as_of, include_transfers=transfer_policy is not None,
    )
    closes = price_meta.pop('closes')
    eligible_transfers = []
    if transfer_policy is not None:
        transfer_prices = data.loc[data['date'].eq(pd.Timestamp(day)) & data['ticker'].isin(TRANSFER_SYMBOLS)]
        eligible = set(transfer_prices['ticker']) & (set(closes) | {MARKET_INDEX})
        eligible_transfers = [s for s in TRANSFER_SYMBOLS if s in eligible]
        tickers.extend(s for s in eligible_transfers if s not in tickers)

    if strategy == 'v1':
        taifex_df, ev_df, ev_info = _load_taifex_and_mis(root, day, cutoff_as_of, night_subdir='night', use_night_close=False)
        t86_df, mg_df, _, _, _ = _load_lagged_tables(root, day, cutoff_as_of)
        if t86_df is not None and 'party' in t86_df.columns and 'net' in t86_df.columns:
            # Convert warmup long-form inst table to V3 wide format (foreign_net, trust_net, dealer_net)
            piv = t86_df.groupby(['date', 'ticker', 'party'])['net'].sum().unstack(fill_value=0.0).reset_index()
            t86_df = piv.rename(columns=dict(foreign='foreign_net', trust='trust_net', dealer='dealer_net'))
            for c in ('foreign_net', 'trust_net', 'dealer_net'):
                if c not in t86_df.columns:
                    t86_df[c] = 0.0
            t86_df['total_net'] = t86_df['foreign_net'] + t86_df['trust_net'] + t86_df['dealer_net']
        raw_map = _load_macro_raw_map(root, day, cutoff_as_of, subdir='macro')
        macro_v3 = parse_yahoo_macro(raw_map, calendar, cutoff_as_of.astimezone(timezone.utc)) if raw_map else None

        panel = build_live_v3_frame(
            data, calendar, taifex_history=taifex_df, live_evening=ev_df,
            t86_history=t86_df, margin_history=mg_df, macro_history=macro_v3,
        )
        latest = _pad_tickers(panel.loc[panel['date'].eq(pd.Timestamp(day)) & panel['ticker'].isin(tickers)].copy(), day, tickers)
        cash_map, cash_slots, action_sha, action_state = _load_cash_map(root, protocol, day, closes, (5, 10))
        model_v1 = json.loads((root / 'models' / 'v1_2000_portable.json').read_bytes())
        pred_df = predict_portable_v3(model_v1, latest, cash_yields=cash_map)
        sources_info = dict(night=ev_info['state'], macro_symbols=len(raw_map))

    elif strategy == 'v2':
        taifex_df, ev_df, ev_info = _load_taifex_and_mis(root, day, cutoff_as_of, night_subdir='night', use_night_close=False)
        t86_df, _, val_df, fsh_df, sbl_df = _load_lagged_tables(root, day, cutoff_as_of)
        gmacro_df, macro_syms = _load_global_macro(root, day, cutoff_as_of, macro_subdir='macro')
        m2_df = pd.read_parquet(root / 'warmup' / 'm2_yoy.parquet') if (root / 'warmup' / 'm2_yoy.parquet').is_file() else None
        txo_df = pd.read_parquet(root / 'warmup' / 'txo_skew.parquet') if (root / 'warmup' / 'txo_skew.parquet').is_file() else None
        act_df = pd.read_parquet(root / 'warmup' / 'actions_prior.parquet') if (root / 'warmup' / 'actions_prior.parquet').is_file() else None

        panel = build_live_v7_frame(
            data, calendar, global_macro_df=gmacro_df, taifex_df=taifex_df,
            inst_df=t86_df, sbl_df=sbl_df, valuation_df=val_df, shareholding_df=fsh_df,
            actions_df=act_df, m2_yoy_df=m2_df, txo_skew_df=txo_df, live_evening=ev_df,
            cutoff_minutes_before_2000=10,
        )
        latest = _pad_tickers(panel.loc[panel['date'].eq(pd.Timestamp(day)) & panel['ticker'].isin(tickers)].copy(), day, tickers)
        cash_map, cash_slots, action_sha, action_state = _load_cash_map(root, protocol, day, closes, (1, 5, 10, 30))
        model_v2 = load_portable_v7(root / 'models' / 'v2_v7_2000_portable.json.gz')
        pred_df = predict_portable_v7(model_v2, latest, horizons=HORIZONS, cash_yields=cash_map)
        sources_info = dict(night='opening' if ev_info['state'] == 'taifex_mis' else 'price_only', macro_symbols=macro_syms)

    else:  # strategy == 'v3' (08:30 Pre-Open All-Weather Flagship)
        taifex_df, ev_df, ev_info = _load_taifex_and_mis(root, day, cutoff_as_of, night_subdir='night_close', use_night_close=True)
        # Part A: T+1 via 08:30 ST__B (full TAIFEX night close + completed US cash close)
        raw_pre = _load_macro_raw_map(root, day, cutoff_as_of, subdir='macro_preopen')
        if not raw_pre:
            raw_pre = _load_macro_raw_map(root, day, cutoff_as_of, subdir='macro')
        macro_v3 = parse_yahoo_macro(raw_pre, calendar, cutoff_as_of.astimezone(timezone.utc)) if raw_pre else None
        panel_t1 = build_live_v3_frame(data, calendar, taifex_history=taifex_df, live_evening=ev_df, macro_history=macro_v3)
        latest_t1 = _pad_tickers(panel_t1.loc[panel_t1['date'].eq(pd.Timestamp(day)) & panel_t1['ticker'].isin(tickers)].copy(), day, tickers)
        # Override T+1 US macro features with completed 06:00 US close if available
        gmacro_df, macro_syms = _load_global_macro(root, day, cutoff_as_of, macro_subdir='macro_preopen')
        if gmacro_df is not None and not gmacro_df.empty:
            for sym, target_cols in (
                ('^SOX', ('f_macro_smh_1d', 'f_macro_tsm_1d')),
                ('XLF', ('f_macro_spy_1d', 'f_macro_xlf_1d')),
                ('^VIX', ('f_macro_vix_1d',)),
                ('TWD=X', ('f_macro_usdtwd_1d',)),
            ):
                sg = gmacro_df.loc[gmacro_df['symbol'].eq(sym)].sort_values('available_utc')
                if len(sg) >= 2:
                    ret = float(np.clip(sg['close'].iloc[-1] / sg['close'].iloc[-2] - 1.0, -0.20, 0.20))
                    for tc in target_cols:
                        latest_t1[tc] = ret
        model_v3_t1 = json.loads((root / 'models' / 'v3_t1_0830_portable.json').read_bytes())
        pred_t1 = predict_portable_v3(model_v3_t1, latest_t1)
        pred_t1 = pred_t1.loc[pred_t1['horizon'].eq(1)].copy()

        # Part B: T+5 / T+10 / T+30 via Clean Unified-08:30 V7 Pyramid (fresh 06:00 US yield curve, zero night equity noise)
        t86_df, _, val_df, fsh_df, sbl_df = _load_lagged_tables(root, day, cutoff_as_of)
        m2_df = pd.read_parquet(root / 'warmup' / 'm2_yoy.parquet') if (root / 'warmup' / 'm2_yoy.parquet').is_file() else None
        txo_df = pd.read_parquet(root / 'warmup' / 'txo_skew.parquet') if (root / 'warmup' / 'txo_skew.parquet').is_file() else None
        act_df = pd.read_parquet(root / 'warmup' / 'actions_prior.parquet') if (root / 'warmup' / 'actions_prior.parquet').is_file() else None

        panel_v7 = build_live_v7_frame(
            data, calendar, global_macro_df=gmacro_df, taifex_df=taifex_df,
            inst_df=t86_df, sbl_df=sbl_df, valuation_df=val_df, shareholding_df=fsh_df,
            actions_df=act_df, m2_yoy_df=m2_df, txo_skew_df=txo_df, live_evening=None,
            cutoff_minutes_before_2000=-750,  # T+1 08:30 Asia/Taipei (= T 20:00 + 12h30m)
        )
        latest_v7 = _pad_tickers(panel_v7.loc[panel_v7['date'].eq(pd.Timestamp(day)) & panel_v7['ticker'].isin(tickers)].copy(), day, tickers)
        cash_map, cash_slots, action_sha, action_state = _load_cash_map(root, protocol, day, closes, (5, 10, 30))
        model_v3_v7 = load_portable_v7(root / 'models' / 'v3_v7_0830_portable.json.gz')
        pred_long = predict_portable_v7(model_v3_v7, latest_v7, horizons=(5, 10, 30), cash_yields=cash_map)
        pred_df = pd.concat([pred_t1, pred_long], ignore_index=True)
        sources_info = dict(night=ev_info['state'], macro_symbols=macro_syms, preopen_cutoff_day=nxt)

    rows_out: dict[str, dict[str, float]] = {tk: {} for tk in tickers}
    thresholds: dict[str, float] = {str(h): 0.5 for h in HORIZONS}
    for row in pred_df.itertuples(index=False):
        rows_out[str(row.ticker)][str(int(row.horizon))] = float(row.probability_up)
        thresholds[str(int(row.horizon))] = float(row.threshold)

    details = dict(
        strategy=strategy,
        **price_meta,
        action_sha256=action_sha,
        action_state=action_state,
        cash_slots=cash_slots,
        sources=sources_info,
    )
    if transfer_policy is not None:
        details['transfer_rows'] = {symbol: rows_out[symbol] for symbol in eligible_transfers}
        details['transfer_pin'] = transfer_policy['pin']
    return rows_out, thresholds, details


def issue_strategy(
    strategy: str,
    root: Path,
    reference: Path,
    protocol: dict,
    pin: str,
    anchor_day: str,
) -> dict:
    """Issue & immutably commit a 200-slot batch strictly inside the declared pre-deadline window."""
    armed = opening_delivery.now_ns()
    cal = protocol['market_calendar']
    if anchor_day not in protocol['targets']:
        raise ValueError(f'Anchor {anchor_day} is not in declared schedule')

    if strategy == 'v3':
        nxt = _next_session(cal, anchor_day)
        if nxt is None:
            raise ValueError(f'No next trading session after {anchor_day}')
        deadline = cutoff_0830_ns(nxt)
        window_start = deadline - 900 * 10**9  # 08:15..08:30 on T+1
    else:
        deadline = cutoff_ns(anchor_day)
        window_start = deadline - 600 * 10**9  # 19:50..20:00 on T

    if not (window_start <= armed < deadline):
        raise ValueError(f'Issue {strategy} strictly inside its pre-deadline window')

    ledger = root / 'deliveries.sqlite'
    lkey = strategy_ledger_key(pin, strategy)
    with locked(root), closing(opening_delivery._open(ledger)) as inbox:
        if opening_delivery._batch(inbox, lkey, anchor_day, payload_protocol=pin) is None:
            verified = v2_ops.roster(root, protocol, anchor_day)
            if verified is None:
                verified = v2_ops.roster(reference, protocol, anchor_day)
            if verified is None:
                raise ValueError(f'No verified 50-stock issuer roster for {anchor_day}')
            policy = load_transfers(root, pin, protocol)
            if policy is not None and anchor_day < policy['first']:
                policy = None
            rows, thresholds, details = generate_strategy(
                strategy, root, reference, protocol, anchor_day, verified, transfer_policy=policy,
            )
            if policy is not None:
                rows = {s: rows[s] for s in verified['tickers']}
                if any(set(p) != set(TARGETS) or not all(np.isfinite(v) for v in p.values())
                       for p in details['transfer_rows'].values()):
                    raise ValueError('Invalid transfer forecast grid')
            sent = opening_delivery.now_ns()
            if sent < armed:
                raise ValueError('Publication clock moved backwards')
            payload = encoded(
                dict(
                    protocol=pin,
                    strategy=strategy,
                    session=anchor_day,
                    evidence_kind='private_local_delivery',
                    cutoff_ns=deadline,
                    input_cutoff_ns=window_start,
                    sent_ns=sent,
                    rows=rows,
                    thresholds=thresholds,
                    maturities=protocol['targets'][anchor_day],
                    roster_sha256=verified['receipt_sha256'],
                    details=details,
                )
            )
            with inbox:
                inbox.execute('INSERT OR IGNORE INTO batches VALUES (?,?,?,?)', (lkey, anchor_day, payload, digest(payload)))
        return opening_delivery._acknowledge(ledger, lkey, anchor_day, payload_protocol=pin)


def rehearse_all(root: Path, reference: Path, protocol: dict, day: str, now: datetime) -> dict:
    """Read-only live rehearsal of V1, V2, V3 on `day` WITHOUT writing to deliveries.sqlite."""
    cal = protocol['market_calendar']
    day_targets = protocol['targets'].get(day) or schedules(cal, [day])[day]
    proto_r = dict(protocol, targets={**protocol['targets'], day: day_targets})
    prior = cal[cal.index(day) - 1]
    verified = v1_ops.membership.for_session(root / 'membership', date.fromisoformat(day), date.fromisoformat(prior), as_of=now)
    if verified is None:
        verified = v1_ops.membership.for_session(reference / 'membership', date.fromisoformat(day), date.fromisoformat(prior), as_of=now)
    if verified is None:
        raise ValueError(f'No verified 50-stock roster available to rehearse {day}')

    report: dict[str, Any] = {'mode': 'rehearsal_no_ledger_write', 'day': day, 'strategies': {}}
    for st in STRATEGIES:
        t0 = time.perf_counter()
        rows, thresholds, details = generate_strategy(st, root, reference, proto_r, day, verified, as_of=now)
        elapsed = time.perf_counter() - t0
        up_counts = {h: sum(1 for tk in rows if rows[tk][h] >= thresholds[h]) for h in TARGETS}
        ok_finite = len(rows) == 50 and all(1e-6 <= rows[tk][h] <= 1.0 - 1e-6 for tk in rows for h in TARGETS)
        report['strategies'][st] = dict(
            elapsed_sec=round(elapsed, 3),
            slots=sum(len(v) for v in rows.values()),
            timely_ready=ok_finite,
            predicted_up=up_counts,
            sources=details['sources'],
        )
    return report


# ---------------------------------------------------------------------------
# 5. Unified Settlement & Site Publishing (100% 0003-Schema Compatible!)
# ---------------------------------------------------------------------------

def transfer_results(protocol: dict, policy: dict, batches: dict, market: dict, now: datetime):
    grid = {d: h for d, h in protocol['targets'].items() if d >= policy['first']}
    rosters = dict.fromkeys(grid, TRANSFER_SYMBOLS)
    results = []
    for strategy in STRATEGIES:
        view = {}
        for day, batch in batches.get(strategy, {}).items():
            fields = batch['details']
            if day not in grid or fields.get('transfer_pin') != policy['pin']:
                continue
            timely = _timely_for(batch, strategy, day, protocol['market_calendar'])
            view[day] = dict(batch, rows=fields['transfer_rows'],
                             observed_ns=cutoff_ns(day) + (-1 if timely else 1))
        due = grid
        if strategy == 'v3':
            due = {d: h for d, h in grid.items() if d in view or
                   (nxt := _next_session(protocol['market_calendar'], d)) is not None and now >= cutoff_0830_dt(nxt)}
        rows = summaries(due, view, market, now, rosters=rosters, expected_per_anchor=len(TRANSFER_SYMBOLS))
        for row in rows:
            batch = view.get(row['date'])
            predictions = batch['rows'] if batch and row['answered'] else {}
            row.update(strategy=strategy, changed_calls=None, night_input=None, predicted_up=sum(
                p[row['target']] >= batch['thresholds'][row['target']] for p in predictions.values()
            ) if predictions else None)
        results.extend(rows)
    return results


def transfer_opening_calls(protocol: dict, policy: dict, batches: dict, market: dict):
    anchor = policy['first']
    target = protocol['targets'][anchor]['1']
    primary, secondary = market.get(anchor, {}), market.get(target, {})
    calls = {}
    for symbol in TRANSFER_SYMBOLS:
        close = primary.get(symbol, (None, None))[1]
        opening = secondary.get(symbol, (None, None))[0]
        actual = opening > close if is_price(close) and is_price(opening) else None
        directions = {}
        for strategy in STRATEGIES:
            batch = batches[strategy].get(anchor)
            if not _timely_for(batch, strategy, anchor, protocol['market_calendar']):
                directions[strategy] = None
                continue
            details = batch['details']
            forecast = details.get('transfer_rows', {}).get(symbol)
            directions[strategy] = (forecast['1'] >= batch['thresholds']['1']
                                    if forecast and details.get('transfer_pin') == policy['pin'] else None)
        calls[symbol] = dict(actual=actual, **directions)
    return calls


def settle_all(root: Path, reference: Path, protocol: dict, pin: str, now: datetime) -> tuple[dict, list[dict]]:
    """Settle V1, V2, and V3 deliveries and produce matched 3-way evaluation & site rows."""
    day = now.astimezone(LOCAL).date().isoformat()
    cal = protocol['market_calendar']
    dates = sorted(_due_dates(protocol, day))
    market: dict[str, dict] = {}
    for src in (reference, root):
        bars, receipts = bar_receipts(src / 'market', dates)
        market.update({str(d): v for d, v in bars.items() if datetime.fromisoformat(receipts[d]['received_at']) <= now})

    rosters: dict[str, list[str]] = {}
    batches: dict[str, dict[str, dict]] = {st: {} for st in STRATEGIES}
    due_anchors = [a for a in protocol['anchors'] if a <= day]
    for anchor in due_anchors:
        verified = v2_ops.roster(root, protocol, anchor) or v2_ops.roster(reference, protocol, anchor)
        names = verified['tickers'] if verified else []
        rosters[anchor] = names
        for st in STRATEGIES:
            rec = opening_delivery.read_day(root / 'deliveries.sqlite', strategy_ledger_key(pin, st), anchor,
                                            payload_protocol=pin)
            if (
                rec
                and verified
                and rec['strategy'] == st
                and rec['roster_sha256'] == verified['receipt_sha256']
                and set(rec['rows']) == set(names)
                and rec['maturities'] == protocol['targets'][anchor]
            ):
                batches[st][anchor] = rec

    # Normalize V3 observed_ns view against its declared 08:30 T+1 deadline for summaries() / matched_summary()
    v3_eval_batches: dict[str, dict] = {}
    for anchor, rec in batches['v3'].items():
        is_ok = _timely_for(rec, 'v3', anchor, cal)
        v3_eval_batches[anchor] = {
            **rec,
            'observed_ns': (cutoff_ns(anchor) - 1) if is_ok else (cutoff_ns(anchor) + 1),
        }

    due_targets = {d: t for d, t in protocol['targets'].items() if d <= day}
    v2_vs_v1 = matched_summary(due_targets, dict(candidate=batches['v2'], reference=batches['v1']), market, rosters, now)
    v3_vs_v1 = matched_summary(due_targets, dict(candidate=v3_eval_batches, reference=batches['v1']), market, rosters, now)
    v3_vs_v2 = matched_summary(due_targets, dict(candidate=v3_eval_batches, reference=batches['v2']), market, rosters, now)

    all_rows: list[dict] = []
    for st in STRATEGIES:
        # For V3, an anchor T is only due after T+1 08:30 (or already issued on T+1 morning!)
        if st == 'v3':
            st_targets = {
                a: t for a, t in protocol['targets'].items()
                if a in batches['v3'] or ((nxt := _next_session(cal, a)) is not None and nxt <= day and now.astimezone(LOCAL) >= cutoff_0830_dt(nxt))
            }
            eval_view = v3_eval_batches
        else:
            st_targets = protocol['targets']
            eval_view = batches[st]

        raw_rows = summaries(st_targets, eval_view, market, now, rosters=rosters)
        for row in raw_rows:
            d, h = row['date'], row['target']
            b = batches[st].get(d)
            c1 = batches['v1'].get(d)
            is_timely = _timely_for(b, st, d, cal)
            calls = None
            changes = None
            if is_timely and b is not None:
                calls = {tk: p[h] >= b['thresholds'][h] for tk, p in b['rows'].items()}
                if st != 'v1' and _timely_for(c1, 'v1', d, cal) and c1 is not None and set(c1['rows']) == set(calls) and c1['roster_sha256'] == b['roster_sha256']:
                    changes = sum(val != (c1['rows'][s][h] >= c1['thresholds'][h]) for s, val in calls.items())

            # Strictly conform to live D1 schema 0003 night_input & changed_calls rules!
            night_val = None
            if is_timely and b is not None and h == '1':
                src_n = b.get('details', {}).get('sources', {}).get('night')
                if st == 'v2' and src_n in ('beta', 'opening', 'price_only'):
                    night_val = src_n
                elif st == 'v3' and src_n in ('taifex_mis', 'missing'):
                    night_val = src_n

            row.update(
                strategy=st,
                predicted_up=sum(calls.values()) if calls is not None else None,
                changed_calls=None if st == 'v1' else changes,
                night_input=night_val,
            )
            all_rows.append(row)

    all_rows.sort(key=lambda r: (r['date'], int(r['target']), r['strategy']))
    evaluation = dict(
        evidence='paper_delivery',
        cohort_start=protocol['cohort_start'],
        protocol=pin,
        as_of=now.isoformat(),
        v1=v2_vs_v1['reference'],
        v2=v2_vs_v1['candidate'],
        v3=v3_vs_v1['candidate'],
        v2_vs_v1=v2_vs_v1,
        v3_vs_v1=v3_vs_v1,
        v3_vs_v2=v3_vs_v2,
    )
    policy = load_transfers(root, pin, protocol)
    if policy is not None:
        for d in dates:
            path = transfer.index_path(root / 'transfer', d)
            if path.is_file():
                values, _ = transfer.read_index(path, now, day=d)
                if d in values:
                    market.setdefault(str(d), {})[MARKET_INDEX] = (values[d][0], values[d][3])
        evaluation['transfer_results'] = transfer_results(protocol, policy, batches, market, now)
        evaluation['transfer_opening'] = transfer_opening_calls(protocol, policy, batches, market)
    return evaluation, all_rows


def load_publish_rows(root: Path) -> list[dict]:
    """Load & strictly validate Top-3 aggregate rows for live D1 schema 0003 compatibility."""
    doc = json.loads((root / 'results.json').read_bytes())
    if doc.get('evidence') != 'paper_delivery' or not isinstance(doc.get('results'), list):
        raise ValueError('Invalid paper_delivery results.json')
    out = []
    seen = set()
    for raw in doc['results']:
        if not isinstance(raw, dict) or set(raw) != STRATEGY_FIELDS:
            raise ValueError('Row must contain exact public aggregate fields')
        st = raw['strategy']
        if st not in STRATEGIES or raw['target'] not in TARGETS or raw['expected'] != 50:
            raise ValueError(f'Invalid row metadata: {st}/{raw.get("target")}')
        if st == 'v1' and (raw['changed_calls'] is not None or raw['night_input'] is not None):
            raise ValueError('v1 row must have null changed_calls and night_input')
        if st == 'v2' and raw['night_input'] is not None and (raw['target'] != '1' or raw['night_input'] not in ('beta', 'opening', 'price_only')):
            raise ValueError('Invalid v2 night_input')
        if st == 'v3' and raw['night_input'] is not None and (raw['target'] != '1' or raw['night_input'] not in ('taifex_mis', 'missing')):
            raise ValueError('Invalid v3 night_input')
        slot = (st, raw['date'], raw['target'])
        if slot in seen:
            raise ValueError(f'Duplicate slot {slot}')
        seen.add(slot)
        out.append(dict(raw))
    return out


def opening_acceptance_complete(constituents: list[dict], transfers: list[dict]) -> bool:
    return all(
        len(rows) == len(STRATEGIES) and {row['strategy'] for row in rows} == set(STRATEGIES)
        and all(row['matured'] and row['answered'] == row['known'] == row['expected'] == expected
                for row in rows)
        for rows, expected in ((constituents, 50), (transfers, len(TRANSFER_SYMBOLS)))
    )


def notify_opening(root: Path, protocol: dict, policy: dict, now: datetime, credential: Path):
    """Send one private receipt for the first transfer anchor's opening settlement."""
    from scripts.cloud_pilot_watchdog import send_notice

    anchor = policy['first']
    due = protocol['targets'][anchor]['1']
    if now.date().isoformat() != due or now.hour < 16:
        return dict(state='off_calendar')
    marker = root / 'transfer' / f'opening-notified-{anchor}.json'
    with locked(root / 'transfer'):
        if marker.exists():
            return dict(state='already_notified')
        results_path = root / 'results.json'
        evaluation_path = root / 'evaluation.json'
        with locked(root):
            results = json.loads(results_path.read_bytes()) if results_path.exists() else {}
            evaluation = json.loads(evaluation_path.read_bytes()) if evaluation_path.exists() else {}
        groups = [[row for row in results.get(key, [])
                   if (row['date'], row['target'], row['target_date']) == (anchor, '1', due)]
                  for key in ('results', 'transfer_results')]
        complete = opening_acceptance_complete(*groups)
        if not complete and (now.hour, now.minute) < (20, 20):
            return dict(state='waiting_for_settlement')
        text = [f'{anchor} → {due} 開盤，' + ('完整發報與結算' if complete else '發報或結算未齊'),
                '比對開盤價與基準日收盤價，平盤計未漲。']
        for strategy in STRATEGIES:
            parts = [strategy.upper()]
            for label, rows, expected in zip(('成分股', '移轉'), groups, (50, len(TRANSFER_SYMBOLS)), strict=True):
                row = next((r for r in rows if r['strategy'] == strategy), None)
                if row is None:
                    parts.append(f'{label}缺紀錄（應評 {expected}）')
                elif row['known'] == 0:
                    parts.append(f'{label}準時 {row["answered"]}/{expected}、待行情')
                else:
                    rate = 100 * row['correct'] / expected
                    parts.append(f'{label}命中 {row["correct"]}/{expected}（{rate:.0f}%）、'
                                 f'準時 {row["answered"]}/{expected}、已知 {row["known"]}/{expected}')
            text.append(' ｜ '.join(parts))
        direction = {True: '漲', False: '未漲', None: '缺'}
        for symbol, calls in evaluation.get('transfer_opening', {}).items():
            predictions = '／'.join(direction[calls[s]] for s in STRATEGIES)
            text.append(f'{symbol}  V1／V2／V3 {predictions}，實際 {direction[calls["actual"]]}')
        if not send_notice(root, 'top3_opening_acceptance', {'report': '\n'.join(text)}, credential=credential):
            raise ValueError('Opening acceptance notification was not acknowledged')
        immutable_write(marker, encoded(dict(complete=complete, notified_at=now.isoformat())))
        return dict(state='notified', complete=complete)


def opening_notice_units(root: Path, reference: Path, app: Path, python: Path, credential: Path, due: str):
    for path in (root, reference, app, python, credential):
        if not re.fullmatch(r'/[A-Za-z0-9._/-]+', str(path)):
            raise ValueError('Untrusted opening acceptance service path')
    name = PREFIX + 'opening-acceptance'
    return {
        name + '.timer': timer('Top-3 first opening acceptance', [due],
                              ('16:50:00', '19:05:00', '20:20:00', '20:35:00')),
        name + '.service': f'''[Unit]
Description=0050 Top-3 first opening acceptance
After=network-online.target time-sync.target

[Service]
Type=oneshot
User=twquant-pilot
UMask=0077
WorkingDirectory={app}
Environment=PYTHONPATH={app}:{app}/src
Environment=PYTHONDONTWRITEBYTECODE=1
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
ReadWritePaths={root}
LoadCredential=telegram:{credential}
ExecStart={python} -m scripts.operate_top3_paper --root {root} --reference {reference} notify-opening
TimeoutStartSec=45
''',
    }


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--reference', type=Path)
    sub = parser.add_subparsers(dest='action', required=True)

    exp = sub.add_parser('export-release')
    exp.add_argument('--out', type=Path, required=True)
    exp.add_argument('--v1-portable', type=Path, required=True)
    exp.add_argument('--v7-root', type=Path, default=Path('artifacts/horizon-next/v7-pyramid-20261209'))

    stg = sub.add_parser('stage')
    stg.add_argument('--bundles', type=Path, required=True)
    stg.add_argument('--start', required=True)

    transfers = sub.add_parser('stage-transfers')
    transfers.add_argument('--archive', type=Path, required=True)
    transfers.add_argument('--start', required=True)

    un = sub.add_parser('units')
    for k in ('app', 'python', 'credential', 'out'):
        un.add_argument('--' + k, type=Path, required=True)
    un.add_argument('--telegram', type=Path)
    sub.add_parser('notify-opening')

    fc = sub.add_parser('forecast')
    fc.add_argument('--strategy', choices=STRATEGIES, required=True)

    reh = sub.add_parser('rehearse')
    reh.add_argument('--day', required=True)

    pub = sub.add_parser('publish')
    pub.add_argument('--dry-run', action='store_true')
    pub.add_argument('--probe', action='store_true')

    for act in ('check', 'collect-night-close', 'collect-preopen', 'collect-aux', 'collect-evening-night', 'settle'):
        sub.add_parser(act)

    args = parser.parse_args(argv)
    os.umask(0o077)
    now = datetime.now(LOCAL)
    today = now.date().isoformat()

    try:
        if args.action == 'export-release':
            res = export_release_bundles(args.out, v1_portable_source=args.v1_portable, v7_root=args.v7_root)
            print(json.dumps(res, ensure_ascii=False))
            return 0

        root, reference = args.root, args.reference
        if root is None or reference is None:
            raise ValueError('--root and --reference are required')

        if args.action == 'stage':
            res = stage(root, reference, args.bundles, args.start, now)
        elif args.action == 'publish':
            rows = [] if args.probe else load_publish_rows(root)
            if args.dry_run:
                res = dict(ok=True, dry_run=True, rows=len(rows))
            else:
                cred_dir = os.environ.get('CREDENTIALS_DIRECTORY')
                if cred_dir and (Path(cred_dir) / 'site').is_file():
                    cfg = json.loads((Path(cred_dir) / 'site').read_bytes())
                    key, token = cfg['key'], cfg.get('service_token')
                else:
                    key = os.environ['PAPER_STRATEGY_WRITE_KEY']
                    token = os.environ.get('PAPER_SITE_SERVICE_TOKEN')
                pushed = publish_site(rows, key, service_token=token, probe=args.probe, version=3)
                res = dict(ok=True, strategies=list(STRATEGIES), updated=pushed, rows=len(rows))
                if not args.probe:
                    transfers = json.loads((root / 'results.json').read_bytes()).get('transfer_results', [])
                    if transfers:
                        try:
                            res['transfer_updated'] = publish_site(transfers, key, version=4)
                        except HTTPError as error:
                            if error.code != 404:
                                raise
                            res['transfer_publish'] = 'awaiting_site_version'
        else:
            pin, formal, _ = load_protocol(root, reference)
            act = args.action
            if act == 'stage-transfers':
                res = stage_transfers(root, args.archive, pin, formal, args.start, now)
            elif act == 'check':
                res = dict(state='verified', protocol_sha256=pin, cohort_start=formal['cohort_start'], anchors=len(formal['anchors']), last_anchor=formal['anchors'][-1])
                policy = load_transfers(root, pin, formal)
                if policy:
                    res.update(transfer_start=policy['first'], transfer_symbols=policy['symbols'])
            elif act == 'units':
                files = generate_units(root, reference, args.app, args.python, args.credential, formal)
                if args.telegram is not None and (policy := load_transfers(root, pin, formal)):
                    files.update(opening_notice_units(root, reference, args.app, args.python, args.telegram,
                                                     formal['targets'][policy['first']]['1']))
                for name, text in files.items():
                    immutable_write(args.out / name, text.encode('utf-8'))
                res = dict(unit_files=len(files))
            elif act == 'notify-opening':
                policy = load_transfers(root, pin, formal)
                if policy is None:
                    raise ValueError('Opening acceptance requires a frozen transfer policy')
                res = notify_opening(root, formal, policy, now, Path(os.environ['CREDENTIALS_DIRECTORY']) / 'telegram')
            elif act == 'collect-night-close':
                res = collect_night_close(root, formal, now)
            elif act == 'collect-preopen':
                res = collect_preopen(root, reference, formal, now)
            elif act == 'collect-aux':
                res = collect_aux(root, reference, formal, now)
            elif act == 'collect-evening-night':
                res = collect_evening_night(root, today, now) if today in formal['anchors'] else {'night': 'off_calendar'}
            elif act == 'forecast':
                st = args.strategy
                anchor = _prev_session(formal['market_calendar'], today) if st == 'v3' else today
                if anchor is None or anchor not in formal['targets']:
                    res = dict(state='off_calendar', strategy=st, today=today)
                else:
                    _sync_shared_membership_and_bars(root, reference, {date.fromisoformat(anchor)}, now.date())
                    batch = issue_strategy(st, root, reference, formal, pin, anchor)
                    res = dict(
                        strategy=st,
                        anchor=anchor,
                        timely=_timely_for(batch, st, anchor, formal['market_calendar']),
                        slots=sum(map(len, batch['rows'].values())),
                        sources=batch['details']['sources'],
                        transfer_slots=sum(map(len, batch['details'].get('transfer_rows', {}).values())),
                    )
            elif act == 'rehearse':
                _sync_shared_membership_and_bars(root, reference, {date.fromisoformat(args.day)}, date.fromisoformat(args.day))
                res = rehearse_all(root, reference, formal, args.day, now)
            else:  # settle
                policy = load_transfers(root, pin, formal)
                if policy is not None and today >= policy['first'] and now.hour >= 16:
                    try:
                        transfer.acquire_index(transfer.index_path(root / 'transfer', now.date()),
                                               now.date(), require_session=True)
                    except (OSError, ValueError, KeyError, requests.RequestException):
                        pass  # Retry at the next settlement. Keep the index slot unknown meanwhile.
                with locked(root):
                    _sync_shared_membership_and_bars(root, reference, _due_dates(formal, today), now.date())
                    evaluation, rows = settle_all(root, reference, formal, pin, datetime.now(LOCAL))
                    _save(root / 'evaluation.json', evaluation)
                    _save(root / 'results.json', dict(
                        evidence='paper_delivery', cohort_start=formal['cohort_start'], results=rows,
                        transfer_results=evaluation.get('transfer_results', []),
                    ))
                res = dict(state='settled', rows=len(rows))
    except Exception as error:
        print(json.dumps(dict(ok=False, state='unavailable', reason=type(error).__name__, detail=str(error)[:240])))
        return 1

    print(json.dumps(res, ensure_ascii=False))
    return int(res.get('timely') is False)


if __name__ == '__main__':
    raise SystemExit(main())
