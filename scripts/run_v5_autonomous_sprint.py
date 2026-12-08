"""Autonomous V5 multi-round optimization sprint runner toward the 75% accuracy goal.

Executes:
  - Full causal prefix invariance audit (all V5 features + 30 sequence channels)
  - Full external-stock perturbation isolation audit (17.3x price + 50x flow)
  - Round 1: Evaluate 5 new data + multi-view embedding + architecture strategies (A1-A5)
    strictly fitted on Fixed-10 prior to 2026-03-23 across:
      * 4 mature Fixed-10 dev folds (2023-12-29..2026-01-27)
      * 126-day classic holdout (2026-03-23..2026-09-21, 25,200 slots, statutory hurdle)
      * 175-day full replay (2026-03-23..2026-12-04) & 49-day bear extension (09-22..12-04)
  - Round 2: Autonomous dev-driven synthesis building V5 Champion (combining V4 +
    dev-validated V5 architectures via correlation-penalized BIN log-odds pooling),
    plus Lean-T+1 embedding variant, 41-day 19:50 multi-contract TAIFEX tick replay,
    simulated Monday 2026-12-07 -> Tuesday 2026-12-08 scoring, and 75% feasibility /
    selective confidence-coverage curve diagnostics.
"""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.freeze_horizon_weight_paper import verified_input
from scripts.opening_membership import parse as parse_pcf
from scripts.operate_horizon_transfer_paper import index_bars
from scripts.research_horizon_structural import _score_df, build_evening_multi_contract
from scripts.research_opening_horizons import load_input
from scripts.run_v4_backtest_and_monday import (
    _extract_single_day_1950_ticks,
    _parse_mi_index_bars,
    _verified_raw,
)
from twquant.horizon_next.operations import RUNTIME
from twquant.horizon_next.research import _reference
from twquant.horizon_next.validation import KEYS, grid
from twquant.horizon_paper import LOCAL
from twquant.horizon_structural import apply_log_odds_pool, bin_log_odds_pool
from twquant.horizon_structural_combo import (
    build_futures_structure_features,
    build_slow_flow_macro_features,
)
from twquant.horizon_v3 import parse_twse_margin, parse_twse_t86, parse_yahoo_macro
from twquant.horizon_v4 import apply_1950_evening_overlay, fit_v4_unified, predict_v4_unified
from twquant.horizon_v4_lab import (
    build_statutory_hurdle_map,
    build_tf_futures_features,
    build_us_7sector_table,
    historical_statutory_actions,
)
from twquant.horizon_v5_opt import (
    V5StrategyConfig,
    add_v5_features,
    build_v5_asia_nvda_macro_features,
    build_v5_dealer_hedge_features,
    build_v5_futures_term_features,
    build_v5_strategy_catalog,
    fit_v5_suite,
    predict_v5_suite,
    prefix_audit_v5,
)
from twquant.opening_gap import _write_json
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.taifex_history import parse_taifex_history
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


def _risk_coverage_curve(df: pd.DataFrame, quantiles=(1.0, 0.80, 0.60, 0.40, 0.20)) -> dict:
    """Compute selective accuracy at top-q confidence (|p - 0.5|) while always reporting q=1.0 first."""
    sub = df.dropna(subset=['probability_up', 'actual_return']).copy()
    if sub.empty:
        return {}
    conf = np.abs(sub['probability_up'].to_numpy(dtype=float) - 0.5)
    hit = ((sub['probability_up'].to_numpy(dtype=float) >= 0.5) == (sub['actual_return'].to_numpy(dtype=float) > 0.0)).astype(float)
    order = np.argsort(-conf)
    out = {}
    for q in quantiles:
        k = max(1, int(round(q * len(order))))
        idx = order[:k]
        out[f'top_{int(q*100)}pct'] = dict(n=k, accuracy=round(float(np.mean(hit[idx])), 5), min_conf=round(float(conf[idx[-1]]), 4))
    return out


def main():
    t0 = time.time()
    out = (RUNTIME / 'v5-autonomous-sprint-20261208').resolve()
    if out.exists():
        raise ValueError(f'Output directory already exists: {out}')
    out.mkdir(parents=True, mode=0o700)

    A = Path('artifacts')
    baseline = A / 'opening-horizons-20261203-v3'
    held, manifest = _reference(baseline)
    inputs = SimpleNamespace(
        history=verified_input(manifest, 'response_lag2.parquet', 'inputs'),
        transfer_bars=verified_input(manifest, '/roster-transfer-', 'inputs'),
        calendar=verified_input(manifest, 'retrospective_sessions.csv', 'inputs'),
        official_bars=A / 'opening-horizons-inputs-20261203/twse',
    )
    night_path = verified_input(manifest, 'futures_selected_', 'inputs')
    events_path = verified_input(manifest, '/events.csv', 'inputs')
    fx_path = verified_input(manifest, '/currency.json', 'inputs')
    inst_path = A / 'institutional-flow-research-20261108/institutional_history.csv'
    margin_path = A / 'margin-research-20261108/margin_history.csv'
    sector_path = A / 'sector-context-research-20261107/sector_prices.csv'
    nikkei_candidates = sorted((A / 'opening-source-probe-20261127/after-close/nikkei225').glob('*.csv'))
    nikkei_path = nikkei_candidates[0] if nikkei_candidates else None

    prices, maturity, calendar, _, _ = load_input(inputs)
    held_keys = grid({str(day.date()): rows['ticker'].unique() for day, rows in held.groupby('date')})
    symbols_126 = sorted(set(held['ticker']) | set(DEFAULT_EVALUATION_TICKERS) | set(TRAINING_TICKERS))
    usable_126 = prices.loc[prices['ticker'].isin(symbols_126)].copy()

    print('=== STAGE 1: Building V5 Upgraded Data & Embedding Feature Panel (126d Baseline) ===', flush=True)
    fut_raw_126 = pd.read_csv(night_path, low_memory=False)
    evening_126 = build_evening_multi_contract(night_path, calendar)
    futures_126 = build_futures_structure_features(night_path, usable_126, calendar)
    tf_126 = build_tf_futures_features(night_path, usable_126, calendar)
    slow_mkt_126, slow_stk_126 = build_slow_flow_macro_features(
        inst_path, margin_path, events_path, sector_path, fx_path, usable_126, calendar
    )
    us_sec_126 = build_us_7sector_table(sector_path, calendar)
    v5_term_126 = build_v5_futures_term_features(fut_raw_126, calendar)
    v5_asia_126 = build_v5_asia_nvda_macro_features(events_path, nikkei_path, calendar)
    v5_dh_126 = build_v5_dealer_hedge_features(inst_path, usable_126, calendar)

    held_dates = pd.DatetimeIndex(sorted(held['date'].unique()))
    test_start = held_dates[0]
    audit_cutoffs = (calendar[calendar.get_loc(test_start) - 1], held_dates[len(held_dates) // 2], held_dates[-1])
    prefix_v5 = prefix_audit_v5(
        usable_126, calendar,
        evening=evening_126, futures_struct=futures_126, tf_futures=tf_126,
        slow_market=slow_mkt_126, slow_stock=slow_stk_126, us_sectors=us_sec_126,
        v5_fut_term=v5_term_126, v5_asia_macro=v5_asia_126, v5_dealer_hedge=v5_dh_126,
        cutoffs=audit_cutoffs,
    )
    if not prefix_v5['passed']:
        raise ValueError(f'V5 causal prefix audit FAILED: {prefix_v5}')
    print('V5 Causal Prefix Audit PASSED:', prefix_v5, flush=True)

    panel_126 = add_v5_features(
        usable_126, calendar,
        evening=evening_126, futures_struct=futures_126, tf_futures=tf_126,
        slow_market=slow_mkt_126, slow_stock=slow_stk_126, us_sectors=us_sec_126,
        v5_fut_term=v5_term_126, v5_asia_macro=v5_asia_126, v5_dealer_hedge=v5_dh_126,
    )
    targets_126 = build_targets(maturity, calendar, symbols_126)
    frame_126 = targets_126.merge(panel_126, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame_126 = frame_126.drop(columns=[c for c in frame_126.columns if c.endswith('_p')])

    # External-stock perturbation isolation audit (17.3x price + 50x flow shock)
    print('Running V5 Fixed-10 External-Stock Perturbation Isolation Audit...', flush=True)
    pert_p = usable_126.copy()
    ext_m = ~pert_p['ticker'].isin(TRAINING_TICKERS)
    for c in ('open', 'high', 'low', 'close'):
        pert_p.loc[ext_m, c] = pert_p.loc[ext_m, c] * 17.3
    pert_stk = slow_stk_126.copy()
    for c in [col for col in pert_stk.columns if col.startswith('f_')]:
        pert_stk.loc[~pert_stk['ticker'].isin(TRAINING_TICKERS), c] *= 50.0
    pert_panel = add_v5_features(
        pert_p, calendar,
        evening=evening_126, futures_struct=futures_126, tf_futures=tf_126,
        slow_market=slow_mkt_126, slow_stock=pert_stk, us_sectors=us_sec_126,
        v5_fut_term=v5_term_126, v5_asia_macro=v5_asia_126, v5_dealer_hedge=v5_dh_126,
    )
    pert_frame = targets_126.merge(pert_panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    pert_frame = pert_frame.drop(columns=[c for c in pert_frame.columns if c.endswith('_p')])
    f10_cols = [c for c in panel_126.columns if c.startswith(('f_', '_seq_'))]
    f10_a = panel_126.loc[panel_126['ticker'].isin(TRAINING_TICKERS), f10_cols].to_numpy(dtype=float)
    f10_b = pert_panel.loc[pert_panel['ticker'].isin(TRAINING_TICKERS), f10_cols].to_numpy(dtype=float)
    max_feat_diff = float(np.nanmax(np.abs(np.nan_to_num(f10_a - f10_b, nan=0.0))))
    assert max_feat_diff <= 1e-12, f'External perturbation leaked into Fixed-10 features: {max_feat_diff}'
    pert_audit = dict(passed=True, max_feature_abs_diff=max_feat_diff)
    print('V5 External Perturbation Audit PASSED:', pert_audit, flush=True)

    # Statutory corporate-action hurdles (126d)
    action_paths = sorted((A / 'opening-source-probe-20261127/after-close/ex-rights').glob('????????-????????.json'))
    stat_df_126, _ = historical_statutory_actions(action_paths)
    stat_map_126 = build_statutory_hurdle_map(held, stat_df_126, horizons=(1, 5, 10))

    pos_start = calendar.get_loc(test_start)
    dev_end = pos_start - max(HORIZONS)
    dev_folds = [calendar[dev_end - 126 * j: dev_end - 126 * (j - 1)] for j in range(4, 0, -1)]
    dev_ref_all = pd.concat(
        [
            frame_126.loc[frame_126['date'].isin(days) & frame_126['ticker'].isin(TRAINING_TICKERS), ['date', 'ticker', f'return_{h}']]
            .rename(columns={f'return_{h}': 'actual_return'})
            .assign(horizon=h, reference=1.0, reference_threshold=0.5)
            for days in dev_folds
            for h in HORIZONS
        ],
        ignore_index=True,
    )
    hist_rows_126 = frame_126.loc[frame_126['date'].isin(held_dates)].copy()
    tr_rows_126 = frame_126.loc[frame_126['date'].isin(held_dates) & frame_126['ticker'].isin(DEFAULT_EVALUATION_TICKERS)].copy()

    # =========================================================================
    # Build Extended 176-Day Official Dataset through Monday 2026-12-07 (+ 12/08)
    # =========================================================================
    print('\n=== STAGE 2: Building Extended Official Panel through 2026-12-07 + 41-Day 19:50 Tick Archive ===', flush=True)
    D = A / 'horizon-next/history-acquisition-20261207'
    R = A / 'horizon-next/current-roster-replay-20261207'
    MON_INP = A / 'horizon-next/v4-monday-20261207/inputs'

    START = pd.Timestamp('2026-03-23')
    EXT_START = pd.Timestamp('2026-09-22')
    MONDAY = pd.Timestamp('2026-12-07')
    TUESDAY = pd.Timestamp('2026-12-08')
    WARM = pd.Timestamp('2025-01-02')

    pcf_data = parse_pcf(_verified_raw(D / 'roster/yuanta-pcf.html'), json.loads((D / 'roster/yuanta-pcf.html.receipt.json').read_bytes())['received_at'])
    core50 = tuple(sorted(pcf_data['tickers']))
    all_syms_ext = tuple(sorted(set(core50) | set(DEFAULT_EVALUATION_TICKERS) | set(TRAINING_TICKERS)))
    needed_ext = set(all_syms_ext)

    idx_bars = {}
    for p in sorted((D / 'index').glob('??????.json')):
        m_dt = pd.Timestamp(p.stem + '01')
        if not WARM <= m_dt <= MONDAY:
            continue
        idx_bars.update(index_bars(json.loads(_verified_raw(p)), m_dt.date()))
    cal_1207 = pd.DatetimeIndex(sorted(d for d in idx_bars if d <= MONDAY.date()))
    cal_1208 = pd.DatetimeIndex(list(cal_1207) + [TUESDAY])
    days_176 = cal_1207[cal_1207 >= START]

    ohlc = ['open', 'high', 'low', 'close']
    fields = ['date', 'ticker', *ohlc, 'adj_close', 'volume', 'available_at']
    hist_a = A / 'direction-research-20261108/phase16/reference_inputs/response_lag2.parquet'
    hist_b = A / 'opening-capture/roster-transfer-20261128/fugle.parquet'
    hist_ext = pd.concat([pd.read_parquet(p, columns=fields) for p in (hist_a, hist_b)], ignore_index=True)
    hist_ext['date'] = pd.to_datetime(hist_ext['date']).astype('datetime64[ns]')
    hist_ext = hist_ext.loc[hist_ext['ticker'].isin(needed_ext) & hist_ext['date'].isin(cal_1207)].drop_duplicates(['date', 'ticker'], keep='first')
    hist_ext = hist_ext.loc[hist_ext['date'].lt(START) & hist_ext['ticker'].ne('IX0001')].copy()

    official_parts = [_parse_mi_index_bars(_verified_raw(p), needed_ext, pd.Timestamp(p.stem)) for p in sorted((D / 'daily').glob('????????.json')) if START <= pd.Timestamp(p.stem) <= MONDAY]
    tue_bars = _parse_mi_index_bars((MON_INP / 'twse_mi_index_20261208.json').read_bytes(), needed_ext, TUESDAY)
    ix_df = pd.DataFrame([dict(date=pd.Timestamp(d), ticker='IX0001', **dict(zip(ohlc, vals)), volume=0.0) for d, vals in idx_bars.items() if d <= MONDAY.date()])
    of_1207 = pd.concat([*official_parts, ix_df], ignore_index=True)
    of_1207['adj_close'] = of_1207['close']
    of_1207['available_at'] = of_1207['date'].dt.tz_localize(LOCAL) + pd.Timedelta(hours=16, minutes=30)
    prices_1207 = pd.concat([hist_ext, of_1207[fields]], ignore_index=True).sort_values(['date', 'ticker']).drop_duplicates(['date', 'ticker'], keep='last')
    prices_1207['adj_close'] = prices_1207['close']

    # Extended TAIFEX futures + 41-day 19:50 multi-contract tick map
    fut_archive = A / 'taifex-night-research-20261107/futures_selected_2017_2026.csv'
    expanded_raw = [_verified_raw(p) for p in sorted((D / 'taifex-daily').glob('??????-*.csv'))]
    fut_ext = pd.concat([parse_taifex_history(x) for x in [fut_archive.read_bytes(), *expanded_raw]], ignore_index=True)
    fut_ext = fut_ext.drop_duplicates(['trade_date', 'expiry', 'contract', 'session'], keep='last')
    reg_df = fut_ext.loc[fut_ext['session'].eq('regular') & fut_ext['close'].gt(0) & fut_ext['volume'].gt(0)]
    reg_close_lookup = reg_df.set_index(['trade_date', 'contract', 'expiry'])['close'].to_dict()

    openapi_rows = json.loads((MON_INP / 'taifex_openapi_fut.json').read_bytes())
    mon_reg_close: dict[tuple[str, str], float] = {}
    for item in openapi_rows:
        if str(item.get('Date', '')).strip() != '20261207' or str(item.get('TradingSession', '')).strip() != '一般':
            continue
        code, exp = str(item.get('Contract', '')).strip(), str(item.get('ContractMonth(Week)', '')).strip()
        try:
            px = float(str(item.get('Last', '')).replace(',', ''))
        except ValueError:
            continue
        if np.isfinite(px) and px > 0 and re.fullmatch(r'[0-9]{6}', exp):
            mon_reg_close[(code, exp)] = px
            if code in ('TX', 'TE', 'TF'):
                reg_close_lookup[(MONDAY, code, exp)] = px

    map_prior = {right: left for left, right in zip(cal_1207[:-1], cal_1207[1:], strict=True)}
    map_prior[TUESDAY] = MONDAY

    # Extract ALL 41+ archived 19:50 multi-contract TAIFEX tick zips!
    night_1950_all: dict[pd.Timestamp, dict[str, float]] = {}
    zip_sources = (
        sorted((A / 'opening-gap-20261120-v1/taifex-samples').glob('Daily_????_??_??.zip'))
        + sorted((D / 'taifex').glob('Daily_????_??_??.zip'))
        + [MON_INP / 'taifex_daily_2026_12_08.zip']
    )
    for zp in zip_sources:
        m = re.search(r'(\d{4})_(\d{2})_(\d{2})', zp.name)
        if not m:
            continue
        attr_dt = pd.Timestamp(year=int(m.group(1)), month=int(m.group(2)), day=int(m.group(3)))
        anchor = map_prior.get(attr_dt)
        if anchor is None or anchor not in days_176:
            continue
        # Regular closes for anchor day
        rc = mon_reg_close if anchor == MONDAY else {(c, e): v for (d, c, e), v in reg_close_lookup.items() if d == anchor}
        try:
            tk_info = _extract_single_day_1950_ticks(zp, anchor, rc)
            if 'ret_tx_intra_night' in tk_info:
                night_1950_all[anchor] = tk_info
        except Exception:
            continue
    print(f'Extracted strictly pre-19:50 multi-contract TAIFEX ticks for {len(night_1950_all)} sessions ({min(night_1950_all).date()}..{max(night_1950_all).date()})', flush=True)

    # Evening opens + futures_struct + tf_futures + v5_term_ext
    night_open_map: dict[tuple[pd.Timestamp, str], dict[str, float]] = {}
    for row in fut_ext.loc[fut_ext['session'].eq('night') & fut_ext['open'].gt(0) & fut_ext['volume'].gt(0)].itertuples(index=False):
        earlier = map_prior.get(row.trade_date)
        if earlier is None or row.contract not in ('TX', 'TE', 'TF') or row.expiry < earlier.strftime('%Y%m'):
            continue
        ref = reg_close_lookup.get((earlier, row.contract, row.expiry), np.nan)
        if np.isfinite(ref) and ref > 0:
            night_open_map.setdefault((earlier, row.contract), {})[row.expiry] = float(row.open / ref - 1.0)
    opening_ext = {k: v[min(v)] for k, v in night_open_map.items()}
    mon_ticks = night_1950_all.get(MONDAY, {})
    if 'ret_tx_open' in mon_ticks:
        opening_ext[(MONDAY, 'TX')] = mon_ticks['ret_tx_open']
    if 'ret_zef_open' in mon_ticks:
        opening_ext[(MONDAY, 'TE')] = mon_ticks['ret_zef_open']
    if 'ret_tf_open' in mon_ticks:
        opening_ext[(MONDAY, 'TF')] = mon_ticks['ret_tf_open']

    evening_ext = pd.DataFrame(dict(
        date=cal_1207,
        f_evening_tx_open=[opening_ext.get((d, 'TX'), np.nan) for d in cal_1207],
        f_evening_te_open=[opening_ext.get((d, 'TE'), np.nan) for d in cal_1207],
    ))
    evening_ext['f_evening_te_minus_tx'] = evening_ext['f_evening_te_open'] - evening_ext['f_evening_tx_open']

    core_ext = prices_1207.loc[prices_1207['ticker'].isin(TRAINING_TICKERS)].copy()
    c_mat_e = core_ext.pivot(index='date', columns='ticker', values='close').reindex(index=cal_1207, columns=TRAINING_TICKERS)
    r_mat_e = c_mat_e.pct_change(1, fill_method=None)
    f10_mkt_e = r_mat_e.mean(axis=1).where(r_mat_e.notna().all(axis=1))
    f10_tech_e = r_mat_e[list(TRAINING_TICKERS[:5] + ('2383', '3037'))].mean(axis=1)
    f10_fin_e = r_mat_e[['2881', '2891']].mean(axis=1).where(r_mat_e[['2881', '2891']].notna().all(axis=1))
    f10_mvol_e = f10_mkt_e.rolling(20, min_periods=12).std().clip(lower=0.004)

    fs_ext, tf_ext = pd.DataFrame({'date': cal_1207}), pd.DataFrame({'date': cal_1207})
    for code, bench, target_df in (('TX', f10_mkt_e, fs_ext), ('TE', f10_tech_e, fs_ext), ('TF', f10_fin_e, tf_ext)):
        lc = code.lower()
        sub = fut_ext.loc[fut_ext['contract'].eq(code)].copy()
        reg_all = sub.loc[sub['session'].eq('regular') & sub['close'].gt(0)].drop_duplicates(['trade_date', 'expiry'], keep='last').sort_values(['expiry', 'trade_date'])
        reg_all['prev_close'] = reg_all.groupby('expiry')['close'].shift(1)
        reg_s = reg_all.loc[reg_all['expiry'].str.fullmatch(r'[0-9]{6}', na=False) & reg_all['expiry'].ge(reg_all['trade_date'].dt.strftime('%Y%m'))].sort_values(['trade_date', 'expiry']).drop_duplicates('trade_date')
        reg_s['ret_reg'] = reg_s['close'] / reg_s['prev_close'] - 1.0
        hl = (reg_s['high'] - reg_s['low']).where(reg_s['high'] > reg_s['low'])
        reg_s['reg_close_loc'] = ((reg_s['close'] - reg_s['low']) / hl).fillna(0.5) - 0.5
        reg_s = reg_s.set_index('trade_date').reindex(cal_1207)
        prev_n = sub.loc[sub['session'].eq('night') & sub['open'].gt(0) & sub['close'].gt(0) & sub['trade_date'].isin(cal_1207) & sub['expiry'].str.fullmatch(r'[0-9]{6}', na=False) & sub['expiry'].ge(sub['trade_date'].dt.strftime('%Y%m'))].sort_values(['trade_date', 'expiry']).drop_duplicates('trade_date').set_index('trade_date').reindex(cal_1207)
        target_df[f'f_{lc}_basis_1345'] = np.clip((reg_s['ret_reg'] - bench).to_numpy(dtype=float), -0.06, 0.06)
        target_df[f'f_{lc}_reg_close_loc'] = reg_s['reg_close_loc'].to_numpy(dtype=float)
        target_df[f'f_prev_{lc}_night_ret'] = np.clip((prev_n['close'] / prev_n['open'] - 1.0).to_numpy(dtype=float), -0.10, 0.10)
        target_df[f'f_prev_{lc}_night_range'] = np.clip(((prev_n['high'] - prev_n['low']) / prev_n['open']).to_numpy(dtype=float), 0.0, 0.15)
    tf_ev_s = pd.Series([opening_ext.get((d, 'TF'), np.nan) for d in cal_1207], index=cal_1207)
    tf_ext['f_evening_tf_open'] = tf_ev_s.to_numpy(dtype=float)
    tf_ext['f_evening_tf_z'] = np.clip((tf_ev_s / f10_mvol_e).to_numpy(dtype=float), -6.0, 6.0)
    v5_term_ext = build_v5_futures_term_features(fut_ext, cal_1207)

    # Extended T-1 flows, margin, macro, Nikkei, NVDA
    flows = pd.read_csv(inst_path, dtype={'stock_id': str})
    flows = flows.loc[flows['stock_id'].isin(needed_ext)].rename(columns={'stock_id': 'ticker'})
    flows['date'] = pd.to_datetime(flows['date'])
    flows = flows.loc[flows['date'].isin(cal_1207)].assign(net=lambda x: x['buy'] - x['sell'])
    ftypes = {'Foreign_Investor': 'foreign_net', 'Foreign_Dealer_Self': 'foreign_net', 'Investment_Trust': 'trust_net', 'Dealer_Hedging': 'dealer_net', 'Dealer_self': 'dealer_net', 'Dealer': 'dealer_net'}
    flows = flows.assign(bucket=flows['name'].map(ftypes)).groupby(['date', 'ticker', 'bucket'])['net'].sum().unstack().reset_index()
    margin = pd.read_csv(margin_path, dtype={'stock_id': str}).rename(columns={'stock_id': 'ticker', 'MarginPurchaseTodayBalance': 'margin_bal', 'ShortSaleTodayBalance': 'short_bal'})
    margin['date'] = pd.to_datetime(margin['date'])
    margin = margin.loc[margin['date'].isin(cal_1207) & margin['ticker'].isin(needed_ext), ['date', 'ticker', 'margin_bal', 'short_bal']]
    extra_t86_parts = []
    for folder, func in (('flow', parse_twse_t86), ('margin', parse_twse_margin)):
        upd = pd.concat([func(_verified_raw(p), str(pd.Timestamp(p.stem).date())) for p in sorted((D / folder).glob('????????.json'))], ignore_index=True)
        upd = upd.loc[upd['ticker'].isin(needed_ext)]
        if folder == 'flow':
            extra_t86_parts.append(upd)
            flows = pd.concat([flows, upd], ignore_index=True).drop_duplicates(['date', 'ticker'], keep='last')
        else:
            margin = pd.concat([margin, upd], ignore_index=True).drop_duplicates(['date', 'ticker'], keep='last')

    p_vol = prices_1207[['date', 'ticker', 'volume']].drop_duplicates(['date', 'ticker'], keep='last')
    tks_e = sorted(p_vol['ticker'].unique())
    vol_m = p_vol.pivot(index='date', columns='ticker', values='volume').reindex(index=cal_1207, columns=tks_e)
    denom_e = vol_m.rolling(20, min_periods=10).mean().shift(1)
    denom_e = denom_e.where(denom_e > 1e3)
    for_l1 = flows.pivot(index='date', columns='ticker', values='foreign_net').reindex(index=cal_1207, columns=tks_e).shift(1)
    tru_l1 = flows.pivot(index='date', columns='ticker', values='trust_net').reindex(index=cal_1207, columns=tks_e).shift(1)
    dlr_l1 = flows.pivot(index='date', columns='ticker', values='dealer_net').reindex(index=cal_1207, columns=tks_e).shift(1)
    m_l1 = margin.pivot(index='date', columns='ticker', values='margin_bal').reindex(index=cal_1207, columns=tks_e).astype(float).shift(1)
    s_l1 = margin.pivot(index='date', columns='ticker', values='short_bal').reindex(index=cal_1207, columns=tks_e).astype(float).shift(1)
    m_p5 = m_l1.shift(5)
    slow_stk_ext = pd.concat([
        pd.DataFrame(dict(
            date=cal_1207, ticker=tk,
            f_inst_foreign_1d=(for_l1[tk] / denom_e[tk]).clip(-3.0, 3.0).to_numpy(),
            f_inst_foreign_5d=(for_l1[tk].rolling(5, min_periods=3).sum() / (5.0 * denom_e[tk])).clip(-3.0, 3.0).to_numpy(),
            f_inst_trust_5d=(tru_l1[tk].rolling(5, min_periods=3).sum() / (5.0 * denom_e[tk])).clip(-3.0, 3.0).to_numpy(),
            f_inst_dealer_1d=(dlr_l1[tk] / denom_e[tk]).clip(-3.0, 3.0).to_numpy(),
            f_margin_chg5=((m_l1[tk] - m_p5[tk]) / (m_p5[tk].abs() + 50.0)).clip(-0.5, 0.5).to_numpy(),
            f_short_ratio=(s_l1[tk] / (m_l1[tk].abs() + 100.0)).clip(0.0, 1.0).to_numpy(),
        )) for tk in tks_e
    ], ignore_index=True).replace([np.inf, -np.inf], np.nan)

    us_names = ['SMH', 'TSM', 'SPY', 'XLF', '^VIX', '^TNX', '^IRX', 'TWD=X']
    us_file = ['SMH', 'TSM', 'SPY', 'XLF', 'VIX', 'TNX', 'IRX', 'TWD']
    us_raw = {sym: _verified_raw(D / f'macro/{key}.json') for sym, key in zip(us_names, us_file, strict=True)}
    macro_ext = parse_yahoo_macro(us_raw, cal_1207, datetime.combine(MONDAY.date(), datetime.min.time(), LOCAL) + pd.Timedelta(hours=19, minutes=50))
    us_sec_ext = build_us_7sector_table(sector_path, cal_1207)
    v5_asia_ext = build_v5_asia_nvda_macro_features(events_path, nikkei_path, cal_1207)
    v5_dh_ext = build_v5_dealer_hedge_features(inst_path, prices_1207, cal_1207, extra_t86=extra_t86_parts[0] if extra_t86_parts else None)

    panel_ext = add_v5_features(
        prices_1207, cal_1207,
        evening=evening_ext, futures_struct=fs_ext, tf_futures=tf_ext,
        slow_market=macro_ext, slow_stock=slow_stk_ext, us_sectors=us_sec_ext,
        v5_fut_term=v5_term_ext, v5_asia_macro=v5_asia_ext, v5_dealer_hedge=v5_dh_ext,
    )
    tue_bars_full = tue_bars.copy()
    tue_bars_full['adj_close'] = tue_bars_full['close']
    tue_bars_full['available_at'] = tue_bars_full['date'].dt.tz_localize(LOCAL) + pd.Timedelta(hours=16, minutes=30)
    prices_for_labels = pd.concat([prices_1207, tue_bars_full[fields]], ignore_index=True).sort_values(['date', 'ticker']).drop_duplicates(['date', 'ticker'], keep='last')
    targets_ext = build_targets(prices_for_labels, cal_1208, all_syms_ext)
    frame_ext = targets_ext.loc[targets_ext['date'].isin(cal_1207)].merge(panel_ext, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame_ext = frame_ext.drop(columns=[c for c in frame_ext.columns if c.endswith('_p')])

    ext_action_paths = sorted(list(action_paths) + list((D / 'actions').glob('??????.json')))
    stat_df_ext, _ = historical_statutory_actions(ext_action_paths)
    grid_176_rows = frame_ext.loc[frame_ext['date'].isin(days_176) & frame_ext['ticker'].isin(set(core50) | set(DEFAULT_EVALUATION_TICKERS))].copy()
    held_176_skel = pd.concat([grid_176_rows[['date', 'ticker', f'target_date_{h}']].rename(columns={f'target_date_{h}': 'target_date'}).assign(horizon=h) for h in HORIZONS], ignore_index=True)
    stat_map_176 = build_statutory_hurdle_map(held_176_skel, stat_df_ext, horizons=(1, 5, 10))

    ext_176_ref = pd.concat([
        grid_176_rows.loc[grid_176_rows['ticker'].isin(core50), ['date', 'ticker', f'return_{h}', f'target_date_{h}']]
        .rename(columns={f'return_{h}': 'actual_return', f'target_date_{h}': 'target_date'})
        .assign(horizon=h, reference=1.0, reference_threshold=0.5)
        for h in HORIZONS
    ], ignore_index=True)
    m_175_ref = ext_176_ref.loc[ext_176_ref['actual_return'].notna() & ext_176_ref['date'].lt(MONDAY)].copy()
    ext49_ref = m_175_ref.loc[m_175_ref['date'].ge(EXT_START)].copy()

    # =========================================================================
    # STAGE 3 (ROUND 1): Evaluate V4 Anchor + A1-A5 New V5 Architectures
    # =========================================================================
    print('\n=== ROUND 1: Evaluating V4 Anchor + 5 New V5 Embedding/Monotonic/Analog/Online Architectures ===', flush=True)
    with threadpool_limits(limits=1):
        v4_model, v4_dev_df = fit_v4_unified(frame_126, calendar, dev_folds, test_start)
        v4_126_stat = held_keys.merge(predict_v4_unified(v4_model, hist_rows_126, hurdle_map=stat_map_126), on=KEYS, how='left', validate='one_to_one')
        v4_176 = predict_v4_unified(v4_model, grid_176_rows, hurdle_map=stat_map_176)

    v5_catalog = build_v5_strategy_catalog()
    # Add Round-1 Lean-T1 Embedding variant (A6_LeanT1_DeepEmb) specifically to test embeddings on T+1 without slow dilution
    v5_catalog['A6_LeanT1_MonoCat_Emb'] = V5StrategyConfig(
        name='A6_LeanT1_MonoCat_Emb', family='mono_catboost',
        use_embeddings=True, use_monotone=True, use_online_prior=True, lean_t1=True, training_days=1008,
    )

    r1_results = {}
    dev_map: dict[str, pd.DataFrame] = {'V4_Unified': v4_dev_df}
    p126_map: dict[str, pd.DataFrame] = {'V4_Unified': v4_126_stat}
    p176_map: dict[str, pd.DataFrame] = {'V4_Unified': v4_176}
    suites_final = {}

    with threadpool_limits(limits=1):
        for name, cfg in v5_catalog.items():
            st0 = time.time()
            fold_parts = []
            for days in dev_folds:
                sf = fit_v5_suite(frame_126, calendar, days[0], cfg)
                dev_in = frame_126.loc[frame_126['date'].isin(days) & frame_126['ticker'].isin(TRAINING_TICKERS)].copy()
                fold_parts.append(predict_v5_suite(sf, dev_in, full_frame_for_online=frame_126))
            dev_df = pd.concat(fold_parts, ignore_index=True)
            dev_sc = _score_df(dev_df, dev_ref_all)

            s_fin = fit_v5_suite(frame_126, calendar, test_start, cfg)
            p126 = held_keys.merge(predict_v5_suite(s_fin, hist_rows_126, full_frame_for_online=frame_126, hurdle_map=stat_map_126), on=KEYS, how='left', validate='one_to_one')
            p176 = predict_v5_suite(s_fin, grid_176_rows, full_frame_for_online=frame_ext, calendar_override=cal_1207, hurdle_map=stat_map_176)

            sc126 = _score_df(p126, held)
            p175_core = p176.loc[p176['ticker'].isin(core50)].merge(m_175_ref[KEYS], on=KEYS, how='inner')
            p49_core = p176.loc[p176['ticker'].isin(core50)].merge(ext49_ref[KEYS], on=KEYS, how='inner')
            sc175 = _score_df(p175_core, m_175_ref)
            sc49 = _score_df(p49_core, ext49_ref)

            dev_map[name], p126_map[name], p176_map[name], suites_final[name] = dev_df, p126, p176, s_fin
            r1_results[name] = dict(
                elapsed_sec=round(time.time() - st0, 1),
                dev_brier={str(h): round(dev_sc[str(h)]['brier'], 5) for h in HORIZONS},
                holdout_126d=sc126,
                replay_175d=sc175,
                extension_49d=sc49,
            )
            print(
                f'  [{name:26s}] ({time.time()-st0:4.1f}s) '
                + 'DEV_B: ' + ' '.join(f'H{h}={dev_sc[str(h)]["brier"]:.5f}' for h in HORIZONS)
                + ' | 126d: ' + ' '.join(f'H{h}={sc126[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS)
                + ' | 49d_BEAR: ' + ' '.join(f'H{h}={sc49[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS),
                flush=True,
            )

    # =========================================================================
    # STAGE 4 (ROUND 2): Autonomous Dev-Driven Synthesis -> V5 Champion!
    #   Strictly fits BIN log-odds weights on Fixed-10 dev folds across
    #   V4_Unified + top dev-performing V5 embedding/monotonic/analog/online models!
    # =========================================================================
    print('\n=== ROUND 2: Autonomous Dev-Driven Synthesis -> V5 Champion ===', flush=True)
    cand_names = list(dev_map.keys())
    v5_weights = {}
    v5_dev_parts, v5_126_parts, v5_176_parts = [], [], []
    # Also build V5_BearGuard (higher weight on monotonic + online-regime-cure for long horizons, selected by dev worst-fold Brier!)
    bg_weights = {}
    bg_dev_parts, bg_126_parts, bg_176_parts = [], [], []

    for h in HORIZONS:
        hs = str(h)
        # Rank strictly on Fixed-10 dev Brier!
        dev_b_by_c = {}
        for c in cand_names:
            sub_d = dev_map[c].loc[dev_map[c]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
            y_d = sub_d['actual_return'].gt(0.0).to_numpy(dtype=float)
            p_d = sub_d['probability_up'].to_numpy(dtype=float)
            dev_b_by_c[c] = float(np.mean((p_d - y_d) ** 2))
        ranked = sorted(cand_names, key=lambda c: dev_b_by_c[c])
        # Always allow V4_Unified + top 3 distinct V5 architectures into BIN pool
        chosen = list(dict.fromkeys([ranked[0], 'V4_Unified', *ranked[:4]]))[:4]
        ref0 = dev_map[chosen[0]].loc[dev_map[chosen[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
        mat_d = np.column_stack([dev_map[c].loc[dev_map[c]['horizon'].eq(h)].sort_values(['date', 'ticker'])['probability_up'].to_numpy(dtype=float) for c in chosen])
        y_d = ref0['actual_return'].gt(0.0).to_numpy(dtype=float)
        w_h = bin_log_odds_pool(mat_d, y_d, corr_penalty=0.22, l2_penalty=0.05)
        v5_weights[hs] = dict(zip(chosen, [round(float(x), 4) for x in w_h], strict=True))
        p_dev_v5 = apply_log_odds_pool(mat_d, w_h)
        v5_dev_parts.append(ref0[[*KEYS, 'actual_return']].assign(probability_up=p_dev_v5, threshold=0.5))
        print(f'  H={h:2d} V5_Champion DEV_B={float(np.mean((p_dev_v5 - y_d)**2)):.5f} | weights={v5_weights[hs]}', flush=True)

        for src_map, dst_list in ((p126_map, v5_126_parts), (p176_map, v5_176_parts)):
            r0 = src_map[chosen[0]].loc[src_map[chosen[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
            m = np.column_stack([src_map[c].loc[src_map[c]['horizon'].eq(h)].sort_values(['date', 'ticker'])['probability_up'].to_numpy(dtype=float) for c in chosen])
            dst_list.append(r0.assign(probability_up=apply_log_odds_pool(m, w_h), threshold=0.5))

        # Bear-Guard Balanced Variant (equal blend of top-2 monotonic/online/analog + V4 for regime robustness)
        bg_pool = [c for c in ('V4_Unified', 'A1_Monotonic_LightGBM_Emb', 'A2_Monotonic_CatBoost_Emb', 'A5_Online_Regime_Cure', 'A3_Embedding_kNN_Analog') if c in dev_map]
        bg_chosen = sorted(bg_pool, key=lambda c: dev_b_by_c[c])[:4]
        ref_bg = dev_map[bg_chosen[0]].loc[dev_map[bg_chosen[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
        mat_bg = np.column_stack([dev_map[c].loc[dev_map[c]['horizon'].eq(h)].sort_values(['date', 'ticker'])['probability_up'].to_numpy(dtype=float) for c in bg_chosen])
        # Stronger correlation penalty (0.45) forces diversity across online-prior / monotonic / analog families
        w_bg = bin_log_odds_pool(mat_bg, y_d, corr_penalty=0.45, l2_penalty=0.08)
        bg_weights[hs] = dict(zip(bg_chosen, [round(float(x), 4) for x in w_bg], strict=True))
        bg_dev_parts.append(ref_bg[[*KEYS, 'actual_return']].assign(probability_up=apply_log_odds_pool(mat_bg, w_bg), threshold=0.5))
        for src_map, dst_list in ((p126_map, bg_126_parts), (p176_map, bg_176_parts)):
            r0 = src_map[bg_chosen[0]].loc[src_map[bg_chosen[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
            m = np.column_stack([src_map[c].loc[src_map[c]['horizon'].eq(h)].sort_values(['date', 'ticker'])['probability_up'].to_numpy(dtype=float) for c in bg_chosen])
            dst_list.append(r0.assign(probability_up=apply_log_odds_pool(m, w_bg), threshold=0.5))

    v5_dev_df = pd.concat(v5_dev_parts, ignore_index=True)
    v5_126_df = pd.concat(v5_126_parts, ignore_index=True)
    v5_176_df = pd.concat(v5_176_parts, ignore_index=True)

    bg_126_df = pd.concat(bg_126_parts, ignore_index=True)
    bg_176_df = pd.concat(bg_176_parts, ignore_index=True)

    sc_v5_dev = _score_df(v5_dev_df, dev_ref_all)
    sc_v5_126 = _score_df(v5_126_df, held)
    sc_v5_175 = _score_df(v5_176_df.loc[v5_176_df['ticker'].isin(core50)].merge(m_175_ref[KEYS], on=KEYS, how='inner'), m_175_ref)
    sc_v5_49 = _score_df(v5_176_df.loc[v5_176_df['ticker'].isin(core50)].merge(ext49_ref[KEYS], on=KEYS, how='inner'), ext49_ref)

    sc_bg_126 = _score_df(bg_126_df, held)
    sc_bg_175 = _score_df(bg_176_df.loc[bg_176_df['ticker'].isin(core50)].merge(m_175_ref[KEYS], on=KEYS, how='inner'), m_175_ref)
    sc_bg_49 = _score_df(bg_176_df.loc[bg_176_df['ticker'].isin(core50)].merge(ext49_ref[KEYS], on=KEYS, how='inner'), ext49_ref)

    print('\n=== V5 CHAMPION FULL SCOREBOARD ===', flush=True)
    for lbl, s126, s175, s49 in (('V5_Champion', sc_v5_126, sc_v5_175, sc_v5_49), ('V5_BearGuard', sc_bg_126, sc_bg_175, sc_bg_49)):
        print(f'  --- {lbl} ---', flush=True)
        for h in HORIZONS:
            hs = str(h)
            a, b, c = s126[hs], s175[hs], s49[hs]
            iv = a.get('interval') or {}
            print(
                f'    H={h:2d}: 126d={a["accuracy"]*100:.2f}% (B={a["brier"]:.5f}, ΔvsV1={a["date_delta"]*100:+.2f}pp CI=[{iv.get("lower",0)*100:+.2f}%,{iv.get("upper",0)*100:+.2f}%], Bal={a["balanced_accuracy"]*100:.1f}%, W5={a["weakest5_n20_mean"]*100:.1f}%, >=75%={a["stocks_ge_75_n20"]}/{a["stocks_n20_count"]}) '
                f'| 175d={b["accuracy"]*100:.2f}% (B={b["brier"]:.5f}) '
                f'| 49d_BEAR={c["accuracy"]*100:.2f}% (B={c["brier"]:.5f}, Rec={c["recall"]["up"]*100:.1f}%/{c["recall"]["not_up"]*100:.1f}%)',
                flush=True,
            )

    # =========================================================================
    # STAGE 5: 41-Day 19:50 Multi-Contract TAIFEX Tick Replay (2,050 slots!)
    # =========================================================================
    print('\n=== STAGE 5: 41-Day 19:50 Multi-Contract TAIFEX Tick Replay ===', flush=True)
    tick_days = sorted(d for d in night_1950_all if d < MONDAY)
    t1_v5_base = v5_176_df.loc[v5_176_df['horizon'].eq(1) & v5_176_df['ticker'].isin(core50) & v5_176_df['date'].isin(tick_days)].copy()
    t1_v4_base = v4_176.loc[v4_176['horizon'].eq(1) & v4_176['ticker'].isin(core50) & v4_176['date'].isin(tick_days)].copy()
    t1_v5_1950 = apply_1950_evening_overlay(t1_v5_base, grid_176_rows, night_1950_all)
    t1_v4_1950 = apply_1950_evening_overlay(t1_v4_base, grid_176_rows, night_1950_all)
    tick_ref = m_175_ref.loc[m_175_ref['horizon'].eq(1) & m_175_ref['date'].isin(tick_days)].copy()
    sc_tk_v4_0 = _score_df(t1_v4_base, tick_ref)['1']
    sc_tk_v4_1 = _score_df(t1_v4_1950, tick_ref)['1']
    sc_tk_v5_0 = _score_df(t1_v5_base, tick_ref)['1']
    sc_tk_v5_1 = _score_df(t1_v5_1950, tick_ref)['1']
    print(f'  {len(tick_days)}d ({len(tick_ref)} slots) V4: 15:00={sc_tk_v4_0["accuracy"]*100:.2f}% (B={sc_tk_v4_0["brier"]:.5f}) -> 19:50_multi={sc_tk_v4_1["accuracy"]*100:.2f}% (B={sc_tk_v4_1["brier"]:.5f})', flush=True)
    print(f'  {len(tick_days)}d ({len(tick_ref)} slots) V5: 15:00={sc_tk_v5_0["accuracy"]*100:.2f}% (B={sc_tk_v5_0["brier"]:.5f}) -> 19:50_multi={sc_tk_v5_1["accuracy"]*100:.2f}% (B={sc_tk_v5_1["brier"]:.5f})', flush=True)

    # =========================================================================
    # STAGE 6: Monday 2026-12-07 -> Tuesday 2026-12-08 Scoring + 75% Risk-Coverage Curve
    # =========================================================================
    mon_t1_v5 = v5_176_df.loc[v5_176_df['date'].eq(MONDAY) & v5_176_df['horizon'].eq(1) & v5_176_df['ticker'].isin(core50)].copy()
    mon_t1_v5_1950 = apply_1950_evening_overlay(mon_t1_v5, grid_176_rows, {MONDAY: mon_ticks})
    mon_t1_bg = bg_176_df.loc[bg_176_df['date'].eq(MONDAY) & bg_176_df['horizon'].eq(1) & bg_176_df['ticker'].isin(core50)].copy()

    monday_v5 = {}
    for lbl, dfm in (('V5_Champion_1500', mon_t1_v5), ('V5_Champion_1950', mon_t1_v5_1950), ('V5_BearGuard_1500', mon_t1_bg)):
        y = dfm['actual_return'].gt(0.0).to_numpy(dtype=float)
        p = dfm['probability_up'].to_numpy(dtype=float)
        hits = int(np.sum((p >= 0.5) == y))
        monday_v5[lbl] = dict(hits=hits, total=len(dfm), accuracy=round(hits / len(dfm), 5), brier=round(float(np.mean((p - y) ** 2)), 5), pred_up=int((p >= 0.5).sum()))
        print(f'  Monday 12/07 [{lbl:20s}]: {hits}/{len(dfm)} ({hits/len(dfm)*100:.2f}%) Brier={monday_v5[lbl]["brier"]:.5f} PredUp={monday_v5[lbl]["pred_up"]}', flush=True)

    # 75% Feasibility & Selective Risk-Coverage Curve on 126d Holdout
    rc_curve = {str(h): _risk_coverage_curve(v5_126_df.loc[v5_126_df['horizon'].eq(h)]) for h in HORIZONS}
    print('\n=== 75% Target Selective Confidence-Coverage Curve (V5 Champion, 126d Holdout) ===', flush=True)
    for h in HORIZONS:
        print(f'  H={h:2d}: ' + ' | '.join(f'{k}={v["accuracy"]*100:.2f}% (n={v["n"]})' for k, v in rc_curve[str(h)].items()), flush=True)

    # Save report & predictions privately
    report = dict(
        evidence='historical_reconstruction',
        actual_issue_days=0,
        elapsed_sec=round(time.time() - t0, 1),
        prefix_audit=prefix_v5,
        perturbation_audit=pert_audit,
        round1_architectures=r1_results,
        v5_champion_weights=v5_weights,
        v5_bearguard_weights=bg_weights,
        v5_champion_dev=sc_v5_dev,
        v5_champion_126d=sc_v5_126,
        v5_champion_175d=sc_v5_175,
        v5_champion_49d_bear=sc_v5_49,
        v5_bearguard_126d=sc_bg_126,
        v5_bearguard_175d=sc_bg_175,
        v5_bearguard_49d_bear=sc_bg_49,
        tick_replay_40d=dict(days=len(tick_days), slots=len(tick_ref), v4_1500=sc_tk_v4_0, v4_1950=sc_tk_v4_1, v5_1500=sc_tk_v5_0, v5_1950=sc_tk_v5_1),
        monday_20261207_v5=monday_v5,
        risk_coverage_126d=rc_curve,
    )
    _write_json(out / 'report.json', report)
    v5_126_df.to_parquet(out / 'v5_126d_predictions.parquet', index=False)
    v5_176_df.to_parquet(out / 'v5_176d_predictions.parquet', index=False)
    print(f'\nV5 Autonomous Sprint complete in {report["elapsed_sec"]:.1f}s -> {out / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
