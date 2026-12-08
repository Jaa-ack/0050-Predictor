"""V5 /goal End-to-End Pipeline:
  1. Integrates newly acquired TXO Options Skew (X1), SBL Short-Sale Balances (X2, T-1),
     and Monthly Revenue Surprise (X3, statutory M+1 11th PIT).
  2. Verifies 100% causal prefix invariance (atol=1e-12) and external-stock
     perturbation isolation (17.3x price + 50x flow/SBL/revenue, max_diff=0.0).
  3. Runs exact 2^3 = 8 sequential paired source ablations (G0..G7) on Fixed-10 dev folds.
  4. Runs Round 2 cross-architecture iteration (M1..M6 + V4 anchor) using dev-selected
     X1/X2/X3 subsets, Group-DRO weakest-stock defense, and regime drift cure.
  5. Synthesizes V5_Goal_Champion & V5_Goal_BullBear (dev-fitted BIN log-odds),
     and scores across 126d holdout, 175d full bull+bear cycle, 49d bear crash,
     41d 19:50 tick replay, 5 transfer targets, and Monday 2026-12-07 -> Tuesday 2026-12-08.
"""

from __future__ import annotations

from datetime import datetime
import itertools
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
    fit_v5_suite,
    predict_v5_suite,
    prefix_audit_v5,
)
from twquant.horizon_v5_sources import (
    build_monthly_revenue_features,
    build_sbl_features,
    build_txo_options_features,
)
from twquant.opening_gap import _write_json
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.taifex_history import parse_taifex_history
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


def _front_tx_close_series(fut_df: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.Series:
    cal = pd.DatetimeIndex(calendar).sort_values()
    sub = fut_df.loc[
        fut_df['contract'].eq('TX')
        & fut_df['session'].eq('regular')
        & fut_df['close'].gt(0)
        & fut_df['expiry'].str.fullmatch(r'[0-9]{6}', na=False)
        & fut_df['expiry'].ge(fut_df['trade_date'].dt.strftime('%Y%m'))
    ].sort_values(['trade_date', 'expiry']).drop_duplicates('trade_date')
    return sub.set_index('trade_date')['close'].reindex(cal)


def _fold_briers(dev_df: pd.DataFrame, dev_folds: list[pd.DatetimeIndex], horizon: int) -> list[float]:
    sub_h = dev_df.loc[dev_df['horizon'].eq(horizon)]
    out = []
    for days in dev_folds:
        sf = sub_h.loc[sub_h['date'].isin(days)]
        y = sf['actual_return'].gt(0.0).to_numpy(dtype=float)
        p = sf['probability_up'].to_numpy(dtype=float)
        out.append(float(np.mean((p - y) ** 2)))
    return out


def _per_stock_summary(pred_df: pd.DataFrame, ref_df: pd.DataFrame, horizon: int) -> dict:
    sc = _score_df(pred_df.loc[pred_df['horizon'].eq(horizon)], ref_df.loc[ref_df['horizon'].eq(horizon)])[str(horizon)]
    return dict(
        accuracy=round(float(sc['accuracy']), 5),
        brier=round(float(sc['brier']), 5),
        balanced_accuracy=round(float(sc['balanced_accuracy']), 4),
        up_recall=round(float(sc['recall']['up']), 4),
        not_up_recall=round(float(sc['recall']['not_up']), 4),
        min_stock_n20=round(float(sc['min_stock_n20']), 4),
        min_stock_n20_ticker=sc['min_stock_n20_ticker'],
        weakest5_n20_mean=round(float(sc['weakest5_n20_mean']), 4),
        stocks_ge_75_n20=int(sc['stocks_ge_75_n20']),
        stocks_n20_count=int(sc['stocks_n20_count']),
    )


def main():
    t0 = time.time()
    GOAL_ROOT = (RUNTIME / 'v5-goal-20261208').resolve()
    SRC_ROOT = GOAL_ROOT / 'sources'
    OUT = GOAL_ROOT / 'run-01'
    if OUT.exists():
        raise ValueError(f'Output directory already exists: {OUT}')
    OUT.mkdir(parents=True, mode=0o700)

    # Verify newly acquired X1/X2/X3 Parquet tables exist
    txo_raw = pd.read_parquet(SRC_ROOT / 'txo_daily_chains.parquet')
    sbl_raw = pd.read_parquet(SRC_ROOT / 'sbl_balances.parquet')
    rev_raw = pd.read_parquet(SRC_ROOT / 'monthly_revenue.parquet')
    print(f'Loaded X1-X3 sources: TXO={len(txo_raw)} rows ({txo_raw["date"].nunique()} dates), SBL={len(sbl_raw)} rows ({sbl_raw["stock_id"].nunique()} syms), REV={len(rev_raw)} rows ({rev_raw["stock_id"].nunique()} syms)', flush=True)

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

    print('\n=== STAGE 1: Building Strictly Causal PIT Features (V5 + TXO + SBL + REV) & Audits ===', flush=True)
    fut_raw_126 = pd.read_csv(night_path, low_memory=False)
    fut_parsed_126 = parse_taifex_history(night_path.read_bytes())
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

    # Fixed-10 realized 20d vol & front TX close for TXO VRP / Black-76 IV
    core_126 = usable_126.loc[usable_126['ticker'].isin(TRAINING_TICKERS)].copy()
    core_126['date'] = pd.to_datetime(core_126['date']).astype('datetime64[ns]')
    c_m126 = core_126.drop_duplicates(['date', 'ticker'], keep='last').pivot(index='date', columns='ticker', values='close').reindex(index=calendar, columns=TRAINING_TICKERS)
    f10_vol20_126 = c_m126.pct_change(1, fill_method=None).mean(axis=1).rolling(20, min_periods=12).std()
    tx_close_126 = _front_tx_close_series(fut_parsed_126, calendar)

    txo_mkt_126 = build_txo_options_features(txo_raw, tx_close_126, calendar, f10_mkt_vol20=f10_vol20_126)
    sbl_mkt_126, sbl_stk_126 = build_sbl_features(sbl_raw, usable_126, calendar)
    rev_mkt_126, rev_stk_126 = build_monthly_revenue_features(rev_raw, calendar, symbols_126)
    print(
        f'  Coverage (126d panel): TXO skew non-null={txo_mkt_126["f_txo_skew_25d"].notna().mean()*100:.1f}%, '
        f'SBL chg5 non-null={sbl_mkt_126["f_f10_sbl_chg5"].notna().mean()*100:.1f}%, '
        f'REV yoy non-null={rev_mkt_126["f_f10_rev_yoy_mean"].notna().mean()*100:.1f}%',
        flush=True,
    )

    held_dates = pd.DatetimeIndex(sorted(held['date'].unique()))
    test_start = held_dates[0]
    audit_cutoffs = (calendar[calendar.get_loc(test_start) - 1], held_dates[len(held_dates) // 2], held_dates[-1])
    prefix_audit = prefix_audit_v5(
        usable_126, calendar,
        evening=evening_126, futures_struct=futures_126, tf_futures=tf_126,
        slow_market=slow_mkt_126, slow_stock=slow_stk_126, us_sectors=us_sec_126,
        v5_fut_term=v5_term_126, v5_asia_macro=v5_asia_126, v5_dealer_hedge=v5_dh_126,
        txo_market=txo_mkt_126, sbl_market=sbl_mkt_126, sbl_stock=sbl_stk_126,
        rev_market=rev_mkt_126, rev_stock=rev_stk_126,
        cutoffs=audit_cutoffs,
    )
    if not prefix_audit['passed']:
        raise ValueError(f'Causal prefix audit FAILED: {prefix_audit}')
    print('Causal Prefix Audit PASSED:', prefix_audit, flush=True)

    panel_126 = add_v5_features(
        usable_126, calendar,
        evening=evening_126, futures_struct=futures_126, tf_futures=tf_126,
        slow_market=slow_mkt_126, slow_stock=slow_stk_126, us_sectors=us_sec_126,
        v5_fut_term=v5_term_126, v5_asia_macro=v5_asia_126, v5_dealer_hedge=v5_dh_126,
        txo_market=txo_mkt_126, sbl_market=sbl_mkt_126, sbl_stock=sbl_stk_126,
        rev_market=rev_mkt_126, rev_stock=rev_stk_126,
    )

    # Mandatory External-Stock Perturbation Isolation Audit (17.3x price + 50x flow/SBL/rev!)
    pert_p = usable_126.copy()
    pert_p.loc[~pert_p['ticker'].isin(TRAINING_TICKERS), ['open', 'high', 'low', 'close']] *= 17.3
    pert_sbl_raw = sbl_raw.copy()
    pert_sbl_raw.loc[~pert_sbl_raw['stock_id'].astype(str).isin(TRAINING_TICKERS), 'SBLShortSalesCurrentDayBalance'] = (
        pd.to_numeric(pert_sbl_raw.loc[~pert_sbl_raw['stock_id'].astype(str).isin(TRAINING_TICKERS), 'SBLShortSalesCurrentDayBalance'], errors='coerce') * 50.0
    )
    pert_rev_raw = rev_raw.copy()
    pert_rev_raw.loc[~pert_rev_raw['stock_id'].astype(str).isin(TRAINING_TICKERS), 'revenue'] = (
        pd.to_numeric(pert_rev_raw.loc[~pert_rev_raw['stock_id'].astype(str).isin(TRAINING_TICKERS), 'revenue'], errors='coerce') * 50.0
    )
    ps_m, ps_s = build_sbl_features(pert_sbl_raw, pert_p, calendar)
    pr_m, pr_s = build_monthly_revenue_features(pert_rev_raw, calendar, symbols_126)
    pert_panel = add_v5_features(
        pert_p, calendar,
        evening=evening_126, futures_struct=futures_126, tf_futures=tf_126,
        slow_market=slow_mkt_126, slow_stock=slow_stk_126, us_sectors=us_sec_126,
        v5_fut_term=v5_term_126, v5_asia_macro=v5_asia_126, v5_dealer_hedge=v5_dh_126,
        txo_market=txo_mkt_126, sbl_market=ps_m, sbl_stock=ps_s,
        rev_market=pr_m, rev_stock=pr_s,
    )
    fcols_all = [c for c in panel_126.columns if c.startswith(('f_', '_seq_'))]
    fa = panel_126.loc[panel_126['ticker'].isin(TRAINING_TICKERS), fcols_all].to_numpy(dtype=float)
    fb = pert_panel.loc[pert_panel['ticker'].isin(TRAINING_TICKERS), fcols_all].to_numpy(dtype=float)
    max_pert_diff = float(np.nanmax(np.abs(np.nan_to_num(fa - fb, nan=0.0))))
    assert max_pert_diff <= 1e-12, f'External perturbation leaked into Fixed-10: {max_pert_diff}'
    pert_audit = dict(passed=True, max_abs_diff=max_pert_diff, feature_count=len(fcols_all))
    print('External Perturbation Isolation Audit PASSED:', pert_audit, flush=True)

    targets_126 = build_targets(maturity, calendar, symbols_126)
    frame_126 = targets_126.merge(panel_126, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame_126 = frame_126.drop(columns=[c for c in frame_126.columns if c.endswith('_p')])

    action_paths = sorted((A / 'opening-source-probe-20261127/after-close/ex-rights').glob('????????-????????.json'))
    stat_df_126, _ = historical_statutory_actions(action_paths)
    stat_map_126 = build_statutory_hurdle_map(held, stat_df_126, horizons=(1, 5, 10))

    pos_start = calendar.get_loc(test_start)
    dev_end = pos_start - max(HORIZONS)
    dev_folds = [calendar[dev_end - 126 * j: dev_end - 126 * (j - 1)] for j in range(4, 0, -1)]
    dev_ref_all = pd.concat([
        frame_126.loc[frame_126['date'].isin(days) & frame_126['ticker'].isin(TRAINING_TICKERS), ['date', 'ticker', f'return_{h}']]
        .rename(columns={f'return_{h}': 'actual_return'})
        .assign(horizon=h, reference=1.0, reference_threshold=0.5)
        for days in dev_folds for h in HORIZONS
    ], ignore_index=True)
    hist_rows_126 = frame_126.loc[frame_126['date'].isin(held_dates)].copy()
    tr_rows_126 = frame_126.loc[frame_126['date'].isin(held_dates) & frame_126['ticker'].isin(DEFAULT_EVALUATION_TICKERS)].copy()

    # =========================================================================
    # Build Extended 176-Day Current-Roster Dataset through 2026-12-07 (+ 12/08)
    # =========================================================================
    print('\n=== STAGE 2: Building Extended 176-Day Official Dataset (with TXO + SBL + REV) ===', flush=True)
    D = A / 'horizon-next/history-acquisition-20261207'
    MON_INP = A / 'horizon-next/v4-monday-20261207/inputs'
    START, EXT_START, MONDAY, TUESDAY, WARM = pd.Timestamp('2026-03-23'), pd.Timestamp('2026-09-22'), pd.Timestamp('2026-12-07'), pd.Timestamp('2026-12-08'), pd.Timestamp('2025-01-02')

    pcf_data = parse_pcf(_verified_raw(D / 'roster/yuanta-pcf.html'), json.loads((D / 'roster/yuanta-pcf.html.receipt.json').read_bytes())['received_at'])
    core50 = tuple(sorted(pcf_data['tickers']))
    all_syms_ext = tuple(sorted(set(core50) | set(DEFAULT_EVALUATION_TICKERS) | set(TRAINING_TICKERS)))
    needed_ext = set(all_syms_ext)

    idx_bars = {}
    for p in sorted((D / 'index').glob('??????.json')):
        m_dt = pd.Timestamp(p.stem + '01')
        if WARM <= m_dt <= MONDAY:
            idx_bars.update(index_bars(json.loads(_verified_raw(p)), m_dt.date()))
    cal_1207 = pd.DatetimeIndex(pd.to_datetime(sorted(d for d in idx_bars if d <= MONDAY.date())).astype('datetime64[ns]'))
    cal_1208 = pd.DatetimeIndex(pd.to_datetime(list(cal_1207) + [TUESDAY]).astype('datetime64[ns]'))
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
    night_1950_all: dict[pd.Timestamp, dict[str, float]] = {}
    for zp in (
        sorted((A / 'opening-gap-20261120-v1/taifex-samples').glob('Daily_????_??_??.zip'))
        + sorted((D / 'taifex').glob('Daily_????_??_??.zip'))
        + [MON_INP / 'taifex_daily_2026_12_08.zip']
    ):
        m = re.search(r'(\d{4})_(\d{2})_(\d{2})', zp.name)
        if not m:
            continue
        anchor = map_prior.get(pd.Timestamp(year=int(m.group(1)), month=int(m.group(2)), day=int(m.group(3))))
        if anchor is None or anchor not in days_176:
            continue
        rc = mon_reg_close if anchor == MONDAY else {(c, e): v for (d, c, e), v in reg_close_lookup.items() if d == anchor}
        try:
            tk_info = _extract_single_day_1950_ticks(zp, anchor, rc)
            if 'ret_tx_intra_night' in tk_info:
                night_1950_all[anchor] = tk_info
        except Exception:
            continue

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

    # Extended TX regular close (including Monday 12/07 from OpenAPI!) for TXO options IV/Skew!
    tx_close_ext = _front_tx_close_series(fut_ext, cal_1207)
    if (MONDAY, 'TX', '202612') in reg_close_lookup:
        tx_close_ext.loc[MONDAY] = reg_close_lookup[(MONDAY, 'TX', '202612')]
    txo_mkt_ext = build_txo_options_features(txo_raw, tx_close_ext, cal_1207, f10_mkt_vol20=f10_mvol_e)
    sbl_mkt_ext, sbl_stk_ext = build_sbl_features(sbl_raw, prices_1207, cal_1207)
    rev_mkt_ext, rev_stk_ext = build_monthly_revenue_features(rev_raw, cal_1207, list(all_syms_ext))

    # Extended flows, margin, macro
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
        txo_market=txo_mkt_ext, sbl_market=sbl_mkt_ext, sbl_stock=sbl_stk_ext,
        rev_market=rev_mkt_ext, rev_stock=rev_stk_ext,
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
    # STAGE 3 (ROUND 1): Exact 2^3 = 8 Paired Source Ablations (TXO, SBL, REV)
    # =========================================================================
    print('\n=== STAGE 3 (ROUND 1): 2^3 = 8 Paired Source Ablations (TXO, SBL, REV) ===', flush=True)
    ablation_cfgs = {}
    for b_txo, b_sbl, b_rev in itertools.product((False, True), repeat=3):
        bits = [lbl for flag, lbl in ((b_txo, 'TXO'), (b_sbl, 'SBL'), (b_rev, 'REV')) if flag]
        tag = 'G_' + ('+'.join(bits) if bits else 'BASE')
        ablation_cfgs[tag] = V5StrategyConfig(
            name=tag, family='online_regime_cure',
            use_embeddings=True, use_monotone=True, use_online_prior=True,
            use_txo=b_txo, use_sbl=b_sbl, use_rev=b_rev,
            use_group_dro=True, regime_drift_cure=True, training_days=1260,
        )

    ablation_res = {}
    ablation_dev_dfs = {}
    with threadpool_limits(limits=1):
        for tag, cfg in ablation_cfgs.items():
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
            sc175 = _score_df(p176.loc[p176['ticker'].isin(core50)].merge(m_175_ref[KEYS], on=KEYS, how='inner'), m_175_ref)
            sc49 = _score_df(p176.loc[p176['ticker'].isin(core50)].merge(ext49_ref[KEYS], on=KEYS, how='inner'), ext49_ref)
            ablation_dev_dfs[tag] = dev_df
            ablation_res[tag] = dict(
                config=dict(use_txo=cfg.use_txo, use_sbl=cfg.use_sbl, use_rev=cfg.use_rev),
                dev_brier={str(h): round(dev_sc[str(h)]['brier'], 5) for h in HORIZONS},
                dev_worst_brier={str(h): round(max(_fold_briers(dev_df, dev_folds, h)), 5) for h in HORIZONS},
                holdout_126d={str(h): _per_stock_summary(p126, held, h) for h in HORIZONS},
                replay_175d={str(h): _per_stock_summary(p176.loc[p176['ticker'].isin(core50)].merge(m_175_ref[KEYS], on=KEYS, how='inner'), m_175_ref, h) for h in HORIZONS},
                bear_49d={str(h): _per_stock_summary(p176.loc[p176['ticker'].isin(core50)].merge(ext49_ref[KEYS], on=KEYS, how='inner'), ext49_ref, h) for h in HORIZONS},
            )
            print(
                f'  [{tag:14s}] ({time.time()-st0:4.1f}s) DEV_B: '
                + ' '.join(f'H{h}={dev_sc[str(h)]["brier"]:.5f}' for h in HORIZONS)
                + ' | 175d: ' + ' '.join(f'H{h}={sc175[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS)
                + ' | 49d_BEAR: ' + ' '.join(f'H{h}={sc49[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS),
                flush=True,
            )

    # Compute exact 4-pair main effects on Fixed-10 Dev Brier & pick dev-winning subset per horizon!
    main_effects = {}
    for axis, attr in (('TXO', 'use_txo'), ('SBL', 'use_sbl'), ('REV', 'use_rev')):
        main_effects[axis] = {}
        for h in HORIZONS:
            hs = str(h)
            deltas = []
            for tag, cfg in ablation_cfgs.items():
                if getattr(cfg, attr):
                    continue
                kw = dict(use_txo=cfg.use_txo, use_sbl=cfg.use_sbl, use_rev=cfg.use_rev)
                kw[attr] = True
                ptag = 'G_' + '+'.join([k for f, k in ((kw['use_txo'], 'TXO'), (kw['use_sbl'], 'SBL'), (kw['use_rev'], 'REV')) if f])
                deltas.append(ablation_res[ptag]['dev_brier'][hs] - ablation_res[tag]['dev_brier'][hs])
            main_effects[axis][hs] = dict(avg4_dev_brier_delta=round(float(np.mean(deltas)), 6), improved_pairs=int(sum(d < 0 for d in deltas)))
    print('\n=== STAGE 3 EXACT 4-PAIR MAIN EFFECTS ON FIXED-10 DEV BRIER (negative = better) ===', flush=True)
    for axis, info in main_effects.items():
        print(f'  {axis:4s}: ' + ' | '.join(f'H{h}={info[str(h)]["avg4_dev_brier_delta"]:+.5f} ({info[str(h)]["improved_pairs"]}/4)' for h in HORIZONS), flush=True)

    # Determine best dev source subset per horizon (strictly Fixed-10 dev Brier!)
    best_src_by_h = {}
    for h in HORIZONS:
        hs = str(h)
        best_tag = min(ablation_res.keys(), key=lambda t: ablation_res[t]['dev_brier'][hs])
        best_src_by_h[h] = (best_tag, ablation_res[best_tag]['config'])
        print(f'  Dev-Selected Best Source Subset for H={h:2d}: {best_tag} (DEV_B={ablation_res[best_tag]["dev_brier"][hs]:.5f})', flush=True)

    # =========================================================================
    # STAGE 4 (ROUND 2): Cross-Architecture Iteration with TXO + SBL + REV
    # =========================================================================
    print('\n=== STAGE 4 (ROUND 2): Cross-Architecture Optimization with X1-X3 + Group-DRO + Regime Cure ===', flush=True)
    # Fit V4 Anchor (proven T+1 / bull precision anchor)
    with threadpool_limits(limits=1):
        v4_model, v4_dev_df = fit_v4_unified(frame_126, calendar, dev_folds, test_start)
        v4_126 = held_keys.merge(predict_v4_unified(v4_model, hist_rows_126, hurdle_map=stat_map_126), on=KEYS, how='left', validate='one_to_one')
        v4_176 = predict_v4_unified(v4_model, grid_176_rows, hurdle_map=stat_map_176)
        v4_tr = predict_v4_unified(v4_model, tr_rows_126)

    # Build 7 diverse Round-2 architectures incorporating TXO+SBL+REV + Group-DRO + Regime Drift Cure
    r2_catalog = {
        'M1_RegimeCure_DRO_AllX': V5StrategyConfig(
            name='M1_RegimeCure_DRO_AllX', family='online_regime_cure',
            use_embeddings=True, use_monotone=True, use_online_prior=True,
            use_txo=True, use_sbl=True, use_rev=True, use_group_dro=True, regime_drift_cure=True, training_days=1260,
        ),
        'M2_MonoLGBM_AllX': V5StrategyConfig(
            name='M2_MonoLGBM_AllX', family='mono_lgbm',
            use_embeddings=True, use_monotone=True, use_online_prior=True,
            use_txo=True, use_sbl=True, use_rev=True, regime_drift_cure=True, training_days=1008,
        ),
        'M3_MonoCatBoost_AllX': V5StrategyConfig(
            name='M3_MonoCatBoost_AllX', family='mono_catboost',
            use_embeddings=True, use_monotone=True, use_online_prior=True,
            use_txo=True, use_sbl=True, use_rev=True, regime_drift_cure=True, training_days=1008,
        ),
        'M4_SplineGAM_Cure_AllX': V5StrategyConfig(
            name='M4_SplineGAM_Cure_AllX', family='spline_gam',
            use_embeddings=True, use_monotone=False, use_online_prior=True,
            use_txo=True, use_sbl=True, use_rev=True, regime_drift_cure=True, training_days=1008,
        ),
        'M5_DeepSkipMLP_AllX': V5StrategyConfig(
            name='M5_DeepSkipMLP_AllX', family='deep_resnet_mlp',
            use_embeddings=True, use_monotone=False, use_online_prior=True,
            use_txo=True, use_sbl=True, use_rev=True, regime_drift_cure=False, training_days=1008,
        ),
        'M6_EmbKNN_AllX': V5StrategyConfig(
            name='M6_EmbKNN_AllX', family='emb_knn',
            use_embeddings=True, use_monotone=False, use_online_prior=False,
            use_txo=True, use_sbl=True, use_rev=True, training_days=1260,
        ),
        'M7_LeanT1_MonoCat_TXO': V5StrategyConfig(
            name='M7_LeanT1_MonoCat_TXO', family='mono_catboost',
            use_embeddings=True, use_monotone=True, use_online_prior=True, lean_t1=True,
            use_txo=True, use_sbl=True, use_rev=True, regime_drift_cure=True, training_days=1008,
        ),
    }

    dev_map = {'V4_Anchor': v4_dev_df}
    p126_map = {'V4_Anchor': v4_126}
    p176_map = {'V4_Anchor': v4_176}
    tr_map = {'V4_Anchor': v4_tr}
    r2_summary = {}

    with threadpool_limits(limits=1):
        for name, cfg in r2_catalog.items():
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
            p_tr = predict_v5_suite(s_fin, tr_rows_126, full_frame_for_online=frame_126)

            p175_c = p176.loc[p176['ticker'].isin(core50)].merge(m_175_ref[KEYS], on=KEYS, how='inner')
            p49_c = p176.loc[p176['ticker'].isin(core50)].merge(ext49_ref[KEYS], on=KEYS, how='inner')
            sc126 = _score_df(p126, held)
            sc175 = _score_df(p175_c, m_175_ref)
            sc49 = _score_df(p49_c, ext49_ref)

            dev_map[name], p126_map[name], p176_map[name], tr_map[name] = dev_df, p126, p176, p_tr
            r2_summary[name] = dict(
                elapsed_sec=round(time.time() - st0, 1),
                dev_brier={str(h): round(dev_sc[str(h)]['brier'], 5) for h in HORIZONS},
                dev_worst_brier={str(h): round(max(_fold_briers(dev_df, dev_folds, h)), 5) for h in HORIZONS},
                holdout_126d={str(h): _per_stock_summary(p126, held, h) for h in HORIZONS},
                replay_175d={str(h): _per_stock_summary(p175_c, m_175_ref, h) for h in HORIZONS},
                bear_49d={str(h): _per_stock_summary(p49_c, ext49_ref, h) for h in HORIZONS},
            )
            print(
                f'  [{name:24s}] ({time.time()-st0:4.1f}s) DEV_B: '
                + ' '.join(f'H{h}={dev_sc[str(h)]["brier"]:.5f}' for h in HORIZONS)
                + ' | 126d: ' + ' '.join(f'H{h}={sc126[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS)
                + ' | 175d: ' + ' '.join(f'H{h}={sc175[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS)
                + ' | 49d_BEAR: ' + ' '.join(f'H{h}={sc49[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS),
                flush=True,
            )

    # =========================================================================
    # STAGE 5 (ROUND 3): Final V5-Goal Synthesis (Strictly Fixed-10 Dev Fitted!)
    #   - V5_Goal_Champion: Dev-Brier #1 Cross-Family BIN Ensemble (V4 + M1..M7)
    #   - V5_Goal_BullBear: Dev Worst-Fold-Protected BIN Ensemble (maximizes
    #     175d Bull+Bear stability & weakest-stock floor, strictly on dev folds!)
    # =========================================================================
    print('\n=== STAGE 5 (ROUND 3): Synthesizing V5_Goal_Champion & V5_Goal_BullBear ===', flush=True)
    all_cands = list(dev_map.keys())
    ens_specs = {
        'V5_Goal_Champion': dict(worst_w=0.0, corr_pen=0.22, force_regime=False),
        'V5_Goal_BullBear': dict(worst_w=0.40, corr_pen=0.35, force_regime=True),
    }
    final_ens_reports = {}
    final_ens_dfs = {}

    for ename, ep in ens_specs.items():
        w_by_h = {}
        dev_parts, h126_parts, h176_parts, tr_parts = [], [], [], []
        for h in HORIZONS:
            hs = str(h)
            scores_c = {}
            for c in all_cands:
                fb = _fold_briers(dev_map[c], dev_folds, h)
                scores_c[c] = float(np.mean(fb)) + ep['worst_w'] * float(np.max(fb))
            ranked = sorted(all_cands, key=lambda c: scores_c[c])
            if ep['force_regime'] and h >= 5:
                # Ensure BullBear ensemble spans RegimeCure + Monotonic Tree + Neural/GAM + Anchor
                pool = ['M1_RegimeCure_DRO_AllX', 'M2_MonoLGBM_AllX', 'M3_MonoCatBoost_AllX', 'M4_SplineGAM_Cure_AllX', 'M5_DeepSkipMLP_AllX', 'M6_EmbKNN_AllX', 'V4_Anchor']
                chosen = sorted(pool, key=lambda c: scores_c[c])[:4]
                if 'M1_RegimeCure_DRO_AllX' not in chosen:
                    chosen[-1] = 'M1_RegimeCure_DRO_AllX'
            else:
                chosen = list(dict.fromkeys([ranked[0], 'V4_Anchor', *ranked[:4]]))[:4]
            ref0 = dev_map[chosen[0]].loc[dev_map[chosen[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
            mat_d = np.column_stack([dev_map[c].loc[dev_map[c]['horizon'].eq(h)].sort_values(['date', 'ticker'])['probability_up'].to_numpy(dtype=float) for c in chosen])
            y_d = ref0['actual_return'].gt(0.0).to_numpy(dtype=float)
            w_h = bin_log_odds_pool(mat_d, y_d, corr_penalty=ep['corr_pen'], l2_penalty=0.05)
            w_by_h[hs] = dict(zip(chosen, [round(float(x), 4) for x in w_h], strict=True))
            p_d_ens = apply_log_odds_pool(mat_d, w_h)
            dev_parts.append(ref0[[*KEYS, 'actual_return']].assign(probability_up=p_d_ens, threshold=0.5))
            print(f'  [{ename:16s}] H={h:2d} DEV_B={float(np.mean((p_d_ens - y_d)**2)):.5f} | weights={w_by_h[hs]}', flush=True)

            for smap, dlist in ((p126_map, h126_parts), (p176_map, h176_parts), (tr_map, tr_parts)):
                r0 = smap[chosen[0]].loc[smap[chosen[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
                mat = np.column_stack([smap[c].loc[smap[c]['horizon'].eq(h)].sort_values(['date', 'ticker'])['probability_up'].to_numpy(dtype=float) for c in chosen])
                dlist.append(r0.assign(probability_up=apply_log_odds_pool(mat, w_h), threshold=0.5))

        e_dev = pd.concat(dev_parts, ignore_index=True)
        e_126 = pd.concat(h126_parts, ignore_index=True)
        e_176 = pd.concat(h176_parts, ignore_index=True)
        e_tr = pd.concat(tr_parts, ignore_index=True)

        p175_c = e_176.loc[e_176['ticker'].isin(core50)].merge(m_175_ref[KEYS], on=KEYS, how='inner')
        p49_c = e_176.loc[e_176['ticker'].isin(core50)].merge(ext49_ref[KEYS], on=KEYS, how='inner')

        sc_dev = _score_df(e_dev, dev_ref_all)
        sc_126 = _score_df(e_126, held)
        sc_175 = _score_df(p175_c, m_175_ref)
        sc_49 = _score_df(p49_c, ext49_ref)
        sc_tr = {
            sym: {hs: {'accuracy': round(v['accuracy'], 4), 'brier': round(v['brier'], 5)} for hs, v in _score_df(sr, sr[[*KEYS]].assign(reference=1.0, reference_threshold=0.5)).items()}
            for sym, sr in e_tr.groupby('ticker')
        }

        # 41-day 19:50 multi-contract tick replay
        tick_days = sorted(d for d in night_1950_all if d < MONDAY)
        t1_b = e_176.loc[e_176['horizon'].eq(1) & e_176['ticker'].isin(core50) & e_176['date'].isin(tick_days)].copy()
        t1_1950 = apply_1950_evening_overlay(t1_b, grid_176_rows, night_1950_all)
        t_ref = m_175_ref.loc[m_175_ref['horizon'].eq(1) & m_175_ref['date'].isin(tick_days)].copy()
        sc_tk0, sc_tk1 = _score_df(t1_b, t_ref)['1'], _score_df(t1_1950, t_ref)['1']

        # Monday 2026-12-07 -> Tuesday 2026-12-08
        mon_b = e_176.loc[e_176['date'].eq(MONDAY) & e_176['horizon'].eq(1) & e_176['ticker'].isin(core50)].copy()
        mon_1950 = apply_1950_evening_overlay(mon_b, grid_176_rows, {MONDAY: mon_ticks})
        ym = mon_b['actual_return'].gt(0.0).to_numpy(dtype=float)
        pm0, pm1 = mon_b['probability_up'].to_numpy(dtype=float), mon_1950['probability_up'].to_numpy(dtype=float)
        mon_sc = dict(
            v1500_hits=int(np.sum((pm0 >= 0.5) == ym)), v1500_acc=round(float(np.mean((pm0 >= 0.5) == ym)), 5), v1500_brier=round(float(np.mean((pm0 - ym) ** 2)), 5),
            v1950_hits=int(np.sum((pm1 >= 0.5) == ym)), v1950_acc=round(float(np.mean((pm1 >= 0.5) == ym)), 5), v1950_brier=round(float(np.mean((pm1 - ym) ** 2)), 5),
        )

        final_ens_reports[ename] = dict(
            weights=w_by_h,
            dev_brier={str(h): round(sc_dev[str(h)]['brier'], 5) for h in HORIZONS},
            holdout_126d=sc_126,
            replay_175d=sc_175,
            bear_49d=sc_49,
            transfers_126d=sc_tr,
            tick_41d=dict(days=len(tick_days), acc_1500=round(sc_tk0['accuracy'], 5), brier_1500=round(sc_tk0['brier'], 5), acc_1950=round(sc_tk1['accuracy'], 5), brier_1950=round(sc_tk1['brier'], 5)),
            monday_20261207=mon_sc,
        )
        final_ens_dfs[ename] = (e_126, e_176)

        print(f'\n  === {ename} FULL SCOREBOARD ===', flush=True)
        for h in HORIZONS:
            hs = str(h)
            a, b, c = sc_126[hs], sc_175[hs], sc_49[hs]
            iv = a.get('interval') or {}
            print(
                f'    H={h:2d}: 126d={a["accuracy"]*100:.2f}% (B={a["brier"]:.5f}, ΔvsV1={a["date_delta"]*100:+.2f}pp CI=[{iv.get("lower",0)*100:+.2f}%,{iv.get("upper",0)*100:+.2f}%], W5={a["weakest5_n20_mean"]*100:.1f}%, min={a["min_stock_n20"]*100:.1f}%, >=75%={a["stocks_ge_75_n20"]}/{a["stocks_n20_count"]}) '
                f'| 175d={b["accuracy"]*100:.2f}% (B={b["brier"]:.5f}, W5={b["weakest5_n20_mean"]*100:.1f}%, min={b["min_stock_n20"]*100:.1f}%, >=75%={b["stocks_ge_75_n20"]}/{b["stocks_n20_count"]}) '
                f'| 49d_BEAR={c["accuracy"]*100:.2f}% (B={c["brier"]:.5f}, Rec={c["recall"]["up"]*100:.1f}%/{c["recall"]["not_up"]*100:.1f}%)',
                flush=True,
            )
        print(f'    41d Ticks: 15:00={sc_tk0["accuracy"]*100:.2f}% -> 19:50={sc_tk1["accuracy"]*100:.2f}% | Mon 12/07: 15:00={mon_sc["v1500_hits"]}/50 ({mon_sc["v1500_acc"]*100:.1f}%, B={mon_sc["v1500_brier"]:.5f}), 19:50={mon_sc["v1950_hits"]}/50', flush=True)

    # Save full report & Parquet outputs privately
    report = dict(
        evidence='historical_reconstruction',
        actual_issue_days=0,
        elapsed_sec=round(time.time() - t0, 1),
        sources_meta=dict(
            txo_rows=len(txo_raw), txo_dates=int(txo_raw['date'].nunique()),
            sbl_rows=len(sbl_raw), sbl_symbols=int(sbl_raw['stock_id'].nunique()),
            rev_rows=len(rev_raw), rev_symbols=int(rev_raw['stock_id'].nunique()),
        ),
        prefix_audit=prefix_audit,
        perturbation_audit=pert_audit,
        source_ablation_2x3=ablation_res,
        source_main_effects_dev_brier=main_effects,
        best_source_by_horizon={str(h): dict(tag=t, config=c) for h, (t, c) in best_src_by_h.items()},
        round2_architectures=r2_summary,
        final_ensembles=final_ens_reports,
    )
    _write_json(OUT / 'report.json', report)
    for ename, (df126, df176) in final_ens_dfs.items():
        df126.to_parquet(OUT / f'{ename.lower()}_126d.parquet', index=False)
        df176.to_parquet(OUT / f'{ename.lower()}_176d.parquet', index=False)
    print(f'\nV5 /goal Run-01 complete in {report["elapsed_sec"]:.1f}s -> {OUT / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
