"""V5 /goal Round-2 Optimization Pipeline (`run-02`):
  - Strictly causal 232-feature panel (V5 + TXO Options Skew + SBL T-1 + Statutory M+1 11th REV
    + Fast-Settling Causal H1/H5/H10 Fixed-10 Online Drift + Stock-MA60 & Beta x Regime Interactions).
  - Full 3-cutoff Causal Prefix Invariance Audit & 17.3x/50x External Perturbation Isolation Audit.
  - Per-horizon optimal source routing (H1: Lean+TXO; H5/H10: TXO+SBL+REV; H30: TXO+REV only).
  - 6 new full-cycle multi-regime architectures (G1..G6) + V4_Anchor.
  - 3 strictly Fixed-10 Dev-fitted BIN syntheses (DevMin, BullBear, FloorDef).
  - Complete apples-to-apples scoring across 126d Holdout, 175d Bull+Bear Full Cycle,
    49d Bear Crash, 41d 19:50 Ticks, 5 Transfer Targets, and Monday 2026-12-07 -> Tuesday 2026-12-08.
"""

from __future__ import annotations

from datetime import datetime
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
from scripts.run_v5_goal_optimization import _fold_briers, _front_tx_close_series, _per_stock_summary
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
from twquant.horizon_v5 import (
    V5_GOAL_MARKET_COLS,
    V5_GOAL_STOCK_COLS,
    add_v5_goal_interactions,
    build_v5_goal_catalog,
    fit_v5_goal_suite,
    predict_v5_goal_suite,
)
from twquant.horizon_v5_opt import (
    add_v5_features,
    build_v5_asia_nvda_macro_features,
    build_v5_dealer_hedge_features,
    build_v5_futures_term_features,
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


def _dev_balanced_acc(dev_df: pd.DataFrame, horizon: int) -> float:
    sub = dev_df.loc[dev_df['horizon'].eq(horizon)]
    y = sub['actual_return'].gt(0.0).to_numpy()
    p = sub['probability_up'].ge(0.5).to_numpy()
    up_rec = float(np.mean(p[y])) if y.any() else 0.5
    dn_rec = float(np.mean(~p[~y])) if (~y).any() else 0.5
    return 0.5 * (up_rec + dn_rec)


def _worst_stock_dev_brier(dev_df: pd.DataFrame, horizon: int) -> float:
    sub = dev_df.loc[dev_df['horizon'].eq(horizon)]
    briers = []
    for _, grp in sub.groupby('ticker'):
        y = grp['actual_return'].gt(0.0).to_numpy(dtype=float)
        p = grp['probability_up'].to_numpy(dtype=float)
        if len(y) >= 20:
            briers.append(float(np.mean((p - y) ** 2)))
    return max(briers) if briers else 0.25


def main():
    t0 = time.time()
    GOAL_ROOT = (RUNTIME / 'v5-goal-20261208').resolve()
    SRC_ROOT = GOAL_ROOT / 'sources'
    OUT = GOAL_ROOT / 'run-02'
    if OUT.exists():
        raise ValueError(f'Output directory already exists: {OUT}')
    OUT.mkdir(parents=True, mode=0o700)

    txo_raw = pd.read_parquet(SRC_ROOT / 'txo_daily_chains.parquet')
    sbl_raw = pd.read_parquet(SRC_ROOT / 'sbl_balances.parquet')
    rev_raw = pd.read_parquet(SRC_ROOT / 'monthly_revenue.parquet')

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

    print('=== STAGE 1: Building 232-Feature V5-Goal Panel & Strict Causal Audits ===', flush=True)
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

    core_126 = usable_126.loc[usable_126['ticker'].isin(TRAINING_TICKERS)].copy()
    core_126['date'] = pd.to_datetime(core_126['date']).astype('datetime64[ns]')
    c_m126 = core_126.drop_duplicates(['date', 'ticker'], keep='last').pivot(index='date', columns='ticker', values='close').reindex(index=calendar, columns=TRAINING_TICKERS)
    f10_vol20_126 = c_m126.pct_change(1, fill_method=None).mean(axis=1).rolling(20, min_periods=12).std()
    tx_close_126 = _front_tx_close_series(fut_parsed_126, calendar)

    txo_mkt_126 = build_txo_options_features(txo_raw, tx_close_126, calendar, f10_mkt_vol20=f10_vol20_126)
    sbl_mkt_126, sbl_stk_126 = build_sbl_features(sbl_raw, usable_126, calendar)
    rev_mkt_126, rev_stk_126 = build_monthly_revenue_features(rev_raw, calendar, symbols_126)

    def _build_full_panel(p_in, cal_in, *, ev, fs, tf, sm, ss, us, vt, va, vd, txm, sbm, sbs, rvm, rvs):
        base = add_v5_features(
            p_in, cal_in,
            evening=ev, futures_struct=fs, tf_futures=tf, slow_market=sm, slow_stock=ss, us_sectors=us,
            v5_fut_term=vt, v5_asia_macro=va, v5_dealer_hedge=vd,
            txo_market=txm, sbl_market=sbm, sbl_stock=sbs, rev_market=rvm, rev_stock=rvs,
        )
        return add_v5_goal_interactions(base, p_in, cal_in)

    panel_126 = _build_full_panel(
        usable_126, calendar,
        ev=evening_126, fs=futures_126, tf=tf_126, sm=slow_mkt_126, ss=slow_stk_126, us=us_sec_126,
        vt=v5_term_126, va=v5_asia_126, vd=v5_dh_126,
        txm=txo_mkt_126, sbm=sbl_mkt_126, sbs=sbl_stk_126, rvm=rev_mkt_126, rvs=rev_stk_126,
    )

    # Audit 1: Strict Causal Prefix Invariance across ALL 232 features (3 cutoffs!)
    held_dates = pd.DatetimeIndex(sorted(held['date'].unique()))
    test_start = held_dates[0]
    audit_cutoffs = (calendar[calendar.get_loc(test_start) - 1], held_dates[len(held_dates) // 2], held_dates[-1])
    full_idx = panel_126.set_index(['date', 'ticker']).sort_index()
    fcols_all = [c for c in full_idx.columns if c.startswith(('f_', '_seq_'))]
    total_cells = 0

    def _cut(df, stop_ts):
        return None if df is None else df.loc[pd.to_datetime(df['date']) <= stop_ts].copy()

    for stop in audit_cutoffs:
        stop_ts = pd.Timestamp(stop)
        pref = _build_full_panel(
            _cut(usable_126, stop_ts), calendar[calendar <= stop_ts],
            ev=_cut(evening_126, stop_ts), fs=_cut(futures_126, stop_ts), tf=_cut(tf_126, stop_ts),
            sm=_cut(slow_mkt_126, stop_ts), ss=_cut(slow_stk_126, stop_ts), us=_cut(us_sec_126, stop_ts),
            vt=_cut(v5_term_126, stop_ts), va=_cut(v5_asia_126, stop_ts), vd=_cut(v5_dh_126, stop_ts),
            txm=_cut(txo_mkt_126, stop_ts), sbm=_cut(sbl_mkt_126, stop_ts), sbs=_cut(sbl_stk_126, stop_ts),
            rvm=_cut(rev_mkt_126, stop_ts), rvs=_cut(rev_stk_126, stop_ts),
        ).set_index(['date', 'ticker']).sort_index()
        ref = full_idx.loc[full_idx.index.get_level_values('date') <= stop_ts]
        assert ref.index.equals(pref.index), f'Prefix index mismatch at {stop_ts}'
        ok = np.isclose(ref[fcols_all].to_numpy(dtype=float), pref[fcols_all].to_numpy(dtype=float), atol=1e-12, rtol=1e-10, equal_nan=True)
        total_cells += int(ok.size)
        if not bool(ok.all()):
            bad = [fcols_all[j] for j in range(len(fcols_all)) if not bool(ok[:, j].all())]
            raise ValueError(f'Causal prefix audit FAILED at {stop_ts}: {bad[:10]}')
    prefix_audit = dict(passed=True, compared_cells=total_cells, feature_count=len(fcols_all), cutoffs=[str(pd.Timestamp(c).date()) for c in audit_cutoffs])
    print('Causal Prefix Audit PASSED:', prefix_audit, flush=True)

    # Audit 2: External-Stock Perturbation Isolation (17.3x prices + 50x SBL + 50x REV)
    pert_p = usable_126.copy()
    pert_p.loc[~pert_p['ticker'].isin(TRAINING_TICKERS), ['open', 'high', 'low', 'close']] *= 17.3
    pert_sbl = sbl_raw.copy()
    pert_sbl.loc[~pert_sbl['stock_id'].astype(str).isin(TRAINING_TICKERS), 'SBLShortSalesCurrentDayBalance'] = (
        pd.to_numeric(pert_sbl.loc[~pert_sbl['stock_id'].astype(str).isin(TRAINING_TICKERS), 'SBLShortSalesCurrentDayBalance'], errors='coerce') * 50.0
    )
    pert_rev = rev_raw.copy()
    pert_rev.loc[~pert_rev['stock_id'].astype(str).isin(TRAINING_TICKERS), 'revenue'] = (
        pd.to_numeric(pert_rev.loc[~pert_rev['stock_id'].astype(str).isin(TRAINING_TICKERS), 'revenue'], errors='coerce') * 50.0
    )
    ps_m, ps_s = build_sbl_features(pert_sbl, pert_p, calendar)
    pr_m, pr_s = build_monthly_revenue_features(pert_rev, calendar, symbols_126)
    pert_panel = _build_full_panel(
        pert_p, calendar,
        ev=evening_126, fs=futures_126, tf=tf_126, sm=slow_mkt_126, ss=slow_stk_126, us=us_sec_126,
        vt=v5_term_126, va=v5_asia_126, vd=v5_dh_126,
        txm=txo_mkt_126, sbm=ps_m, sbs=ps_s, rvm=pr_m, rvs=pr_s,
    )
    fa = panel_126.loc[panel_126['ticker'].isin(TRAINING_TICKERS), fcols_all].to_numpy(dtype=float)
    fb = pert_panel.loc[pert_panel['ticker'].isin(TRAINING_TICKERS), fcols_all].to_numpy(dtype=float)
    max_pert_diff = float(np.nanmax(np.abs(np.nan_to_num(fa - fb, nan=0.0))))
    assert max_pert_diff <= 1e-12, f'External perturbation leaked: {max_pert_diff}'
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
    # STAGE 2: Extended 176-Day Official Dataset (2026-03-23..2026-12-07 + 12/08)
    # =========================================================================
    print('\n=== STAGE 2: Building Extended 176-Day Official Dataset ===', flush=True)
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
    for c_code, t_key in (('TX', 'ret_tx_open'), ('TE', 'ret_zef_open'), ('TF', 'ret_tf_open')):
        if t_key in mon_ticks:
            opening_ext[(MONDAY, c_code)] = mon_ticks[t_key]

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

    tx_close_ext = _front_tx_close_series(fut_ext, cal_1207)
    if (MONDAY, 'TX', '202612') in reg_close_lookup:
        tx_close_ext.loc[MONDAY] = reg_close_lookup[(MONDAY, 'TX', '202612')]
    txo_mkt_ext = build_txo_options_features(txo_raw, tx_close_ext, cal_1207, f10_mkt_vol20=f10_mvol_e)
    sbl_mkt_ext, sbl_stk_ext = build_sbl_features(sbl_raw, prices_1207, cal_1207)
    rev_mkt_ext, rev_stk_ext = build_monthly_revenue_features(rev_raw, cal_1207, list(all_syms_ext))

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

    panel_ext = _build_full_panel(
        prices_1207, cal_1207,
        ev=evening_ext, fs=fs_ext, tf=tf_ext, sm=macro_ext, ss=slow_stk_ext, us=us_sec_ext,
        vt=v5_term_ext, va=v5_asia_ext, vd=v5_dh_ext,
        txm=txo_mkt_ext, sbm=sbl_mkt_ext, sbs=sbl_stk_ext, rvm=rev_mkt_ext, rvs=rev_stk_ext,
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
    # STAGE 3: Train & Evaluate All 6 V5-Goal Architectures + V4_Anchor
    # =========================================================================
    print('\n=== STAGE 3: Evaluating V5-Goal Full-Cycle Multi-Regime Architectures (G1..G6 + V4_Anchor) ===', flush=True)
    with threadpool_limits(limits=1):
        v4_model, v4_dev_df = fit_v4_unified(frame_126, calendar, dev_folds, test_start)
        v4_126 = held_keys.merge(predict_v4_unified(v4_model, hist_rows_126, hurdle_map=stat_map_126), on=KEYS, how='left', validate='one_to_one')
        v4_176 = predict_v4_unified(v4_model, grid_176_rows, hurdle_map=stat_map_176)
        v4_tr = predict_v4_unified(v4_model, tr_rows_126)

    dev_map = {'V4_Anchor': v4_dev_df}
    p126_map = {'V4_Anchor': v4_126}
    p176_map = {'V4_Anchor': v4_176}
    tr_map = {'V4_Anchor': v4_tr}
    fitted_suites = {'V4_Anchor': v4_model}
    arch_summary = {}

    v4_dev_sc = _score_df(v4_dev_df, dev_ref_all)
    v4_126_sc = _score_df(v4_126, held)
    v4_175_c = v4_176.loc[v4_176['ticker'].isin(core50)].merge(m_175_ref[KEYS], on=KEYS, how='inner')
    v4_49_c = v4_176.loc[v4_176['ticker'].isin(core50)].merge(ext49_ref[KEYS], on=KEYS, how='inner')
    v4_175_sc = _score_df(v4_175_c, m_175_ref)
    v4_49_sc = _score_df(v4_49_c, ext49_ref)
    arch_summary['V4_Anchor'] = dict(
        dev_brier={str(h): round(v4_dev_sc[str(h)]['brier'], 5) for h in HORIZONS},
        dev_worst_brier={str(h): round(max(_fold_briers(v4_dev_df, dev_folds, h)), 5) for h in HORIZONS},
        dev_worst_stock_brier={str(h): round(_worst_stock_dev_brier(v4_dev_df, h), 5) for h in HORIZONS},
        holdout_126d={str(h): _per_stock_summary(v4_126, held, h) for h in HORIZONS},
        replay_175d={str(h): _per_stock_summary(v4_175_c, m_175_ref, h) for h in HORIZONS},
        bear_49d={str(h): _per_stock_summary(v4_49_c, ext49_ref, h) for h in HORIZONS},
    )
    print(
        f'  [V4_Anchor                    ] DEV_B: '
        + ' '.join(f'H{h}={v4_dev_sc[str(h)]["brier"]:.5f}' for h in HORIZONS)
        + ' | 126d: ' + ' '.join(f'H{h}={v4_126_sc[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS)
        + ' | 175d: ' + ' '.join(f'H{h}={v4_175_sc[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS)
        + ' | 49d_BEAR: ' + ' '.join(f'H{h}={v4_49_sc[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS),
        flush=True,
    )

    catalog = build_v5_goal_catalog()
    with threadpool_limits(limits=1):
        for name, cfg in catalog.items():
            st0 = time.time()
            fold_parts = []
            for days in dev_folds:
                sf = fit_v5_goal_suite(frame_126, calendar, days[0], cfg)
                dev_in = frame_126.loc[frame_126['date'].isin(days) & frame_126['ticker'].isin(TRAINING_TICKERS)].copy()
                fold_parts.append(predict_v5_goal_suite(sf, dev_in))
            dev_df = pd.concat(fold_parts, ignore_index=True)
            dev_sc = _score_df(dev_df, dev_ref_all)

            s_fin = fit_v5_goal_suite(frame_126, calendar, test_start, cfg)
            p126 = held_keys.merge(predict_v5_goal_suite(s_fin, hist_rows_126, hurdle_map=stat_map_126), on=KEYS, how='left', validate='one_to_one')
            p176 = predict_v5_goal_suite(s_fin, grid_176_rows, hurdle_map=stat_map_176)
            p_tr = predict_v5_goal_suite(s_fin, tr_rows_126)

            p175_c = p176.loc[p176['ticker'].isin(core50)].merge(m_175_ref[KEYS], on=KEYS, how='inner')
            p49_c = p176.loc[p176['ticker'].isin(core50)].merge(ext49_ref[KEYS], on=KEYS, how='inner')
            sc126 = _score_df(p126, held)
            sc175 = _score_df(p175_c, m_175_ref)
            sc49 = _score_df(p49_c, ext49_ref)

            dev_map[name], p126_map[name], p176_map[name], tr_map[name] = dev_df, p126, p176, p_tr
            fitted_suites[name] = s_fin
            arch_summary[name] = dict(
                elapsed_sec=round(time.time() - st0, 1),
                dev_brier={str(h): round(dev_sc[str(h)]['brier'], 5) for h in HORIZONS},
                dev_worst_brier={str(h): round(max(_fold_briers(dev_df, dev_folds, h)), 5) for h in HORIZONS},
                dev_worst_stock_brier={str(h): round(_worst_stock_dev_brier(dev_df, h), 5) for h in HORIZONS},
                holdout_126d={str(h): _per_stock_summary(p126, held, h) for h in HORIZONS},
                replay_175d={str(h): _per_stock_summary(p175_c, m_175_ref, h) for h in HORIZONS},
                bear_49d={str(h): _per_stock_summary(p49_c, ext49_ref, h) for h in HORIZONS},
            )
            print(
                f'  [{name:29s}] ({time.time()-st0:4.1f}s) DEV_B: '
                + ' '.join(f'H{h}={dev_sc[str(h)]["brier"]:.5f}' for h in HORIZONS)
                + ' | 126d: ' + ' '.join(f'H{h}={sc126[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS)
                + ' | 175d: ' + ' '.join(f'H{h}={sc175[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS)
                + ' | 49d_BEAR: ' + ' '.join(f'H{h}={sc49[str(h)]["accuracy"]*100:.2f}%' for h in HORIZONS),
                flush=True,
            )

    # =========================================================================
    # STAGE 4: Strictly Fixed-10 Dev-Fitted BIN Ensembles
    # =========================================================================
    print('\n=== STAGE 4: Synthesizing Strictly Fixed-10 Dev-Fitted V5-Goal Ensembles ===', flush=True)
    all_cands = list(dev_map.keys())
    ens_specs = {
        'V5_Goal_v2_DevMin': dict(worst_f=0.0, worst_s=0.0, bacc_w=0.0, corr_pen=0.22, t1_lean_only=True, force_regclim=False),
        'V5_Goal_v2_BullBear': dict(worst_f=0.40, worst_s=0.0, bacc_w=0.15, corr_pen=0.28, t1_lean_only=True, force_regclim=True),
        'V5_Goal_v2_FloorDef': dict(worst_f=0.30, worst_s=0.35, bacc_w=0.15, corr_pen=0.30, t1_lean_only=True, force_regclim=True),
    }

    final_ens_reports = {}
    final_ens_dfs = {}
    t1_cands_clean = [
        'V4_Anchor',
        'G1_LeanT1_TXO_Huber',
        'G2_FullCycle_RegClim_GAM',
        'G3_FullCycle_RegClim_MonoLGBM',
        'G7_Modern1512_RegClim_MonoLGBM',
        'G4_Direct_Prob_MonoLGBM',
        'G5_Direct_Prob_Logit_DRO',
    ]

    for ename, ep in ens_specs.items():
        w_by_h = {}
        dev_parts, h126_parts, h176_parts, tr_parts = [], [], [], []
        for h in HORIZONS:
            hs = str(h)
            pool_cands = t1_cands_clean if (h == 1 and ep['t1_lean_only']) else all_cands
            scores_c = {}
            for c in pool_cands:
                fb = _fold_briers(dev_map[c], dev_folds, h)
                ws = _worst_stock_dev_brier(dev_map[c], h)
                ba = _dev_balanced_acc(dev_map[c], h)
                scores_c[c] = float(np.mean(fb)) + ep['worst_f'] * float(np.max(fb)) + ep['worst_s'] * ws - ep['bacc_w'] * ba
            ranked = sorted(pool_cands, key=lambda c: scores_c[c])
            top_c = ranked[:4]
            if ep['force_regclim'] and h >= 5:
                # Guarantee cross-family full-cycle regime diversity (strictly chosen by dev score!)
                reg_c = sorted(['G3_FullCycle_RegClim_MonoLGBM', 'G7_Modern1512_RegClim_MonoLGBM', 'G2_FullCycle_RegClim_GAM'], key=lambda c: scores_c[c])[0]
                if reg_c not in top_c:
                    top_c = top_c[:3] + [reg_c]

            dm = dev_ref_all.loc[dev_ref_all['horizon'].eq(h), KEYS + ['actual_return']].copy()
            for c in top_c:
                dm = dm.merge(
                    dev_map[c].loc[dev_map[c]['horizon'].eq(h), KEYS + ['probability_up']].rename(columns={'probability_up': f'p_{c}'}),
                    on=KEYS, how='left', validate='one_to_one',
                )
            p_mat = np.column_stack([dm[f'p_{c}'].to_numpy(dtype=float) for c in top_c])
            y_dev = dm['actual_return'].gt(0.0).to_numpy(dtype=float)
            w_h = bin_log_odds_pool(p_mat, y_dev, corr_penalty=ep['corr_pen'])
            w_by_h[hs] = {c: round(float(w), 4) for c, w in zip(top_c, w_h, strict=True)}

            d_out = dm[KEYS + ['actual_return']].copy()
            d_out['probability_up'] = apply_log_odds_pool(p_mat, w_h)
            d_out['threshold'] = 0.5
            dev_parts.append(d_out)

            def _pool(m_dict, base_keys_df):
                b = base_keys_df.copy()
                for c in top_c:
                    b = b.merge(
                        m_dict[c].loc[m_dict[c]['horizon'].eq(h), KEYS + ['probability_up']].rename(columns={'probability_up': f'p_{c}'}),
                        on=KEYS, how='left', validate='one_to_one',
                    )
                pm = np.column_stack([b[f'p_{c}'].to_numpy(dtype=float) for c in top_c])
                b['probability_up'] = apply_log_odds_pool(pm, w_h)
                b['threshold'] = 0.5
                return b[KEYS + ['probability_up', 'threshold']]

            h126_parts.append(_pool(p126_map, held_keys.loc[held_keys['horizon'].eq(h), KEYS]))
            h176_parts.append(_pool(p176_map, ext_176_ref.loc[ext_176_ref['horizon'].eq(h), KEYS]))
            tr_parts.append(_pool(tr_map, tr_map['V4_Anchor'].loc[tr_map['V4_Anchor']['horizon'].eq(h), KEYS]))
            dev_b_h = float(np.mean((d_out['probability_up'].to_numpy() - y_dev) ** 2))
            print(f'  [{ename:20s}] H={h:2d} DEV_B={dev_b_h:.5f} | weights={w_by_h[hs]}', flush=True)

        ens_dev = pd.concat(dev_parts, ignore_index=True)
        ens_126 = held_keys.merge(pd.concat(h126_parts, ignore_index=True), on=KEYS, how='left', validate='one_to_one').merge(
            held[KEYS + ['actual_return']], on=KEYS, how='left', validate='one_to_one'
        )
        ens_176 = pd.concat(h176_parts, ignore_index=True).merge(
            ext_176_ref[KEYS + ['actual_return']], on=KEYS, how='left', validate='one_to_one'
        )
        ens_tr = pd.concat(tr_parts, ignore_index=True)
        final_ens_dfs[ename] = (ens_dev, ens_126, ens_176, ens_tr)

        sc_dev = _score_df(ens_dev, dev_ref_all)
        sc_126 = _score_df(ens_126, held)
        p175 = ens_176.merge(m_175_ref[KEYS], on=KEYS, how='inner')
        p49 = ens_176.merge(ext49_ref[KEYS], on=KEYS, how='inner')
        sc_175 = _score_df(p175, m_175_ref)
        sc_49 = _score_df(p49, ext49_ref)

        # Transfer targets (126d)
        tr_rep = {}
        for tk in DEFAULT_EVALUATION_TICKERS:
            tr_rep[tk] = {}
            for h in HORIZONS:
                sub_r = tr_rows_126.loc[tr_rows_126['ticker'].eq(tk), ['date', 'ticker', f'return_{h}']].rename(columns={f'return_{h}': 'actual_return'}).assign(horizon=h, reference=1.0, reference_threshold=0.5)
                sub_p = ens_tr.loc[ens_tr['ticker'].eq(tk) & ens_tr['horizon'].eq(h)].merge(sub_r[KEYS + ['actual_return']], on=KEYS, how='left', validate='one_to_one')
                sc_t = _score_df(sub_p, sub_r)[str(h)]
                tr_rep[tk][str(h)] = dict(accuracy=round(float(sc_t['accuracy']), 4), brier=round(float(sc_t['brier']), 5))

        # 41-day 19:50 Tick Overlay + Monday 2026-12-07 -> Tuesday 2026-12-08
        t1_all = ens_176.loc[ens_176['horizon'].eq(1)].copy()
        t1_sub_tick = t1_all.loc[t1_all['date'].isin(night_1950_all)].copy()
        t1_1950 = apply_1950_evening_overlay(t1_sub_tick, grid_176_rows, night_1950_all)
        tk_41 = t1_1950.loc[t1_1950['date'].lt(MONDAY) & t1_1950['actual_return'].notna()]
        tk_41_base = t1_all.loc[t1_all['date'].isin(tk_41['date'].unique()) & t1_all['actual_return'].notna()]
        mon_1500 = t1_all.loc[t1_all['date'].eq(MONDAY)].copy()
        mon_1950 = t1_1950.loc[t1_1950['date'].eq(MONDAY)].copy()

        tick_rep = dict(
            days=int(tk_41['date'].nunique()),
            acc_1500=round(float(((tk_41_base['probability_up'] >= 0.5) == (tk_41_base['actual_return'] > 0)).mean()), 5),
            brier_1500=round(float(np.mean((tk_41_base['probability_up'] - (tk_41_base['actual_return'] > 0).astype(float)) ** 2)), 5),
            acc_1950=round(float(((tk_41['probability_up'] >= 0.5) == (tk_41['actual_return'] > 0)).mean()), 5),
            brier_1950=round(float(np.mean((tk_41['probability_up'] - (tk_41['actual_return'] > 0).astype(float)) ** 2)), 5),
        )
        mon_rep = dict(
            v1500_hits=int(((mon_1500['probability_up'] >= 0.5) == (mon_1500['actual_return'] > 0)).sum()),
            v1500_acc=round(float(((mon_1500['probability_up'] >= 0.5) == (mon_1500['actual_return'] > 0)).mean()), 4),
            v1500_brier=round(float(np.mean((mon_1500['probability_up'] - (mon_1500['actual_return'] > 0).astype(float)) ** 2)), 5),
            v1950_hits=int(((mon_1950['probability_up'] >= 0.5) == (mon_1950['actual_return'] > 0)).sum()),
            v1950_acc=round(float(((mon_1950['probability_up'] >= 0.5) == (mon_1950['actual_return'] > 0)).mean()), 4),
            v1950_brier=round(float(np.mean((mon_1950['probability_up'] - (mon_1950['actual_return'] > 0).astype(float)) ** 2)), 5),
        )

        final_ens_reports[ename] = dict(
            weights=w_by_h,
            dev_brier={str(h): round(sc_dev[str(h)]['brier'], 5) for h in HORIZONS},
            dev_worst_brier={str(h): round(max(_fold_briers(ens_dev, dev_folds, h)), 5) for h in HORIZONS},
            dev_worst_stock_brier={str(h): round(_worst_stock_dev_brier(ens_dev, h), 5) for h in HORIZONS},
            holdout_126d=sc_126,
            replay_175d=sc_175,
            bear_49d=sc_49,
            transfers_126d=tr_rep,
            tick_41d=tick_rep,
            monday_20261207=mon_rep,
        )

        print(f'\n  === {ename} FULL SCOREBOARD ===', flush=True)
        for h in HORIZONS:
            hs = str(h)
            s126, s175, s49 = sc_126[hs], sc_175[hs], sc_49[hs]
            print(
                f'    H={h:2d}: 126d={s126["accuracy"]*100:.2f}% (B={s126["brier"]:.5f}, ΔvsV1={s126["date_delta"]*100:+.2f}pp CI=[{s126["interval"]["lower"]*100:+.2f}%,{s126["interval"]["upper"]*100:+.2f}%], W5={s126["weakest5_n20_mean"]*100:.1f}%, min={s126["min_stock_n20"]*100:.1f}%, >=75%={s126["stocks_ge_75_n20"]}/{s126["stocks_n20_count"]}) | '
                f'175d={s175["accuracy"]*100:.2f}% (B={s175["brier"]:.5f}, W5={s175["weakest5_n20_mean"]*100:.1f}%, min={s175["min_stock_n20"]*100:.1f}%, >=75%={s175["stocks_ge_75_n20"]}/{s175["stocks_n20_count"]}) | '
                f'49d_BEAR={s49["accuracy"]*100:.2f}% (B={s49["brier"]:.5f}, Rec={s49["recall"]["up"]*100:.1f}%/{s49["recall"]["not_up"]*100:.1f}%)',
                flush=True,
            )
        print(f'    41d Ticks: 15:00={tick_rep["acc_1500"]*100:.2f}% -> 19:50={tick_rep["acc_1950"]*100:.2f}% | Mon 12/07: 15:00={mon_rep["v1500_hits"]}/50 ({mon_rep["v1500_acc"]*100:.1f}%, B={mon_rep["v1500_brier"]:.5f}), 19:50={mon_rep["v1950_hits"]}/50', flush=True)

    # Persist artifacts (private, git-ignored under artifacts/horizon-next/)
    for ename, (e_dev, e_126, e_176, _) in final_ens_dfs.items():
        slug = ename.lower()
        e_dev.to_parquet(OUT / f'{slug}_dev.parquet', index=False)
        e_126.to_parquet(OUT / f'{slug}_126d.parquet', index=False)
        e_176.to_parquet(OUT / f'{slug}_176d.parquet', index=False)

    joblib.dump(
        dict(
            suites=fitted_suites,
            weights={k: v['weights'] for k, v in final_ens_reports.items()},
            test_start=str(test_start.date()),
            training_tickers=TRAINING_TICKERS,
        ),
        OUT / 'v5_goal_v2_bundle.joblib',
        compress=3,
    )

    report = dict(
        evidence='historical_reconstruction',
        actual_issue_days=0,
        elapsed_sec=round(time.time() - t0, 1),
        prefix_audit=prefix_audit,
        perturbation_audit=pert_audit,
        v5_goal_architectures=arch_summary,
        final_ensembles=final_ens_reports,
    )
    _write_json(OUT / 'report.json', report)
    print(f'\nV5 /goal Run-02 complete in {time.time()-t0:.1f}s -> {OUT / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
