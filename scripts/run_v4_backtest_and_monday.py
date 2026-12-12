"""Build unified V4, run full historical backtests (126d + 176d/50d extension),
and simulate Monday 2026-12-07 20:00 issuance scored against Tuesday 2026-12-08
official TWSE opening prices.

All model fitting, scaling, feature benchmarks, calibration, and cross-family BIN
ensemble weights are strictly restricted to TRAINING_TICKERS strictly prior to
2026-03-23 (identical boundary to frozen V1, V2, and V3).
"""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import time
from types import SimpleNamespace
import zipfile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.freeze_horizon_weight_paper import verified_input
from scripts.opening_membership import parse as parse_pcf
from scripts.operate_horizon_transfer_paper import index_bars
from scripts.research_horizon_factor_pair import historical_cash, horizon_cash
from scripts.research_horizon_structural import (
    _extract_1950_multi_contract_ticks,
    _score_df,
    build_evening_multi_contract,
)
from scripts.research_opening_horizons import load_input
from scripts.research_opening_roster_replay import grids, review
from twquant.direction_audit import load_membership_snapshot
from twquant.horizon_next.operations import RUNTIME, source_sha
from twquant.horizon_next.research import _reference
from twquant.horizon_next.validation import KEYS, grid
from twquant.horizon_paper import LOCAL
from twquant.horizon_structural_combo import (
    build_futures_structure_features,
    build_slow_flow_macro_features,
)
from twquant.horizon_v3 import parse_twse_margin, parse_twse_t86, parse_yahoo_macro
from twquant.horizon_v4 import V4_TASK, fit_v4_unified, predict_v4_unified
from twquant.horizon_v4_lab import (
    add_v4_features,
    build_statutory_hurdle_map,
    build_tf_futures_features,
    build_us_7sector_table,
    historical_statutory_actions,
    prefix_audit_v4,
)
from twquant.opening_gap import _sha, _write_json
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.taifex_history import parse_taifex_history
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


def _verified_raw(p: Path) -> bytes:
    body = p.read_bytes()
    rec = json.loads(p.with_suffix(p.suffix + '.receipt.json').read_bytes())
    assert sha256(body).hexdigest() == rec['sha256'], f'SHA mismatch: {p}'
    return body


def _parse_mi_index_bars(raw_bytes: bytes, needed: set[str], day: pd.Timestamp) -> pd.DataFrame:
    doc = json.loads(raw_bytes)
    assert doc.get('stat') == 'OK', f'Bad TWSE MI_INDEX status for {day.date()}'
    cols = {'證券代號': 'ticker', '開盤價': 'open', '最高價': 'high', '最低價': 'low', '收盤價': 'close', '成交股數': 'volume'}
    tbls = [t for t in doc.get('tables', []) if set(cols) <= set(t.get('fields', ()))]
    assert len(tbls) == 1, f'Expected stock table in MI_INDEX for {day.date()}'
    tbl = tbls[0]
    df = pd.DataFrame(tbl['data'], columns=tbl['fields'])[list(cols)].rename(columns=cols)
    df = df.loc[df['ticker'].isin(needed)].copy()
    for c in ('open', 'high', 'low', 'close', 'volume'):
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(',', '', regex=False), errors='coerce')
    df = df.loc[df[['open', 'high', 'low', 'close', 'volume']].gt(0).all(axis=1)].copy()
    df['date'] = day
    return df


def _extract_single_day_1950_ticks(zip_path: Path, anchor_day: pd.Timestamp, reg_close_map: dict[tuple[str, str], float]) -> dict[str, float]:
    """Extract strictly pre-19:50 multi-contract evening returns for a single anchor day from TAIFEX tick zip."""
    anchor_str = anchor_day.strftime('%Y%m%d')
    with zipfile.ZipFile(zip_path) as zf:
        raw = zf.read(zf.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), encoding='cp950', low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    c_dt, c_prod, c_exp, c_tm, c_px = df.columns[0], df.columns[1], df.columns[2], df.columns[3], df.columns[4]
    df[c_dt] = df[c_dt].astype(str).str.strip()
    df[c_prod] = df[c_prod].astype(str).str.strip()
    df[c_exp] = df[c_exp].astype(str).str.strip()
    df[c_tm] = pd.to_numeric(df[c_tm], errors='coerce')
    df[c_px] = pd.to_numeric(df[c_px], errors='coerce')

    # Strictly single-leg near-month contracts on anchor_day between 15:00:00 and 19:49:59!
    sub = df.loc[
        df[c_dt].eq(anchor_str)
        & df[c_tm].ge(150000)
        & df[c_tm].lt(195000)
        & df[c_px].gt(0)
        & df[c_exp].str.fullmatch(r'[0-9]{6}', na=False)
        & df[c_exp].ge(anchor_day.strftime('%Y%m'))
    ].copy()

    out: dict[str, float] = {}
    for code, key_open, key_last in (
        ('TX', 'tx_open_px', 'tx_1950_px'),
        ('ZEF', 'zef_open_px', 'zef_1950_px'),
        ('QFF', 'qff_open_px', 'qff_1950_px'),
        ('CDF', 'cdf_open_px', 'cdf_1950_px'),
        ('TF', 'tf_open_px', 'tf_1950_px'),
        ('SXF', 'sxf_open_px', 'sxf_1950_px'),
        ('UNF', 'unf_open_px', 'unf_1950_px'),
    ):
        s_c = sub.loc[sub[c_prod].eq(code)]
        if s_c.empty:
            continue
        front_exp = s_c[c_exp].min()
        s_f = s_c.loc[s_c[c_exp].eq(front_exp)].sort_values(c_tm)
        first_px = float(s_f[c_px].iloc[0])
        last_px = float(s_f[c_px].iloc[-1])
        out[key_open] = first_px
        out[key_last] = last_px
        out[f'{code.lower()}_exp'] = front_exp
        ref = reg_close_map.get((code, front_exp), np.nan)
        if np.isfinite(ref) and ref > 0.0:
            out[f'ret_{code.lower()}_open'] = float(first_px / ref - 1.0)
            out[f'ret_{code.lower()}'] = float(last_px / ref - 1.0)
        out[f'ret_{code.lower()}_intra_night'] = float(last_px / first_px - 1.0)
    # Fill ret_sxf / ret_unf from intra-night if regular close wasn't in TX/TE/TF table
    for code in ('sxf', 'unf', 'qff', 'zef'):
        if f'ret_{code}' not in out and f'ret_{code}_intra_night' in out:
            out[f'ret_{code}'] = out[f'ret_{code}_intra_night']
    return out


def main():
    t0 = time.time()
    out = (RUNTIME / 'v4-release-20261208').resolve()
    if out.exists():
        raise ValueError(f'Output directory already exists: {out}')
    out.mkdir(parents=True, mode=0o700)

    # =========================================================================
    # PART 1: Fit V4 strictly prior to 2026-03-23 & evaluate classic 126d grid
    # =========================================================================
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
    roster_path = verified_input(manifest, '/membership.json', 'inputs')
    review_paths = [verified_input(manifest, f'/{n}.json', 'inputs') for n in ('424', '450')]
    inst_path = A / 'institutional-flow-research-20261108/institutional_history.csv'
    margin_path = A / 'margin-research-20261108/margin_history.csv'
    sector_path = A / 'sector-context-research-20261107/sector_prices.csv'

    prices, maturity, calendar, _, _ = load_input(inputs)
    held_keys = grid({str(day.date()): rows['ticker'].unique() for day, rows in held.groupby('date')})
    symbols_126 = sorted(set(held['ticker']) | set(DEFAULT_EVALUATION_TICKERS) | set(TRAINING_TICKERS))
    usable_126 = prices.loc[prices['ticker'].isin(symbols_126)].copy()

    print('=== PART 1: Building V4 causal features & fitting strictly prior to 2026-03-23 ===', flush=True)
    evening_126 = build_evening_multi_contract(night_path, calendar)
    futures_126 = build_futures_structure_features(night_path, usable_126, calendar)
    tf_126 = build_tf_futures_features(night_path, usable_126, calendar)
    slow_mkt_126, slow_stk_126 = build_slow_flow_macro_features(
        inst_path, margin_path, events_path, sector_path, fx_path, usable_126, calendar
    )
    us_sec_126 = build_us_7sector_table(sector_path, calendar)

    held_dates = pd.DatetimeIndex(sorted(held['date'].unique()))
    test_start = held_dates[0]
    audit_cutoffs = (calendar[calendar.get_loc(test_start) - 1], held_dates[len(held_dates) // 2], held_dates[-1])
    prefix_126 = prefix_audit_v4(
        usable_126, calendar, evening=evening_126, futures_struct=futures_126,
        tf_futures=tf_126, slow_market=slow_mkt_126, slow_stock=slow_stk_126,
        us_sectors=us_sec_126, cutoffs=audit_cutoffs,
    )
    if not prefix_126['passed']:
        raise ValueError(f'V4 causal prefix audit failed: {prefix_126}')
    print('Causal prefix audit PASSED:', prefix_126, flush=True)

    panel_126 = add_v4_features(
        usable_126, calendar, evening=evening_126, futures_struct=futures_126,
        tf_futures=tf_126, slow_market=slow_mkt_126, slow_stock=slow_stk_126, us_sectors=us_sec_126,
    )
    targets_126 = build_targets(maturity, calendar, symbols_126)
    frame_126 = targets_126.merge(panel_126, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame_126 = frame_126.drop(columns=[c for c in frame_126.columns if c.endswith('_p')])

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

    with threadpool_limits(limits=1):
        v4_model, dev_pred_df = fit_v4_unified(frame_126, calendar, dev_folds, test_start)

    dev_scores = _score_df(dev_pred_df, dev_ref_all)
    print('\n=== V4 Fixed-10 Dev-Fold BIN Weights & Brier ===', flush=True)
    for h in HORIZONS:
        hs = str(h)
        print(f'  H={h:2d}: DEV_B={v4_model.dev_ensemble_brier[hs]:.5f} | weights={v4_model.bin_weights[hs]} | members={v4_model.dev_member_briers[hs]}', flush=True)

    # Classic 126-day holdout evaluation (no-action, cash-only, full statutory 權/息)
    action_paths = sorted((A / 'opening-source-probe-20261127/after-close/ex-rights').glob('????????-????????.json'))
    cash_events, cash_cov = historical_cash(action_paths)
    cash_map_126 = {}
    for h in (5, 10):
        sub_h = held.loc[held['horizon'].eq(h), [*KEYS, 'reference_close', 'target_date']].copy()
        y_cash = horizon_cash(sub_h, cash_events, cash_cov)
        for d, t, val in zip(sub_h['date'], sub_h['ticker'], y_cash, strict=True):
            if np.isfinite(val) and val > 0.0:
                cash_map_126[(d, t, h)] = float(val)
    stat_df_126, _ = historical_statutory_actions(action_paths)
    stat_map_126 = build_statutory_hurdle_map(held, stat_df_126, horizons=(1, 5, 10))

    hist_rows_126 = frame_126.loc[frame_126['date'].isin(held_dates)].copy()
    tr_rows_126 = frame_126.loc[frame_126['date'].isin(held_dates) & frame_126['ticker'].isin(DEFAULT_EVALUATION_TICKERS)].copy()

    with threadpool_limits(limits=1):
        p126_noact = held_keys.merge(predict_v4_unified(v4_model, hist_rows_126), on=KEYS, how='left', validate='one_to_one')
        p126_cash = held_keys.merge(predict_v4_unified(v4_model, hist_rows_126, hurdle_map=cash_map_126), on=KEYS, how='left', validate='one_to_one')
        p126_stat = held_keys.merge(predict_v4_unified(v4_model, hist_rows_126, hurdle_map=stat_map_126), on=KEYS, how='left', validate='one_to_one')
        p126_tr = predict_v4_unified(v4_model, tr_rows_126)

    sc126_noact = _score_df(p126_noact, held)
    sc126_cash = _score_df(p126_cash, held)
    sc126_stat = _score_df(p126_stat, held)
    sc126_tr = {
        sym: {hs: {'accuracy': v['accuracy'], 'brier': v['brier']} for hs, v in _score_df(srows, srows[[*KEYS]].assign(reference=1.0, reference_threshold=0.5)).items()}
        for sym, srows in p126_tr.groupby('ticker')
    }

    print('\n=== PART 2: V4 on Classic 126-Day Holdout (2026-03-23..2026-09-21, 25,200 slots) ===', flush=True)
    for h in HORIZONS:
        hs = str(h)
        s0, sc, ss = sc126_noact[hs], sc126_cash[hs], sc126_stat[hs]
        iv = ss.get('interval') or {}
        print(
            f'  H={h:2d}: noAct={s0["accuracy"]*100:.2f}% (B={s0["brier"]:.5f}) '
            f'| cash={sc["accuracy"]*100:.2f}% (B={sc["brier"]:.5f}) '
            f'| stat={ss["accuracy"]*100:.2f}% (B={ss["brier"]:.5f}, ΔvsV1={ss["date_delta"]*100:+.2f}pp '
            f'95%CI=[{iv.get("lower",0)*100:+.2f}%, {iv.get("upper",0)*100:+.2f}%]) '
            f'| Bal={ss["balanced_accuracy"]*100:.1f}% ({ss["recall"]["up"]*100:.1f}%/{ss["recall"]["not_up"]*100:.1f}%) '
            f'| W5={ss["weakest5_n20_mean"]*100:.1f}%',
            flush=True,
        )

    # =========================================================================
    # PART 2: Extended 176-Day Current-Roster Replay (2026-03-23..2026-12-07)
    #         + Simulated Monday 2026-12-07 20:00 -> Tuesday 2026-12-08 Open!
    # =========================================================================
    print('\n=== PART 3: Building Extended Official Dataset through 2026-12-07 (+ 12/08 open labels) ===', flush=True)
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
    assert len(core50) == 50
    all_syms_ext = tuple(sorted(set(core50) | set(DEFAULT_EVALUATION_TICKERS) | set(TRAINING_TICKERS)))
    needed_ext = set(all_syms_ext)

    # Build extended exchange calendar through 2026-12-07 (plus 2026-12-08 for T+1 settlement!)
    idx_bars = {}
    for p in sorted((D / 'index').glob('??????.json')):
        m_dt = pd.Timestamp(p.stem + '01')
        if not WARM <= m_dt <= MONDAY:
            continue
        idx_bars.update(index_bars(json.loads(_verified_raw(p)), m_dt.date()))
    cal_1207 = pd.DatetimeIndex(sorted(d for d in idx_bars if d <= MONDAY.date()))
    cal_1208 = pd.DatetimeIndex(list(cal_1207) + [TUESDAY])
    days_176 = cal_1207[cal_1207 >= START]
    assert len(days_176) == 176 and days_176[-1] == MONDAY

    ohlc = ['open', 'high', 'low', 'close']
    fields = ['date', 'ticker', *ohlc, 'adj_close', 'volume', 'available_at']
    hist_a = A / 'direction-research-20261108/phase16/reference_inputs/response_lag2.parquet'
    hist_b = A / 'opening-capture/roster-transfer-20261128/fugle.parquet'
    hist_ext = pd.concat([pd.read_parquet(p, columns=fields) for p in (hist_a, hist_b)], ignore_index=True)
    hist_ext['date'] = pd.to_datetime(hist_ext['date']).astype('datetime64[ns]')
    hist_ext = hist_ext.loc[hist_ext['ticker'].isin(needed_ext) & hist_ext['date'].isin(cal_1207)].drop_duplicates(['date', 'ticker'], keep='first')
    hist_ext = hist_ext.loc[hist_ext['date'].lt(START) & hist_ext['ticker'].ne('IX0001')].copy()

    official_parts = []
    for p in sorted((D / 'daily').glob('????????.json')):
        d = pd.Timestamp(p.stem)
        if not START <= d <= MONDAY:
            continue
        official_parts.append(_parse_mi_index_bars(_verified_raw(p), needed_ext, d))
    # Add Tuesday 2026-12-08 official TWSE bars ONLY for settlement labeling (strictly NOT used in 12/07 features!)
    tue_bars = _parse_mi_index_bars((MON_INP / 'twse_mi_index_20261208.json').read_bytes(), needed_ext, TUESDAY)
    ix_df = pd.DataFrame([dict(date=pd.Timestamp(d), ticker='IX0001', **dict(zip(ohlc, vals)), volume=0.0) for d, vals in idx_bars.items() if d <= MONDAY.date()])

    of_1207 = pd.concat([*official_parts, ix_df], ignore_index=True)
    of_1207['adj_close'] = of_1207['close']
    of_1207['available_at'] = of_1207['date'].dt.tz_localize(LOCAL) + pd.Timedelta(hours=16, minutes=30)
    prices_1207 = pd.concat([hist_ext, of_1207[fields]], ignore_index=True).sort_values(['date', 'ticker']).drop_duplicates(['date', 'ticker'], keep='last')
    prices_1207['adj_close'] = prices_1207['close']

    # Build extended TAIFEX history through 2026-12-07
    fut_archive = A / 'taifex-night-research-20261107/futures_selected_2017_2026.csv'
    expanded_raw = [_verified_raw(p) for p in sorted((D / 'taifex-daily').glob('??????-*.csv'))]
    fut_ext = pd.concat([parse_taifex_history(x) for x in [fut_archive.read_bytes(), *expanded_raw]], ignore_index=True)
    fut_ext = fut_ext.drop_duplicates(['trade_date', 'expiry', 'contract', 'session'], keep='last')

    # Regular session closes for Monday 2026-12-07 (from TAIFEX OpenAPI DailyMarketReportFut)
    reg_df = fut_ext.loc[fut_ext['session'].eq('regular') & fut_ext['close'].gt(0) & fut_ext['volume'].gt(0)]
    reg_close_lookup = reg_df.set_index(['trade_date', 'contract', 'expiry'])['close'].to_dict()

    # Also add TAIFEX OpenAPI 2026-12-07 regular closes (for TX, TE, TF, ZEF, QFF, CDF, SXF, UNF!)
    openapi_rows = json.loads((MON_INP / 'taifex_openapi_fut.json').read_bytes())
    mon_reg_close: dict[tuple[str, str], float] = {}
    for item in openapi_rows:
        if str(item.get('Date', '')).strip() != '20261207' or str(item.get('TradingSession', '')).strip() != '一般':
            continue
        code = str(item.get('Contract', '')).strip()
        exp = str(item.get('ContractMonth(Week)', '')).strip()
        try:
            px = float(str(item.get('Last', '')).replace(',', ''))
        except ValueError:
            continue
        if np.isfinite(px) and px > 0 and re.fullmatch(r'[0-9]{6}', exp):
            mon_reg_close[(code, exp)] = px
            if code in ('TX', 'TE', 'TF'):
                reg_close_lookup[(MONDAY, code, exp)] = px

    # Extract Monday 2026-12-07 evening open + 19:50 multi-contract ticks from Daily_2026_12_08.zip!
    mon_ticks = _extract_single_day_1950_ticks(MON_INP / 'taifex_daily_2026_12_08.zip', MONDAY, mon_reg_close)
    print('Monday 2026-12-07 evening ticks (15:00 -> 19:50):', {k: round(v, 5) if isinstance(v, float) else v for k, v in mon_ticks.items()}, flush=True)

    # Build extended evening TX/TE/TF open table through 2026-12-07
    map_prior = {right: left for left, right in zip(cal_1207[:-1], cal_1207[1:], strict=True)}
    night_open_map: dict[tuple[pd.Timestamp, str], dict[str, float]] = {}
    for row in fut_ext.loc[fut_ext['session'].eq('night') & fut_ext['open'].gt(0) & fut_ext['volume'].gt(0)].itertuples(index=False):
        earlier = map_prior.get(row.trade_date)
        if earlier is None or row.contract not in ('TX', 'TE', 'TF') or row.expiry < earlier.strftime('%Y%m'):
            continue
        ref = reg_close_lookup.get((earlier, row.contract, row.expiry), np.nan)
        if np.isfinite(ref) and ref > 0:
            night_open_map.setdefault((earlier, row.contract), {})[row.expiry] = float(row.open / ref - 1.0)
    opening_ext = {k: v[min(v)] for k, v in night_open_map.items()}
    # Inject Monday 2026-12-07 15:00 evening open from official Daily_2026_12_08.zip!
    if 'ret_tx_open' in mon_ticks:
        opening_ext[(MONDAY, 'TX')] = mon_ticks['ret_tx_open']
    if 'ret_zef_open' in mon_ticks:
        # Use ZEF (mini electronics) 15:00 open as TE proxy when TE had 0 trades before 19:50
        opening_ext[(MONDAY, 'TE')] = mon_ticks['ret_zef_open']
    if 'ret_tf_open' in mon_ticks:
        opening_ext[(MONDAY, 'TF')] = mon_ticks['ret_tf_open']

    evening_ext = pd.DataFrame(
        dict(
            date=cal_1207,
            f_evening_tx_open=[opening_ext.get((d, 'TX'), np.nan) for d in cal_1207],
            f_evening_te_open=[opening_ext.get((d, 'TE'), np.nan) for d in cal_1207],
        )
    )
    evening_ext['f_evening_te_minus_tx'] = evening_ext['f_evening_te_open'] - evening_ext['f_evening_tx_open']

    # Build extended futures_struct & tf_futures from fut_ext (strictly <= 2026-12-07!)
    tmp_fut_csv = out / '_fut_ext_tmp.csv'
    # Write normalized table directly using build_futures_structure_features logic on fut_ext
    core_ext = prices_1207.loc[prices_1207['ticker'].isin(TRAINING_TICKERS)].copy()
    c_mat_e = core_ext.pivot(index='date', columns='ticker', values='close').reindex(index=cal_1207, columns=TRAINING_TICKERS)
    r_mat_e = c_mat_e.pct_change(1, fill_method=None)
    f10_mkt_e = r_mat_e.mean(axis=1).where(r_mat_e.notna().all(axis=1))
    f10_tech_e = r_mat_e[list(TRAINING_TICKERS[:5] + ('2383', '3037'))].mean(axis=1)
    f10_fin_e = r_mat_e[['2881', '2891']].mean(axis=1).where(r_mat_e[['2881', '2891']].notna().all(axis=1))
    f10_mvol_e = f10_mkt_e.rolling(20, min_periods=12).std().clip(lower=0.004)

    fs_ext = pd.DataFrame({'date': cal_1207})
    tf_ext = pd.DataFrame({'date': cal_1207})
    for code, bench, target_df in (('TX', f10_mkt_e, fs_ext), ('TE', f10_tech_e, fs_ext), ('TF', f10_fin_e, tf_ext)):
        lc = code.lower()
        sub = fut_ext.loc[fut_ext['contract'].eq(code)].copy()
        reg_all = sub.loc[sub['session'].eq('regular') & sub['close'].gt(0)].drop_duplicates(['trade_date', 'expiry'], keep='last').sort_values(['expiry', 'trade_date'])
        reg_all['prev_close'] = reg_all.groupby('expiry')['close'].shift(1)
        reg_s = reg_all.loc[
            reg_all['expiry'].str.fullmatch(r'[0-9]{6}', na=False) & reg_all['expiry'].ge(reg_all['trade_date'].dt.strftime('%Y%m'))
        ].sort_values(['trade_date', 'expiry']).drop_duplicates('trade_date')
        reg_s['ret_reg'] = reg_s['close'] / reg_s['prev_close'] - 1.0
        hl = (reg_s['high'] - reg_s['low']).where(reg_s['high'] > reg_s['low'])
        reg_s['reg_close_loc'] = ((reg_s['close'] - reg_s['low']) / hl).fillna(0.5) - 0.5
        reg_s = reg_s.set_index('trade_date').reindex(cal_1207)

        prev_n = sub.loc[
            sub['session'].eq('night') & sub['open'].gt(0) & sub['close'].gt(0)
            & sub['trade_date'].isin(cal_1207) & sub['expiry'].str.fullmatch(r'[0-9]{6}', na=False)
            & sub['expiry'].ge(sub['trade_date'].dt.strftime('%Y%m'))
        ].sort_values(['trade_date', 'expiry']).drop_duplicates('trade_date').set_index('trade_date').reindex(cal_1207)

        target_df[f'f_{lc}_basis_1345'] = np.clip((reg_s['ret_reg'] - bench).to_numpy(dtype=float), -0.06, 0.06)
        target_df[f'f_{lc}_reg_close_loc'] = reg_s['reg_close_loc'].to_numpy(dtype=float)
        target_df[f'f_prev_{lc}_night_ret'] = np.clip((prev_n['close'] / prev_n['open'] - 1.0).to_numpy(dtype=float), -0.10, 0.10)
        target_df[f'f_prev_{lc}_night_range'] = np.clip(((prev_n['high'] - prev_n['low']) / prev_n['open']).to_numpy(dtype=float), 0.0, 0.15)
    tf_ev_s = pd.Series([opening_ext.get((d, 'TF'), np.nan) for d in cal_1207], index=cal_1207)
    tf_ext['f_evening_tf_open'] = tf_ev_s.to_numpy(dtype=float)
    tf_ext['f_evening_tf_z'] = np.clip((tf_ev_s / f10_mvol_e).to_numpy(dtype=float), -6.0, 6.0)

    # Extended T-1 flows, margin, and Yahoo macro through 2026-12-07 (exact same verified sources as replay.py!)
    flows = pd.read_csv(inst_path, dtype={'stock_id': str})
    flows = flows.loc[flows['stock_id'].isin(needed_ext)].rename(columns={'stock_id': 'ticker'})
    flows['date'] = pd.to_datetime(flows['date'])
    flows = flows.loc[flows['date'].isin(cal_1207)].assign(net=lambda x: x['buy'] - x['sell'])
    ftypes = {
        'Foreign_Investor': 'foreign_net', 'Foreign_Dealer_Self': 'foreign_net',
        'Investment_Trust': 'trust_net', 'Dealer_Hedging': 'dealer_net',
        'Dealer_self': 'dealer_net', 'Dealer': 'dealer_net',
    }
    flows = flows.assign(bucket=flows['name'].map(ftypes)).groupby(['date', 'ticker', 'bucket'])['net'].sum().unstack().reset_index()
    margin = pd.read_csv(margin_path, dtype={'stock_id': str}).rename(
        columns={'stock_id': 'ticker', 'MarginPurchaseTodayBalance': 'margin_bal', 'ShortSaleTodayBalance': 'short_bal'}
    )
    margin['date'] = pd.to_datetime(margin['date'])
    margin = margin.loc[margin['date'].isin(cal_1207) & margin['ticker'].isin(needed_ext), ['date', 'ticker', 'margin_bal', 'short_bal']]
    for folder, func in (('flow', parse_twse_t86), ('margin', parse_twse_margin)):
        upd = pd.concat([func(_verified_raw(p), str(pd.Timestamp(p.stem).date())) for p in sorted((D / folder).glob('????????.json'))], ignore_index=True)
        upd = upd.loc[upd['ticker'].isin(needed_ext)]
        if folder == 'flow':
            flows = pd.concat([flows, upd], ignore_index=True).drop_duplicates(['date', 'ticker'], keep='last')
        else:
            margin = pd.concat([margin, upd], ignore_index=True).drop_duplicates(['date', 'ticker'], keep='last')

    # Strictly shift(1) -> T-1 lagged flow & margin features!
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
    slow_stk_ext = pd.concat(
        [
            pd.DataFrame(
                dict(
                    date=cal_1207,
                    ticker=tk,
                    f_inst_foreign_1d=(for_l1[tk] / denom_e[tk]).clip(-3.0, 3.0).to_numpy(),
                    f_inst_foreign_5d=(for_l1[tk].rolling(5, min_periods=3).sum() / (5.0 * denom_e[tk])).clip(-3.0, 3.0).to_numpy(),
                    f_inst_trust_5d=(tru_l1[tk].rolling(5, min_periods=3).sum() / (5.0 * denom_e[tk])).clip(-3.0, 3.0).to_numpy(),
                    f_inst_dealer_1d=(dlr_l1[tk] / denom_e[tk]).clip(-3.0, 3.0).to_numpy(),
                    f_margin_chg5=((m_l1[tk] - m_p5[tk]) / (m_p5[tk].abs() + 50.0)).clip(-0.5, 0.5).to_numpy(),
                    f_short_ratio=(s_l1[tk] / (m_l1[tk].abs() + 100.0)).clip(0.0, 1.0).to_numpy(),
                )
            )
            for tk in tks_e
        ],
        ignore_index=True,
    ).replace([np.inf, -np.inf], np.nan)

    us_names = ['SMH', 'TSM', 'SPY', 'XLF', '^VIX', '^TNX', '^IRX', 'TWD=X']
    us_file = ['SMH', 'TSM', 'SPY', 'XLF', 'VIX', 'TNX', 'IRX', 'TWD']
    us_raw = {sym: _verified_raw(D / f'macro/{key}.json') for sym, key in zip(us_names, us_file, strict=True)}
    macro_ext = parse_yahoo_macro(us_raw, cal_1207, datetime.combine(MONDAY.date(), datetime.min.time(), LOCAL) + pd.Timedelta(hours=19, minutes=50))
    us_sec_ext = build_us_7sector_table(sector_path, cal_1207)

    # Strictly causal feature panel built ONLY from data <= 2026-12-07!
    panel_ext = add_v4_features(
        prices_1207, cal_1207, evening=evening_ext, futures_struct=fs_ext,
        tf_futures=tf_ext, slow_market=macro_ext, slow_stock=slow_stk_ext, us_sectors=us_sec_ext,
    )

    # Attach settlement labels using prices_1207 + tue_bars (2026-12-08 open settles Monday 2026-12-07 T+1!)
    tue_bars_full = tue_bars.copy()
    tue_bars_full['adj_close'] = tue_bars_full['close']
    tue_bars_full['available_at'] = tue_bars_full['date'].dt.tz_localize(LOCAL) + pd.Timedelta(hours=16, minutes=30)
    prices_for_labels = pd.concat([prices_1207, tue_bars_full[fields]], ignore_index=True).sort_values(['date', 'ticker']).drop_duplicates(['date', 'ticker'], keep='last')
    targets_ext = build_targets(prices_for_labels, cal_1208, all_syms_ext)
    frame_ext = targets_ext.loc[targets_ext['date'].isin(cal_1207)].merge(panel_ext, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame_ext = frame_ext.drop(columns=[c for c in frame_ext.columns if c.endswith('_p')])

    # Build statutory corporate actions map across 2026-03-23..2026-12-08 (combining historical + 202608..202612)
    ext_action_paths = sorted(list((A / 'opening-source-probe-20261127/after-close/ex-rights').glob('????????-????????.json')) + list((D / 'actions').glob('??????.json')))
    stat_df_ext, _ = historical_statutory_actions(ext_action_paths)
    # Build statutory hurdle map for 176 days x core50
    grid_176_rows = frame_ext.loc[frame_ext['date'].isin(days_176) & frame_ext['ticker'].isin(set(core50) | set(DEFAULT_EVALUATION_TICKERS))].copy()
    held_176_skel = pd.concat(
        [
            grid_176_rows[['date', 'ticker', f'target_date_{h}']].rename(columns={f'target_date_{h}': 'target_date'}).assign(horizon=h)
            for h in HORIZONS
        ],
        ignore_index=True,
    )
    stat_map_176 = build_statutory_hurdle_map(held_176_skel, stat_df_ext, horizons=(1, 5, 10))

    # Predict V4 on all 176 days (15:00 evening open) + Monday 19:50 multi-contract overlay
    with threadpool_limits(limits=1):
        p176_v4 = predict_v4_unified(v4_model, grid_176_rows, hurdle_map=stat_map_176)
        p176_v4_1950 = predict_v4_unified(v4_model, grid_176_rows, hurdle_map=stat_map_176, night_1950_by_date={MONDAY: mon_ticks})

    # Evaluate 176-day full replay & 50-day extension (strictly on core50 current roster, matching replay.py!)
    ext_176_ref = pd.concat(
        [
            grid_176_rows.loc[grid_176_rows['ticker'].isin(core50), ['date', 'ticker', f'return_{h}', f'target_date_{h}']]
            .rename(columns={f'return_{h}': 'actual_return', f'target_date_{h}': 'target_date'})
            .assign(horizon=h, reference=1.0, reference_threshold=0.5)
            for h in HORIZONS
        ],
        ignore_index=True,
    )
    p176_core = p176_v4.loc[p176_v4['ticker'].isin(core50)].copy()

    # Main 176d (excluding 2026-12-07 T+1 from replay.py comparison? No, compare exact <=2026-12-07 matured slots!)
    m_176_ref = ext_176_ref.loc[ext_176_ref['actual_return'].notna() & ext_176_ref['date'].lt(MONDAY)].copy()
    m_176_pred = p176_core.merge(m_176_ref[KEYS], on=KEYS, how='inner')
    sc176_all = _score_df(m_176_pred, m_176_ref)

    ext50_ref = m_176_ref.loc[m_176_ref['date'].ge(EXT_START)].copy()
    ext50_pred = p176_core.merge(ext50_ref[KEYS], on=KEYS, how='inner')
    sc50_ext = _score_df(ext50_pred, ext50_ref)

    print('\n=== PART 4: V4 on Extended 176-Day Current-Roster Replay & 50-Day Bear Extension ===', flush=True)
    for label, sc_d in (('175d Full (2026-03-23..12-04)', sc176_all), ('49d Ext (2026-09-22..12-04)', sc50_ext)):
        print(f'  --- {label} ---', flush=True)
        for h in HORIZONS:
            hs = str(h)
            if hs in sc_d and sc_d[hs].get('accuracy') is not None:
                s = sc_d[hs]
                print(
                    f'    H={h:2d}: acc={s["accuracy"]*100:.2f}% (n={s["known"]}, B={s["brier"]:.5f}) '
                    f'| Bal={s["balanced_accuracy"]*100:.1f}% ({s["recall"]["up"]*100:.1f}%/{s["recall"]["not_up"]*100:.1f}%)',
                    flush=True,
                )

    # =========================================================================
    # PART 3: Simulated Monday 2026-12-07 20:00 -> Tuesday 2026-12-08 Open!
    #         Head-to-head: V1, V2, V3, V4 (15:00), V4 (19:50 multi-contract)
    # =========================================================================
    print('\n=== PART 5: Simulated Monday 2026-12-07 20:00 Forecast -> Tuesday 2026-12-08 Official Open ===', flush=True)
    mon_rows = frame_ext.loc[frame_ext['date'].eq(MONDAY)].copy()
    mon_t1_labels = mon_rows[['ticker', 'reference_close', 'return_1']].copy()
    tue_open_map = tue_bars.set_index('ticker')['open'].to_dict()
    mon_t1_labels['tue_open'] = mon_t1_labels['ticker'].map(tue_open_map)
    mon_t1_labels['actual_up'] = mon_t1_labels['return_1'].gt(0.0)
    mon_t1_labels['is_flat'] = mon_t1_labels['return_1'].eq(0.0)

    # Check if any 0050 stock went ex-rights/ex-dividend on 2026-12-08
    ex_1208 = stat_df_ext.loc[stat_df_ext['ex_date'].eq(TUESDAY) & stat_df_ext['ticker'].isin(needed_ext)] if not stat_df_ext.empty else pd.DataFrame()
    print(f'Ex-rights/dividend on 2026-12-08 among tracked symbols: {len(ex_1208)}', flush=True)

    # Load V1, V2, V3 Monday 2026-12-07 predictions from current-roster-replay-20261207/predictions-historical.parquet!
    prev_preds = pd.read_parquet(R / 'predictions-historical.parquet')
    prev_mon_t1 = prev_preds.loc[prev_preds['date'].eq(MONDAY) & prev_preds['horizon'].eq(1), [
        'ticker', 'v1', 'v1_threshold', 'v2', 'v2_threshold', 'v3', 'v3_threshold'
    ]].rename(columns={
        'v1': 'v1_p', 'v1_threshold': 'v1_thr',
        'v2': 'v2_p', 'v2_threshold': 'v2_thr',
        'v3': 'v3_no_night_p', 'v3_threshold': 'v3_thr',
    })

    # Also evaluate portable V3 WITH the exact same Monday 2026-12-07 15:00 evening open (apples-to-apples!)
    from twquant.horizon_v3 import predict_portable_v3
    v3_portable = json.loads((A / 'horizon-next/v3-release-20261205/v3_portable.json').read_bytes())
    v3_mon_live = predict_portable_v3(v3_portable, mon_rows)
    v3_mon_t1 = v3_mon_live.loc[v3_mon_live['horizon'].eq(1), ['ticker', 'probability_up', 'threshold']].rename(
        columns={'probability_up': 'v3_p', 'threshold': 'v3_live_thr'}
    )

    # Build unified Monday T+1 comparison table across core50
    v4_mon_1500 = p176_v4.loc[p176_v4['date'].eq(MONDAY) & p176_v4['horizon'].eq(1), ['ticker', 'probability_up', 'threshold']].rename(
        columns={'probability_up': 'v4_1500_p', 'threshold': 'v4_1500_thr'}
    )
    v4_mon_1950 = p176_v4_1950.loc[p176_v4_1950['date'].eq(MONDAY) & p176_v4_1950['horizon'].eq(1), ['ticker', 'probability_up', 'threshold']].rename(
        columns={'probability_up': 'v4_1950_p', 'threshold': 'v4_1950_thr'}
    )

    mon_cmp = (
        mon_t1_labels
        .merge(v4_mon_1500, on='ticker', how='inner')
        .merge(v4_mon_1950, on='ticker', how='inner')
        .merge(prev_mon_t1, on='ticker', how='left')
        .merge(v3_mon_t1, on='ticker', how='left')
    )

    mon_core = mon_cmp.loc[mon_cmp['ticker'].isin(core50)].sort_values('ticker').reset_index(drop=True)
    mon_tr = mon_cmp.loc[mon_cmp['ticker'].isin(DEFAULT_EVALUATION_TICKERS)].sort_values('ticker').reset_index(drop=True)

    n_up = int(mon_core['actual_up'].sum())
    n_flat = int(mon_core['is_flat'].sum())
    n_dn = int(len(mon_core) - n_up - n_flat)
    print(f'Monday 12/07 -> Tuesday 12/08 actual outcomes (50 constituents): UP={n_up}, FLAT={n_flat}, DOWN={n_dn} (Up rate={n_up/len(mon_core)*100:.1f}%)', flush=True)

    monday_summary = {}
    for label, pcol, tcol in (
        ('V1_sealed', 'v1_p', 'v1_thr'),
        ('V2_local', 'v2_p', 'v2_thr'),
        ('V3_1500', 'v3_p', 'v3_live_thr'),
        ('V4_1500', 'v4_1500_p', 'v4_1500_thr'),
        ('V4_1950_multi', 'v4_1950_p', 'v4_1950_thr'),
    ):
        sub = mon_core.dropna(subset=[pcol, 'return_1'])
        y = sub['actual_up'].to_numpy(dtype=float)
        p = sub[pcol].to_numpy(dtype=float)
        thr = sub[tcol].to_numpy(dtype=float)
        pred_up = (p >= thr).astype(float)
        hits = int(np.sum(pred_up == y))
        acc = float(hits / len(sub))
        brier = float(np.mean((p - y) ** 2))
        up_rec = float(np.mean(pred_up[y == 1] == 1)) if (y == 1).any() else np.nan
        dn_rec = float(np.mean(pred_up[y == 0] == 0)) if (y == 0).any() else np.nan
        bal = float(0.5 * (up_rec + dn_rec)) if np.isfinite(up_rec) and np.isfinite(dn_rec) else np.nan
        monday_summary[label] = dict(
            hits=hits, total=len(sub), accuracy=round(acc, 5), brier=round(brier, 5),
            pred_up_count=int(pred_up.sum()), up_recall=round(up_rec, 4), not_up_recall=round(dn_rec, 4),
            balanced_accuracy=round(bal, 4),
        )
        print(
            f'  [{label:16s}] {hits:2d}/{len(sub)} ({acc*100:5.2f}%) | Brier={brier:.5f} '
            f'| PredUp={int(pred_up.sum()):2d} | Rec(Up/NotUp)={up_rec*100:5.1f}%/{dn_rec*100:5.1f}% | Bal={bal*100:5.1f}%',
            flush=True,
        )

    # Transfer targets on Monday 12/07 -> Tuesday 12/08
    tr_mon_out = {}
    for row in mon_tr.itertuples(index=False):
        if pd.isna(row.return_1):
            tr_mon_out[row.ticker] = dict(status='pending_official_open', v4_1500_p=round(float(row.v4_1500_p), 4), v4_1950_p=round(float(row.v4_1950_p), 4))
        else:
            tr_mon_out[row.ticker] = dict(
                mon_close=float(row.reference_close), tue_open=float(row.tue_open),
                actual_ret_pct=round(float(row.return_1 * 100), 3), actual_up=bool(row.actual_up),
                v3_p=round(float(row.v3_p), 4) if pd.notna(row.v3_p) else None,
                v4_1500_p=round(float(row.v4_1500_p), 4),
                v4_1950_p=round(float(row.v4_1950_p), 4),
                v4_1500_hit=bool((row.v4_1500_p >= 0.5) == row.actual_up),
                v4_1950_hit=bool((row.v4_1950_p >= 0.5) == row.actual_up),
            )
    print('  Monday 12/07 Transfer Targets:', json.dumps(tr_mon_out, ensure_ascii=False), flush=True)

    # Pending Monday 12/07 T+5/T+10/T+30 summary (not yet matured!)
    mon_all_h = p176_v4.loc[p176_v4['date'].eq(MONDAY) & p176_v4['ticker'].isin(core50)].copy()
    pending_horizons = {}
    for h in (5, 10, 30):
        sub_h = mon_all_h.loc[mon_all_h['horizon'].eq(h)]
        pending_horizons[str(h)] = dict(
            status='pending_maturity',
            pred_up_count=int((sub_h['probability_up'] >= 0.5).sum()),
            pred_not_up_count=int((sub_h['probability_up'] < 0.5).sum()),
            mean_prob_up=round(float(sub_h['probability_up'].mean()), 4),
            min_prob_up=round(float(sub_h['probability_up'].min()), 4),
            max_prob_up=round(float(sub_h['probability_up'].max()), 4),
        )

    # Save frozen model & full reports privately
    joblib.dump(v4_model, out / 'v4_model.joblib')
    mon_core.to_csv(out / 'monday_20261207_t1_scored.csv', index=False)
    mon_all_h.to_parquet(out / 'monday_20261207_all_horizons.parquet', index=False)
    p176_v4.to_parquet(out / 'v4_176d_predictions.parquet', index=False)

    report = dict(
        task=V4_TASK,
        evidence='historical_reconstruction',
        actual_issue_days=0,
        elapsed_sec=round(time.time() - t0, 2),
        trained_prior_to=v4_model.trained_prior_to,
        trained_on=list(v4_model.trained_on),
        prefix_audit_126=prefix_126,
        bin_weights=v4_model.bin_weights,
        dev_member_briers=v4_model.dev_member_briers,
        dev_ensemble_brier=v4_model.dev_ensemble_brier,
        dev_scores=dev_scores,
        holdout_126d_noact=sc126_noact,
        holdout_126d_cash=sc126_cash,
        holdout_126d_statutory=sc126_stat,
        holdout_126d_transfers=sc126_tr,
        replay_175d_current_roster=sc176_all,
        extension_49d_current_roster=sc50_ext,
        monday_20261207=dict(
            anchor_date='2026-12-07',
            t1_settlement_date='2026-12-08',
            roster_effective_date=str(pcf_data['effective_date']),
            constituents_count=len(core50),
            actual_outcomes=dict(up=n_up, flat=n_flat, down=n_dn),
            night_1950_ticks=mon_ticks,
            ex_actions_20261208=int(len(ex_1208)),
            t1_comparison=monday_summary,
            t1_transfers=tr_mon_out,
            pending_long_horizons=pending_horizons,
        ),
    )
    _write_json(out / 'report.json', report)
    print(f'\nV4 complete in {report["elapsed_sec"]:.1f}s -> {out / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
