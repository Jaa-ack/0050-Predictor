"""V6 Surgical-Domain-Enhanced Fixed-10 Decoupled Specialist (`run-03`):
  - Injects the 9 highest-SNR, multi-year stable PIT domain features (US 30Y-5Y yield curve,
    Fubon Life OCI proxy, US insurers/banks, AI supply chain, T-1 PBR/DY Z-scores, T-1 Foreign
    Shareholding 20d change, and strictly causal own 10d matured EWMA drift) PLUS full 2015-2026
    statutory ex-dividend/ex-rights economic-return training directly into the proven 10-stock
    Fixed-10 decoupled multi-regime architecture (G2, G3, G7, G6).
  - Evaluates exact paired ablation (V5_Base vs V6_Domain) across 504d Multi-Regime Dev,
    126d Classic Bull Holdout, 49d Bear Crash, 175d Full Bull+Bear Cycle, Zero-Shot Unseen
    Financial Peers (2882, 2886, 2892, 2884, 2885), AND a Full 6-Year Expanding Walk-Forward
    Audit (2021-2026, ~1,426 trading days!) on flagship 2881 (Fubon Financial) T+10.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.freeze_horizon_weight_paper import verified_input
from scripts.operate_horizon_transfer_paper import index_bars
from scripts.research_horizon_structural import build_evening_multi_contract
from scripts.research_opening_horizons import load_input
from scripts.run_specialist_75 import _block_bootstrap_edge, _score_single
from scripts.run_v4_backtest_and_monday import _parse_mi_index_bars, _verified_raw
from scripts.run_v5_goal_optimization import _front_tx_close_series
from twquant.horizon_next.operations import RUNTIME
from twquant.horizon_next.research import _reference
from twquant.horizon_paper import LOCAL
from twquant.horizon_structural import apply_log_odds_pool, bin_log_odds_pool
from twquant.horizon_structural_combo import build_futures_structure_features, build_slow_flow_macro_features
from twquant.horizon_v3 import parse_twse_margin, parse_twse_t86, parse_yahoo_macro
from twquant.horizon_v4_lab import (
    build_tf_futures_features,
    build_us_7sector_table,
    historical_statutory_actions,
)
from twquant.horizon_v5 import (
    DEFAULT_HORIZON_SOURCES,
    V5GoalConfig,
    add_v5_goal_interactions,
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
from twquant.specialist_75 import (
    add_specialist_stock_features,
    build_full_statutory_actions,
    build_global_domain_macro_features,
    build_horizon_hurdle_series,
    build_valuation_shareholding_features,
)
from twquant.taifex_history import parse_taifex_history
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


def _build_full_hurdle_dict(frame: pd.DataFrame, actions_df: pd.DataFrame, horizons=(10,)) -> dict:
    h_map = {}
    for h in horizons:
        td_col = f'target_date_{h}'
        if td_col not in frame.columns:
            continue
        for tk, grp in frame.groupby('ticker'):
            hv = build_horizon_hurdle_series(grp['date'], grp[td_col], tk, actions_df)
            nz = np.flatnonzero(hv > 0.0)
            if len(nz):
                ds = grp['date'].to_numpy()
                for idx in nz:
                    h_map[(pd.Timestamp(ds[idx]), tk, h)] = float(hv[idx])
    return h_map


def main():
    t0 = time.time()
    ROOT = (RUNTIME / 'specialist-75-20261209').resolve()
    SRC_SPEC = ROOT / 'sources'
    SRC_V5 = (RUNTIME / 'v5-goal-20261208/sources').resolve()
    OUT = ROOT / 'run-03'
    OUT.mkdir(parents=True, exist_ok=True)

    txo_raw = pd.read_parquet(SRC_V5 / 'txo_daily_chains.parquet')
    sbl_raw = pd.read_parquet(SRC_V5 / 'sbl_balances.parquet')
    rev_raw = pd.read_parquet(SRC_V5 / 'monthly_revenue.parquet')
    div_raw = pd.read_parquet(SRC_SPEC / 'statutory_dividends.parquet')
    per_raw = pd.read_parquet(SRC_SPEC / 'valuation_per_pbr.parquet')
    fsh_raw = pd.read_parquet(SRC_SPEC / 'foreign_shareholding.parquet')
    dom_raw = pd.read_parquet(SRC_SPEC / 'global_domain_macro.parquet')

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
    nk_c = sorted((A / 'opening-source-probe-20261127/after-close/nikkei225').glob('*.csv'))
    nk_path = nk_c[0] if nk_c else None

    prices, maturity, calendar, _, _ = load_input(inputs)
    fin_peers = ('2882', '2886', '2892', '2884', '2885')
    syms_126 = sorted(set(TRAINING_TICKERS) | set(fin_peers) | set(DEFAULT_EVALUATION_TICKERS))
    usable_126 = prices.loc[prices['ticker'].isin(syms_126)].copy()

    action_paths = sorted((A / 'opening-source-probe-20261127/after-close/ex-rights').glob('????????-????????.json'))
    D = A / 'horizon-next/history-acquisition-20261207'
    ext_action_paths = sorted(list(action_paths) + list((D / 'actions').glob('??????.json')))
    twse_act_df, _ = historical_statutory_actions(ext_action_paths)
    actions_all = build_full_statutory_actions(div_raw, twse_act_df)

    print('=== STAGE 1: Building 348-Feature Causal Panels (126d + 175d Extended) ===', flush=True)
    fut_raw_126 = pd.read_csv(night_path, low_memory=False)
    fut_parsed_126 = parse_taifex_history(night_path.read_bytes())
    evening_126 = build_evening_multi_contract(night_path, calendar)
    futures_126 = build_futures_structure_features(night_path, usable_126, calendar)
    tf_126 = build_tf_futures_features(night_path, usable_126, calendar)
    slow_mkt_126, slow_stk_126 = build_slow_flow_macro_features(inst_path, margin_path, events_path, sector_path, fx_path, usable_126, calendar)
    us_sec_126 = build_us_7sector_table(sector_path, calendar)
    v5_term_126 = build_v5_futures_term_features(fut_raw_126, calendar)
    v5_asia_126 = build_v5_asia_nvda_macro_features(events_path, nk_path, calendar)
    v5_dh_126 = build_v5_dealer_hedge_features(inst_path, usable_126, calendar)

    core_126 = usable_126.loc[usable_126['ticker'].isin(TRAINING_TICKERS)].copy()
    core_126['date'] = pd.to_datetime(core_126['date']).astype('datetime64[ns]')
    c_m126 = core_126.drop_duplicates(['date', 'ticker'], keep='last').pivot(index='date', columns='ticker', values='close').reindex(index=calendar, columns=TRAINING_TICKERS)
    f10_vol20_126 = c_m126.pct_change(1, fill_method=None).mean(axis=1).rolling(20, min_periods=12).std()
    tx_close_126 = _front_tx_close_series(fut_parsed_126, calendar)

    txo_126 = build_txo_options_features(txo_raw, tx_close_126, calendar, f10_mkt_vol20=f10_vol20_126)
    sbl_m126, sbl_s126 = build_sbl_features(sbl_raw, usable_126, calendar)
    rev_m126, rev_s126 = build_monthly_revenue_features(rev_raw, calendar, syms_126)
    dom_126 = build_global_domain_macro_features(dom_raw, calendar)
    vf_126 = build_valuation_shareholding_features(per_raw, fsh_raw, calendar, syms_126)

    def _build_panel(p_in, cal_in, *, ev, fs, tf, sm, ss, us, vt, va, vd, txm, sbm, sbs, rvm, rvs, dom, vf):
        b1 = add_v5_features(
            p_in, cal_in, evening=ev, futures_struct=fs, tf_futures=tf, slow_market=sm, slow_stock=ss, us_sectors=us,
            v5_fut_term=vt, v5_asia_macro=va, v5_dealer_hedge=vd,
            txo_market=txm, sbl_market=sbm, sbl_stock=sbs, rev_market=rvm, rev_stock=rvs,
        )
        b2 = add_v5_goal_interactions(b1, p_in, cal_in)
        return add_specialist_stock_features(b2, p_in, cal_in, domain_macro=dom, val_fshare=vf)

    panel_126 = _build_panel(
        usable_126, calendar, ev=evening_126, fs=futures_126, tf=tf_126, sm=slow_mkt_126, ss=slow_stk_126, us=us_sec_126,
        vt=v5_term_126, va=v5_asia_126, vd=v5_dh_126, txm=txo_126, sbm=sbl_m126, sbs=sbl_s126, rvm=rev_m126, rvs=rev_s126,
        dom=dom_126, vf=vf_126,
    )
    targets_126 = build_targets(maturity, calendar, syms_126)
    frame_126 = targets_126.merge(panel_126, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame_126 = frame_126.drop(columns=[c for c in frame_126.columns if c.endswith('_p')])

    # Extended 175-day panel (2026-03-23..2026-12-04)
    START, EXT_START, LAST_DAY, WARM = pd.Timestamp('2026-03-23'), pd.Timestamp('2026-09-22'), pd.Timestamp('2026-12-07'), pd.Timestamp('2025-01-02')
    needed_ext = set(syms_126)
    idx_bars = {}
    for p in sorted((D / 'index').glob('??????.json')):
        m_dt = pd.Timestamp(p.stem + '01')
        if WARM <= m_dt <= LAST_DAY:
            idx_bars.update(index_bars(json.loads(_verified_raw(p)), m_dt.date()))
    cal_ext = pd.DatetimeIndex(pd.to_datetime(sorted(d for d in idx_bars if d <= LAST_DAY.date())).astype('datetime64[ns]'))
    days_175 = cal_ext[(cal_ext >= START) & (cal_ext < LAST_DAY)]

    ohlc = ['open', 'high', 'low', 'close']
    fields = ['date', 'ticker', *ohlc, 'adj_close', 'volume', 'available_at']
    hist_a = A / 'direction-research-20261108/phase16/reference_inputs/response_lag2.parquet'
    hist_b = A / 'opening-capture/roster-transfer-20261128/fugle.parquet'
    hist_ext = pd.concat([pd.read_parquet(p, columns=fields) for p in (hist_a, hist_b)], ignore_index=True)
    hist_ext['date'] = pd.to_datetime(hist_ext['date']).astype('datetime64[ns]')
    hist_ext = hist_ext.loc[hist_ext['ticker'].isin(needed_ext) & hist_ext['date'].isin(cal_ext)].drop_duplicates(['date', 'ticker'], keep='first')
    hist_ext = hist_ext.loc[hist_ext['date'].lt(START) & hist_ext['ticker'].ne('IX0001')].copy()

    official_parts = [_parse_mi_index_bars(_verified_raw(p), needed_ext, pd.Timestamp(p.stem)) for p in sorted((D / 'daily').glob('????????.json')) if START <= pd.Timestamp(p.stem) <= LAST_DAY]
    ix_df = pd.DataFrame([dict(date=pd.Timestamp(d), ticker='IX0001', **dict(zip(ohlc, vals)), volume=0.0) for d, vals in idx_bars.items() if d <= LAST_DAY.date()])
    of_ext = pd.concat([*official_parts, ix_df], ignore_index=True)
    of_ext['adj_close'] = of_ext['close']
    of_ext['available_at'] = of_ext['date'].dt.tz_localize(LOCAL) + pd.Timedelta(hours=16, minutes=30)
    prices_ext = pd.concat([hist_ext, of_ext[fields]], ignore_index=True).sort_values(['date', 'ticker']).drop_duplicates(['date', 'ticker'], keep='last')
    prices_ext['adj_close'] = prices_ext['close']

    fut_archive = A / 'taifex-night-research-20261107/futures_selected_2017_2026.csv'
    expanded_raw = [_verified_raw(p) for p in sorted((D / 'taifex-daily').glob('??????-*.csv'))]
    fut_ext = pd.concat([parse_taifex_history(x) for x in [fut_archive.read_bytes(), *expanded_raw]], ignore_index=True)
    fut_ext = fut_ext.drop_duplicates(['trade_date', 'expiry', 'contract', 'session'], keep='last')
    reg_df = fut_ext.loc[fut_ext['session'].eq('regular') & fut_ext['close'].gt(0) & fut_ext['volume'].gt(0)]
    reg_close_lookup = reg_df.set_index(['trade_date', 'contract', 'expiry'])['close'].to_dict()
    map_prior = {right: left for left, right in zip(cal_ext[:-1], cal_ext[1:], strict=True)}

    night_open_map: dict[tuple[pd.Timestamp, str], dict[str, float]] = {}
    for row in fut_ext.loc[fut_ext['session'].eq('night') & fut_ext['open'].gt(0) & fut_ext['volume'].gt(0)].itertuples(index=False):
        earlier = map_prior.get(row.trade_date)
        if earlier is None or row.contract not in ('TX', 'TE', 'TF') or row.expiry < earlier.strftime('%Y%m'):
            continue
        ref = reg_close_lookup.get((earlier, row.contract, row.expiry), np.nan)
        if np.isfinite(ref) and ref > 0:
            night_open_map.setdefault((earlier, row.contract), {})[row.expiry] = float(row.open / ref - 1.0)
    opening_ext = {k: v[min(v)] for k, v in night_open_map.items()}
    evening_ext = pd.DataFrame(dict(
        date=cal_ext,
        f_evening_tx_open=[opening_ext.get((d, 'TX'), np.nan) for d in cal_ext],
        f_evening_te_open=[opening_ext.get((d, 'TE'), np.nan) for d in cal_ext],
    ))
    evening_ext['f_evening_te_minus_tx'] = evening_ext['f_evening_te_open'] - evening_ext['f_evening_tx_open']

    core_ext = prices_ext.loc[prices_ext['ticker'].isin(TRAINING_TICKERS)].copy()
    c_mat_e = core_ext.pivot(index='date', columns='ticker', values='close').reindex(index=cal_ext, columns=TRAINING_TICKERS)
    r_mat_e = c_mat_e.pct_change(1, fill_method=None)
    f10_mkt_e = r_mat_e.mean(axis=1).where(r_mat_e.notna().all(axis=1))
    f10_tech_e = r_mat_e[list(TRAINING_TICKERS[:5] + ('2383', '3037'))].mean(axis=1)
    f10_fin_e = r_mat_e[['2881', '2891']].mean(axis=1).where(r_mat_e[['2881', '2891']].notna().all(axis=1))
    f10_mvol_e = f10_mkt_e.rolling(20, min_periods=12).std().clip(lower=0.004)

    fs_ext, tf_ext = pd.DataFrame({'date': cal_ext}), pd.DataFrame({'date': cal_ext})
    for code, bench, target_df in (('TX', f10_mkt_e, fs_ext), ('TE', f10_tech_e, fs_ext), ('TF', f10_fin_e, tf_ext)):
        lc = code.lower()
        sub = fut_ext.loc[fut_ext['contract'].eq(code)].copy()
        reg_all = sub.loc[sub['session'].eq('regular') & sub['close'].gt(0)].drop_duplicates(['trade_date', 'expiry'], keep='last').sort_values(['expiry', 'trade_date'])
        reg_all['prev_close'] = reg_all.groupby('expiry')['close'].shift(1)
        reg_s = reg_all.loc[reg_all['expiry'].str.fullmatch(r'[0-9]{6}', na=False) & reg_all['expiry'].ge(reg_all['trade_date'].dt.strftime('%Y%m'))].sort_values(['trade_date', 'expiry']).drop_duplicates('trade_date')
        reg_s['ret_reg'] = reg_s['close'] / reg_s['prev_close'] - 1.0
        hl = (reg_s['high'] - reg_s['low']).where(reg_s['high'] > reg_s['low'])
        reg_s['reg_close_loc'] = ((reg_s['close'] - reg_s['low']) / hl).fillna(0.5) - 0.5
        reg_s = reg_s.set_index('trade_date').reindex(cal_ext)
        prev_n = sub.loc[sub['session'].eq('night') & sub['open'].gt(0) & sub['close'].gt(0) & sub['trade_date'].isin(cal_ext) & sub['expiry'].str.fullmatch(r'[0-9]{6}', na=False) & sub['expiry'].ge(sub['trade_date'].dt.strftime('%Y%m'))].sort_values(['trade_date', 'expiry']).drop_duplicates('trade_date').set_index('trade_date').reindex(cal_ext)
        target_df[f'f_{lc}_basis_1345'] = np.clip((reg_s['ret_reg'] - bench).to_numpy(dtype=float), -0.06, 0.06)
        target_df[f'f_{lc}_reg_close_loc'] = reg_s['reg_close_loc'].to_numpy(dtype=float)
        target_df[f'f_prev_{lc}_night_ret'] = np.clip((prev_n['close'] / prev_n['open'] - 1.0).to_numpy(dtype=float), -0.10, 0.10)
        target_df[f'f_prev_{lc}_night_range'] = np.clip(((prev_n['high'] - prev_n['low']) / prev_n['open']).to_numpy(dtype=float), 0.0, 0.15)
    tf_ev_s = pd.Series([opening_ext.get((d, 'TF'), np.nan) for d in cal_ext], index=cal_ext)
    tf_ext['f_evening_tf_open'] = tf_ev_s.to_numpy(dtype=float)
    tf_ext['f_evening_tf_z'] = np.clip((tf_ev_s / f10_mvol_e).to_numpy(dtype=float), -6.0, 6.0)
    v5_term_ext = build_v5_futures_term_features(fut_ext, cal_ext)
    tx_close_ext = _front_tx_close_series(fut_ext, cal_ext)
    txo_ext = build_txo_options_features(txo_raw, tx_close_ext, cal_ext, f10_mkt_vol20=f10_mvol_e)
    sbl_mext, sbl_sext = build_sbl_features(sbl_raw, prices_ext, cal_ext)
    rev_mext, rev_sext = build_monthly_revenue_features(rev_raw, cal_ext, syms_126)
    dom_ext = build_global_domain_macro_features(dom_raw, cal_ext)
    vf_ext = build_valuation_shareholding_features(per_raw, fsh_raw, cal_ext, syms_126)

    flows = pd.read_csv(inst_path, dtype={'stock_id': str})
    flows = flows.loc[flows['stock_id'].isin(needed_ext)].rename(columns={'stock_id': 'ticker'})
    flows['date'] = pd.to_datetime(flows['date'])
    flows = flows.loc[flows['date'].isin(cal_ext)].assign(net=lambda x: x['buy'] - x['sell'])
    ftypes = {'Foreign_Investor': 'foreign_net', 'Foreign_Dealer_Self': 'foreign_net', 'Investment_Trust': 'trust_net', 'Dealer_Hedging': 'dealer_net', 'Dealer_self': 'dealer_net', 'Dealer': 'dealer_net'}
    flows = flows.assign(bucket=flows['name'].map(ftypes)).groupby(['date', 'ticker', 'bucket'])['net'].sum().unstack().reset_index()
    margin = pd.read_csv(margin_path, dtype={'stock_id': str}).rename(columns={'stock_id': 'ticker', 'MarginPurchaseTodayBalance': 'margin_bal', 'ShortSaleTodayBalance': 'short_bal'})
    margin['date'] = pd.to_datetime(margin['date'])
    margin = margin.loc[margin['date'].isin(cal_ext) & margin['ticker'].isin(needed_ext), ['date', 'ticker', 'margin_bal', 'short_bal']]
    extra_t86 = []
    for folder, func in (('flow', parse_twse_t86), ('margin', parse_twse_margin)):
        upd = pd.concat([func(_verified_raw(p), str(pd.Timestamp(p.stem).date())) for p in sorted((D / folder).glob('????????.json'))], ignore_index=True)
        upd = upd.loc[upd['ticker'].isin(needed_ext)]
        if folder == 'flow':
            extra_t86.append(upd)
            flows = pd.concat([flows, upd], ignore_index=True).drop_duplicates(['date', 'ticker'], keep='last')
        else:
            margin = pd.concat([margin, upd], ignore_index=True).drop_duplicates(['date', 'ticker'], keep='last')

    p_vol = prices_ext[['date', 'ticker', 'volume']].drop_duplicates(['date', 'ticker'], keep='last')
    tks_e = sorted(p_vol['ticker'].unique())
    vol_m = p_vol.pivot(index='date', columns='ticker', values='volume').reindex(index=cal_ext, columns=tks_e)
    denom_e = vol_m.rolling(20, min_periods=10).mean().shift(1)
    denom_e = denom_e.where(denom_e > 1e3)
    for_l1 = flows.pivot(index='date', columns='ticker', values='foreign_net').reindex(index=cal_ext, columns=tks_e).shift(1)
    tru_l1 = flows.pivot(index='date', columns='ticker', values='trust_net').reindex(index=cal_ext, columns=tks_e).shift(1)
    dlr_l1 = flows.pivot(index='date', columns='ticker', values='dealer_net').reindex(index=cal_ext, columns=tks_e).shift(1)
    m_l1 = margin.pivot(index='date', columns='ticker', values='margin_bal').reindex(index=cal_ext, columns=tks_e).astype(float).shift(1)
    s_l1 = margin.pivot(index='date', columns='ticker', values='short_bal').reindex(index=cal_ext, columns=tks_e).astype(float).shift(1)
    m_p5 = m_l1.shift(5)
    slow_stk_ext = pd.concat([
        pd.DataFrame(dict(
            date=cal_ext, ticker=tk,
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
    macro_ext = parse_yahoo_macro(us_raw, cal_ext, datetime.combine(LAST_DAY.date(), datetime.min.time(), LOCAL) + pd.Timedelta(hours=19, minutes=50))
    us_sec_ext = build_us_7sector_table(sector_path, cal_ext)
    v5_asia_ext = build_v5_asia_nvda_macro_features(events_path, nk_path, cal_ext)
    v5_dh_ext = build_v5_dealer_hedge_features(inst_path, prices_ext, cal_ext, extra_t86=extra_t86[0] if extra_t86 else None)

    panel_ext = _build_panel(
        prices_ext, cal_ext, ev=evening_ext, fs=fs_ext, tf=tf_ext, sm=macro_ext, ss=slow_stk_ext, us=us_sec_ext,
        vt=v5_term_ext, va=v5_asia_ext, vd=v5_dh_ext, txm=txo_ext, sbm=sbl_mext, sbs=sbl_sext, rvm=rev_mext, rvs=rev_sext,
        dom=dom_ext, vf=vf_ext,
    )
    targets_ext = build_targets(prices_ext, cal_ext, syms_126)
    frame_ext = targets_ext.merge(panel_ext, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame_ext = frame_ext.drop(columns=[c for c in frame_ext.columns if c.endswith('_p')])

    # Build exact 2015-2026 statutory hurdle maps for H=10 across BOTH frame_126 and frame_ext!
    h_map_126 = _build_full_hurdle_dict(frame_126, actions_all, horizons=(10,))
    h_map_ext = _build_full_hurdle_dict(frame_ext, actions_all, horizons=(10,))
    print(f'Full statutory H=10 hurdle entries: 126d/hist={len(h_map_126)}, ext={len(h_map_ext)}', flush=True)

    held_dates = pd.DatetimeIndex(sorted(held['date'].unique()))
    test_start = held_dates[0]
    pos_start = calendar.get_loc(test_start)
    dev_end = pos_start - max(HORIZONS)
    dev_folds = [calendar[dev_end - 126 * j: dev_end - 126 * (j - 1)] for j in range(4, 0, -1)]
    rows_175_all = frame_ext.loc[frame_ext['date'].isin(days_175) & frame_ext['return_10'].notna()].copy()

    # =========================================================================
    # STAGE 2: Paired Comparison: V5_Exact vs V6_SurgicalDomain_EconHurdle (H=10)
    # =========================================================================
    print('\n=== STAGE 2: Paired Comparison V5_Exact vs V6_SurgicalDomain_EconHurdle (H=10) ===', flush=True)
    suites_spec = {
        'V5_Exact_WithDevHurdle': dict(use_dom=False, use_train_hurdle=False),
        'V6_SurgicalDomain_Econ': dict(use_dom=True, use_train_hurdle=True),
    }

    suite_reports = {}
    suite_preds = {}
    suite_models = {}

    for sname, sp in suites_spec.items():
        cfgs = {
            'G2_GAM': V5GoalConfig(name='G2_GAM', family='regclim_gam', horizon_sources=DEFAULT_HORIZON_SOURCES, training_days=1512, calibration_days=504, regime_balanced=True, use_group_dro=True, use_embeddings=True, use_v6_domain=sp['use_dom'], clim_cap=0.30),
            'G3_LGBM_2520': V5GoalConfig(name='G3_LGBM_2520', family='regclim_mono_lgbm', horizon_sources=DEFAULT_HORIZON_SOURCES, training_days=2520, calibration_days=504, regime_balanced=True, use_group_dro=False, use_embeddings=True, use_v6_domain=sp['use_dom'], clim_cap=0.30),
            'G7_LGBM_1512': V5GoalConfig(name='G7_LGBM_1512', family='regclim_mono_lgbm', horizon_sources=DEFAULT_HORIZON_SOURCES, training_days=1512, calibration_days=504, regime_balanced=True, use_group_dro=False, use_embeddings=True, use_v6_domain=sp['use_dom'], clim_cap=0.30),
            'G6_EmbKNN': V5GoalConfig(name='G6_EmbKNN', family='emb_knn_multi', horizon_sources=DEFAULT_HORIZON_SOURCES, training_days=1512, calibration_days=504, regime_balanced=False, use_group_dro=False, use_embeddings=True, use_v6_domain=sp['use_dom']),
        }
        train_hmap = h_map_126 if sp['use_train_hurdle'] else None
        dev_m, p175_m, fin_m = {}, {}, {}

        with threadpool_limits(limits=1):
            for cname, cfg in cfgs.items():
                st0 = time.time()
                parts_d = []
                for days in dev_folds:
                    sf = fit_v5_goal_suite(frame_126, calendar, days[0], cfg, hurdle_map=train_hmap, horizons=(10,))
                    dev_in = frame_126.loc[frame_126['date'].isin(days) & frame_126['ticker'].isin(TRAINING_TICKERS)].copy()
                    parts_d.append(predict_v5_goal_suite(sf, dev_in, hurdle_map=h_map_126, horizons=(10,)))
                dev_m[cname] = pd.concat(parts_d, ignore_index=True)

                s_fin = fit_v5_goal_suite(frame_126, calendar, test_start, cfg, hurdle_map=train_hmap, horizons=(10,))
                fin_m[cname] = s_fin
                p175_m[cname] = predict_v5_goal_suite(s_fin, rows_175_all, hurdle_map=h_map_ext, horizons=(10,))
                sc2881_d = _score_single(dev_m[cname].loc[dev_m[cname]['ticker'].eq('2881')], 10)
                sc2881_175 = _score_single(p175_m[cname].loc[p175_m[cname]['ticker'].eq('2881')], 10)
                sc2881_49 = _score_single(p175_m[cname].loc[p175_m[cname]['ticker'].eq('2881') & (p175_m[cname]['date'] >= EXT_START)], 10)
                print(f'  [{sname:22s} | {cname:12s}] ({time.time()-st0:4.1f}s) 2881 Dev504={sc2881_d["accuracy"]*100:.2f}% (B={sc2881_d["brier"]:.4f}) | 175d={sc2881_175["accuracy"]*100:.2f}% (bal={(sc2881_175["balanced_accuracy"] or 0)*100:.1f}%) | 49d_BEAR={sc2881_49["accuracy"]*100:.2f}%', flush=True)

        # Strictly Fixed-10 Dev-fitted BIN pool (ALL 10 Fixed-10 stocks on Dev folds -> zero target snooping!)
        cnames = list(cfgs.keys())
        base_d = dev_m[cnames[0]][['date', 'ticker', 'horizon', 'actual_return']].copy()
        for c in cnames:
            base_d = base_d.merge(dev_m[c][['date', 'ticker', 'probability_up']].rename(columns={'probability_up': f'p_{c}'}), on=['date', 'ticker'], how='inner')
        pm_d = np.column_stack([base_d[f'p_{c}'].to_numpy(dtype=float) for c in cnames])
        y_d = base_d['actual_return'].gt(0.0).to_numpy(dtype=float)
        w_f10 = bin_log_odds_pool(pm_d, y_d, corr_penalty=0.30)
        w_map = {c: round(float(v), 4) for c, v in zip(cnames, w_f10, strict=True)}
        base_d['probability_up'] = apply_log_odds_pool(pm_d, w_f10)

        base_175 = p175_m[cnames[0]][['date', 'ticker', 'horizon', 'actual_return']].copy()
        for c in cnames:
            base_175 = base_175.merge(p175_m[c][['date', 'ticker', 'probability_up']].rename(columns={'probability_up': f'p_{c}'}), on=['date', 'ticker'], how='inner')
        base_175['probability_up'] = apply_log_odds_pool(np.column_stack([base_175[f'p_{c}'].to_numpy(dtype=float) for c in cnames]), w_f10)

        suite_preds[sname] = (base_d, base_175)
        suite_models[sname] = dict(fits=fin_m, weights=w_map)

        # Score 2881, 2891, ALL Fixed-10, and 5 Unseen Financial Peers!
        per_tk = {}
        print(f'\n  >>> [{sname}] Fixed-10 BIN weights={w_map}', flush=True)
        for tk in ('2881', '2891', *fin_peers):
            g175 = base_175.loc[base_175['ticker'].eq(tk)]
            g126 = g175.loc[g175['date'] < EXT_START]
            g49 = g175.loc[g175['date'] >= EXT_START]
            gd = base_d.loc[base_d['ticker'].eq(tk)]
            sd = _score_single(gd, 10) if not gd.empty else None
            s126, s49, s175 = _score_single(g126, 10), _score_single(g49, 10), _score_single(g175, 10)
            per_tk[tk] = dict(dev_504d=sd, holdout_126d=s126, bear_49d=s49, full_175d=s175)
            role = 'F10-TARGET' if tk in ('2881', '2891') else 'ZERO-SHOT '
            dev_s = f'Dev504={sd["accuracy"]*100:.2f}%(bal={(sd["balanced_accuracy"] or 0)*100:.1f}%,B={sd["brier"]:.4f})' if sd else 'Unseen External'
            print(
                f'      [{role} {tk}] {dev_s:34s} | 126d={s126["accuracy"]*100:.2f}% | 49d_BEAR={s49["accuracy"]*100:.2f}% | '
                f'175d={s175["accuracy"]*100:.2f}% (base={s175["base_up"]*100:.1f}%, edge={s175["edge_vs_majority"]*100:+.2f}pp, bal={(s175["balanced_accuracy"] or 0)*100:.1f}%, u/d={(s175["up_recall"] or 0)*100:.0f}/{(s175["not_up_recall"] or 0)*100:.0f}%, p={s175["boot_vs_majority"]["p_one_sided"]})',
                flush=True,
            )

        # Overall Fixed-10 dev & 175d summary
        f10_dev_sc = _score_single(base_d, 10)
        f10_175_sc = _score_single(base_175.loc[base_175['ticker'].isin(TRAINING_TICKERS)], 10)
        suite_reports[sname] = dict(
            weights=w_map,
            f10_dev_brier=f10_dev_sc['brier'],
            f10_dev_acc=f10_dev_sc['accuracy'],
            f10_175d_acc=f10_175_sc['accuracy'],
            per_ticker=per_tk,
        )
        base_d[['date', 'ticker', 'horizon', 'actual_return', 'probability_up']].to_parquet(OUT / f'{sname.lower()}_dev.parquet', index=False)
        base_175[['date', 'ticker', 'horizon', 'actual_return', 'probability_up']].to_parquet(OUT / f'{sname.lower()}_175d.parquet', index=False)

    # =========================================================================
    # STAGE 3: Full 6-Year Expanding Purged Walk-Forward Audit (2021-2026) on 2881 T+10
    # =========================================================================
    print('\n=== STAGE 3: Full 6-Year Expanding Purged Walk-Forward Audit (2021..2026) — V6_SurgicalDomain_Econ ===', flush=True)
    wf_start_idx = calendar.get_loc(pd.Timestamp('2021-01-04'))
    wf_folds = []
    idx = wf_start_idx
    while idx < pos_start:
        end_i = min(idx + 126, pos_start)
        if end_i - idx >= 40:
            wf_folds.append(calendar[idx:end_i])
        idx = end_i

    v6_w = suite_models['V6_SurgicalDomain_Econ']['weights']
    v6_cfgs = {
        'G2_GAM': V5GoalConfig(name='G2_GAM', family='regclim_gam', horizon_sources=DEFAULT_HORIZON_SOURCES, training_days=1512, calibration_days=504, regime_balanced=True, use_group_dro=True, use_embeddings=True, use_v6_domain=True, clim_cap=0.30),
        'G3_LGBM_2520': V5GoalConfig(name='G3_LGBM_2520', family='regclim_mono_lgbm', horizon_sources=DEFAULT_HORIZON_SOURCES, training_days=2520, calibration_days=504, regime_balanced=True, use_group_dro=False, use_embeddings=True, use_v6_domain=True, clim_cap=0.30),
        'G7_LGBM_1512': V5GoalConfig(name='G7_LGBM_1512', family='regclim_mono_lgbm', horizon_sources=DEFAULT_HORIZON_SOURCES, training_days=1512, calibration_days=504, regime_balanced=True, use_group_dro=False, use_embeddings=True, use_v6_domain=True, clim_cap=0.30),
        'G6_EmbKNN': V5GoalConfig(name='G6_EmbKNN', family='emb_knn_multi', horizon_sources=DEFAULT_HORIZON_SOURCES, training_days=1512, calibration_days=504, regime_balanced=False, use_group_dro=False, use_embeddings=True, use_v6_domain=True),
    }
    wf_parts = {c: [] for c in v6_cfgs}
    with threadpool_limits(limits=1):
        for fd in wf_folds:
            f_in = frame_126.loc[frame_126['date'].isin(fd) & frame_126['ticker'].isin(('2881', '2891'))].copy()
            for cname, cfg in v6_cfgs.items():
                sf = fit_v5_goal_suite(frame_126, calendar, fd[0], cfg, hurdle_map=h_map_126, horizons=(10,))
                wf_parts[cname].append(predict_v5_goal_suite(sf, f_in, hurdle_map=h_map_126, horizons=(10,)))

    cnames = list(v6_cfgs.keys())
    w_vec = np.array([v6_w[c] for c in cnames], dtype=float)
    w_vec = w_vec / w_vec.sum()
    wf_base = pd.concat(wf_parts[cnames[0]], ignore_index=True)[['date', 'ticker', 'horizon', 'actual_return']].copy()
    pm_wf = np.column_stack([pd.concat(wf_parts[c], ignore_index=True)['probability_up'].to_numpy(dtype=float) for c in cnames])
    wf_base['probability_up'] = apply_log_odds_pool(pm_wf, w_vec)

    v6_175_all = suite_preds['V6_SurgicalDomain_Econ'][1]
    wf_final = {}
    for tk in ('2881', '2891'):
        full_tk = pd.concat([
            wf_base.loc[wf_base['ticker'].eq(tk)],
            v6_175_all.loc[v6_175_all['ticker'].eq(tk), ['date', 'ticker', 'horizon', 'actual_return', 'probability_up']],
        ], ignore_index=True).drop_duplicates('date', keep='last').sort_values('date')
        full_tk['year'] = pd.to_datetime(full_tk['date']).dt.year
        by_yr = {}
        print(f'\n  --- 6-Year (2021-2026) Purged Walk-Forward: {tk} T+10 ---', flush=True)
        for yr, g in full_tk.groupby('year'):
            sy = _score_single(g, 10)
            by_yr[str(yr)] = dict(n=sy['n'], acc=sy['accuracy'], base=sy['base_up'], edge=sy['edge_vs_majority'], bal=sy['balanced_accuracy'], brier=sy['brier'])
            print(f'    {yr}: n={sy["n"]:3d} | acc={sy["accuracy"]*100:.2f}% | base={sy["base_up"]*100:.1f}% | edge={sy["edge_vs_majority"]*100:+.2f}pp | bal={(sy["balanced_accuracy"] or 0)*100:.1f}% | B={sy["brier"]:.4f}', flush=True)
        sc_all = _score_single(full_tk, 10)
        sc_2426 = _score_single(full_tk.loc[full_tk['date'] >= '2024-01-01'], 10)
        wf_final[tk] = dict(full_6yr_2021_2026=sc_all, recent_3yr_2024_2026=sc_2426, by_year=by_yr)
        print(f'    >> 3-Year (2024-2026, n={sc_2426["n"]}): acc={sc_2426["accuracy"]*100:.2f}% (base={sc_2426["base_up"]*100:.1f}%, edge={sc_2426["edge_vs_majority"]*100:+.2f}pp, bal={(sc_2426["balanced_accuracy"] or 0)*100:.1f}%, B={sc_2426["brier"]:.4f}, p={sc_2426["boot_vs_majority"]["p_one_sided"]})', flush=True)
        print(f'    >> 6-Year (2021-2026, n={sc_all["n"]}): acc={sc_all["accuracy"]*100:.2f}% (base={sc_all["base_up"]*100:.1f}%, edge={sc_all["edge_vs_majority"]*100:+.2f}pp, bal={(sc_all["balanced_accuracy"] or 0)*100:.1f}%, B={sc_all["brier"]:.4f}, p={sc_all["boot_vs_majority"]["p_one_sided"]})', flush=True)

    joblib.dump(suite_models['V6_SurgicalDomain_Econ'], OUT / 'v6_surgical_domain_champion.joblib', compress=3)
    report = dict(
        evidence='historical_reconstruction',
        actual_issue_days=0,
        elapsed_sec=round(time.time() - t0, 1),
        paired_suites=suite_reports,
        walkforward_6yr=wf_final,
    )
    _write_json(OUT / 'report.json', report)
    print(f'\nSpecialist-75 Run-03 complete in {time.time()-t0:.1f}s -> {OUT / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
