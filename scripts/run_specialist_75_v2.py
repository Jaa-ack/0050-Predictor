"""V6 Domain-Decoupled Single-Stock >=75% Specialist Runner (`run-02`):
  - Pairs 10-stock Fixed-10 Decoupled Layer-1 (Market + Dedicated Financial/Tech Sector)
    + Layer-2 Economic-Return Residual with newly acquired Global Bond/Yield/FX/Insurer/AI-Chain
    macro, T-1 Valuation (PBR/DY/PER), T-1 Foreign Shareholding, 2015-2026 Statutory Ex-Rights/
    Ex-Dividend Physical Hurdles (applied uniformly in Train, Cal, Dev504, and Holdout!),
    TXO Options Skew, SBL T-1, and Monthly Revenue PIT.
  - Runs paired ablation (with vs without new Domain PIT features).
  - Synthesizes Dev-fitted BIN Ensembles (Decoupled-Only & Decoupled+V5+Direct Specialist).
  - Evaluates 504d Multi-Regime Dev, 126d Classic Bull Holdout, 49d Bear Crash, 175d Full
    Bull+Bear Cycle, Zero-Shot Unseen Financial Peers (2882/2886/2892/2884/2885), AND a
    Full 6-Year Expanding Walk-Forward Audit (2021-2026, ~1,400+ trading days!) on 2881 T+10.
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
from scipy.special import expit, logit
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
from twquant.horizon_structural import apply_log_odds_pool, bin_log_odds_pool, horizon_vol_scale
from twquant.horizon_structural_combo import build_futures_structure_features, build_slow_flow_macro_features
from twquant.horizon_v3 import parse_twse_margin, parse_twse_t86, parse_yahoo_macro
from twquant.horizon_v4_lab import (
    build_tf_futures_features,
    build_us_7sector_table,
    historical_statutory_actions,
)
from twquant.horizon_v5 import add_v5_goal_interactions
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
    SpecialistConfig,
    add_specialist_stock_features,
    build_full_statutory_actions,
    build_global_domain_macro_features,
    build_horizon_hurdle_series,
    build_valuation_shareholding_features,
    fit_specialist,
    predict_specialist,
)
from twquant.specialist_decoupled import (
    DecoupledSpecConfig,
    build_decoupled_specialist_catalog,
    fit_decoupled_specialist,
    predict_decoupled_specialist,
)
from twquant.taifex_history import parse_taifex_history
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


def _apply_dev_hurdle_to_v5(v5_df: pd.DataFrame, frame_ref: pd.DataFrame, tk: str, h: int, actions_df: pd.DataFrame) -> pd.DataFrame:
    """Apply exact causal statutory hurdle adjustment to V5 dev predictions (which previously omitted Dev hurdles)."""
    sub = v5_df.loc[v5_df['ticker'].eq(tk) & v5_df['horizon'].eq(h)].copy()
    f_sub = frame_ref.loc[frame_ref['ticker'].eq(tk), ['date', f'target_date_{h}', 'f_volatility_20', 'f_overnight_vol_20']].drop_duplicates('date')
    m = sub.merge(f_sub, on='date', how='left')
    hurdle = build_horizon_hurdle_series(m['date'], m[f'target_date_{h}'], tk, actions_df)
    sig0 = horizon_vol_scale(m, h)
    odds = logit(np.clip(m['probability_up'].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)) - 1.85 * (hurdle / np.maximum(sig0, 1e-4))
    m['probability_up'] = np.clip(expit(odds), 1e-6, 1.0 - 1e-6)
    return m[['date', 'ticker', 'horizon', 'actual_return', 'probability_up']].copy()


def main():
    t0 = time.time()
    ROOT = (RUNTIME / 'specialist-75-20261209').resolve()
    SRC_SPEC = ROOT / 'sources'
    SRC_V5 = (RUNTIME / 'v5-goal-20261208/sources').resolve()
    OUT = ROOT / 'run-02'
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

    # =========================================================================
    # STAGE 2: V6 Domain-Decoupled Fixed-10 Specialist Competition
    # =========================================================================
    held_dates = pd.DatetimeIndex(sorted(held['date'].unique()))
    test_start = held_dates[0]
    pos_start = calendar.get_loc(test_start)
    dev_end = pos_start - max(HORIZONS)
    dev_folds = [calendar[dev_end - 126 * j: dev_end - 126 * (j - 1)] for j in range(4, 0, -1)]

    v5_dev = pd.read_parquet(RUNTIME / 'v5-goal-20261208/run-02/v5_goal_v2_floordef_dev.parquet')
    v5_176 = pd.read_parquet(RUNTIME / 'v5-goal-20261208/run-02/v5_goal_v2_floordef_176d.parquet')

    missions = [
        dict(ticker='2881', horizon=10, domain='financial', siblings=('2891',), zs_peers=('2882', '2886', '2892', '2884', '2885')),
        dict(ticker='2891', horizon=10, domain='financial', siblings=('2881',), zs_peers=('2882', '2886')),
    ]

    mission_reports = {}
    saved_champions = {}

    with threadpool_limits(limits=1):
        for m in missions:
            tk, h, dom_mode, sibs, zs_peers = m['ticker'], m['horizon'], m['domain'], m['siblings'], m['zs_peers']
            mkey = f'{tk}_T+{h}'
            print(f'\n==================== V6 DECOUPLED SPECIALIST: {mkey} ====================', flush=True)

            rows_126 = frame_126.loc[frame_126['date'].isin(held_dates) & frame_126['ticker'].eq(tk)].copy()
            rows_175 = frame_ext.loc[frame_ext['date'].isin(days_175) & frame_ext['ticker'].eq(tk) & frame_ext[f'return_{h}'].notna()].copy()

            # Fair V5 baseline WITH 2024-2025 Dev hurdles applied!
            v5_d = _apply_dev_hurdle_to_v5(v5_dev, frame_126, tk, h, actions_all)
            v5_175 = v5_176.loc[v5_176['ticker'].eq(tk) & v5_176['horizon'].eq(h) & v5_176['date'].isin(rows_175['date']), ['date', 'ticker', 'horizon', 'actual_return', 'probability_up']].copy()
            v5_126 = v5_175.loc[v5_175['date'] < EXT_START].copy()
            v5_49 = v5_175.loc[v5_175['date'] >= EXT_START].copy()
            sd_v5, s126_v5, s49_v5, s175_v5 = _score_single(v5_d, h), _score_single(v5_126, h), _score_single(v5_49, h), _score_single(v5_175, h)
            print(
                f'  [V5_FloorDef (+DevHurdle) ] Dev504={sd_v5["accuracy"]*100:.2f}% (bal={(sd_v5["balanced_accuracy"] or 0)*100:.1f}%, B={sd_v5["brier"]:.4f}) | '
                f'126d={s126_v5["accuracy"]*100:.2f}% | 49d_BEAR={s49_v5["accuracy"]*100:.2f}% | 175d={s175_v5["accuracy"]*100:.2f}% (bal={(s175_v5["balanced_accuracy"] or 0)*100:.1f}%)',
                flush=True,
            )

            # Paired Ablation: D1 WITHOUT new Domain PIT features vs D1 WITH Domain PIT features!
            catalog = build_decoupled_specialist_catalog(domain_mode=dom_mode)
            ablation_no_dom = DecoupledSpecConfig(
                name='D0_Ablation_NoDomainPIT', family='mono_lgbm', domain_mode=dom_mode,
                training_days=1512, calibration_days=504, use_domain_features=False,
                target_upweight=2.8, sector_upweight=1.8, calibrate_on_target_sector=True,
            )
            run_cfgs = {'D0_Ablation_NoDomainPIT': ablation_no_dom, **catalog}

            dev_map = {'V5_FloorDef': v5_d}
            p126_map = {'V5_FloorDef': v5_126}
            p175_map = {'V5_FloorDef': v5_175}
            fits_map = {}
            arch_rep = {}

            for cname, cfg in run_cfgs.items():
                st0 = time.time()
                fold_parts = []
                for days in dev_folds:
                    sf = fit_decoupled_specialist(frame_126, calendar, tk, h, days[0], cfg, actions_all)
                    dev_in = frame_126.loc[frame_126['date'].isin(days) & frame_126['ticker'].eq(tk)].copy()
                    fold_parts.append(predict_decoupled_specialist(sf, dev_in, actions_all))
                df_dev = pd.concat(fold_parts, ignore_index=True)

                s_fin = fit_decoupled_specialist(frame_126, calendar, tk, h, test_start, cfg, actions_all)
                df_126 = predict_decoupled_specialist(s_fin, rows_126, actions_all)
                df_175 = predict_decoupled_specialist(s_fin, rows_175, actions_all)
                df_49 = df_175.loc[df_175['date'] >= EXT_START].copy()

                sc_d, sc_126, sc_49, sc_175 = _score_single(df_dev, h), _score_single(df_126, h), _score_single(df_49, h), _score_single(df_175, h)
                if cname != 'D0_Ablation_NoDomainPIT':
                    dev_map[cname], p126_map[cname], p175_map[cname], fits_map[cname] = df_dev, df_126, df_175, s_fin
                arch_rep[cname] = dict(elapsed_sec=round(time.time() - st0, 1), dev_504d=sc_d, holdout_126d=sc_126, bear_49d=sc_49, full_175d=sc_175)
                print(
                    f'  [{cname:26s}] ({time.time()-st0:4.1f}s) Dev504={sc_d["accuracy"]*100:.2f}% (bal={(sc_d["balanced_accuracy"] or 0)*100:.1f}%, B={sc_d["brier"]:.4f}) | '
                    f'126d={sc_126["accuracy"]*100:.2f}% | 49d_BEAR={sc_49["accuracy"]*100:.2f}% | 175d={sc_175["accuracy"]*100:.2f}% (bal={(sc_175["balanced_accuracy"] or 0)*100:.1f}%)',
                    flush=True,
                )

            # Also add Run-01's strongest single-stock domain CatBoost (S4_Econ_MonoCatBoost) as a complementary diversity expert!
            s4_cfg = SpecialistConfig(
                name='S4_Domain_MonoCatBoost', family='econ_mono_cat', domain_mode=dom_mode,
                training_days=1800, calibration_days=504, top_k_features=45, use_monotone=True,
            )
            st0 = time.time()
            s4_folds = []
            for days in dev_folds:
                sf = fit_specialist(frame_126, calendar, tk, h, days[0], s4_cfg, actions_all)
                s4_folds.append(predict_specialist(sf, frame_126.loc[frame_126['date'].isin(days) & frame_126['ticker'].eq(tk)].copy(), actions_all))
            s4_dev = pd.concat(s4_folds, ignore_index=True)
            s4_fin = fit_specialist(frame_126, calendar, tk, h, test_start, s4_cfg, actions_all)
            s4_126 = predict_specialist(s4_fin, rows_126, actions_all)
            s4_175 = predict_specialist(s4_fin, rows_175, actions_all)
            s4_49 = s4_175.loc[s4_175['date'] >= EXT_START].copy()
            dev_map['S4_Domain_MonoCatBoost'], p126_map['S4_Domain_MonoCatBoost'], p175_map['S4_Domain_MonoCatBoost'], fits_map['S4_Domain_MonoCatBoost'] = s4_dev, s4_126, s4_175, s4_fin
            arch_rep['S4_Domain_MonoCatBoost'] = dict(
                elapsed_sec=round(time.time() - st0, 1), dev_504d=_score_single(s4_dev, h),
                holdout_126d=_score_single(s4_126, h), bear_49d=_score_single(s4_49, h), full_175d=_score_single(s4_175, h),
            )

            # Synthesize strictly Dev-fitted V6 Super-Ensembles!
            ens_rep = {}
            dec_only_names = list(catalog.keys())
            all_names = list(dev_map.keys())
            for ename, (pool, bal_w, corr_pen) in [
                ('V6_Decoupled_BIN', (dec_only_names, 0.10, 0.25)),
                ('V6_Super_BIN', (all_names, 0.12, 0.28)),
            ]:
                scores_e = {}
                for c in pool:
                    sd = _score_single(dev_map[c], h)
                    scores_e[c] = sd['brier'] - bal_w * (sd['balanced_accuracy'] or 0.5)
                top_c = sorted(pool, key=lambda c: scores_e[c])[:4]

                def _align(pdict):
                    b = pdict[top_c[0]][['date', 'ticker', 'horizon', 'actual_return']].copy()
                    for c in top_c:
                        b = b.merge(pdict[c][['date', 'probability_up']].rename(columns={'probability_up': f'p_{c}'}), on='date', how='inner')
                    return b

                dm = _align(dev_map)
                pm_d = np.column_stack([dm[f'p_{c}'].to_numpy(dtype=float) for c in top_c])
                y_d = dm['actual_return'].gt(0.0).to_numpy(dtype=float)
                w = bin_log_odds_pool(pm_d, y_d, corr_penalty=corr_pen)
                w_map = {c: round(float(v), 4) for c, v in zip(top_c, w, strict=True)}

                dm['probability_up'] = apply_log_odds_pool(pm_d, w)
                m126 = _align(p126_map)
                m126['probability_up'] = apply_log_odds_pool(np.column_stack([m126[f'p_{c}'].to_numpy(dtype=float) for c in top_c]), w)
                m175 = _align(p175_map)
                m175['probability_up'] = apply_log_odds_pool(np.column_stack([m175[f'p_{c}'].to_numpy(dtype=float) for c in top_c]), w)
                m49 = m175.loc[m175['date'] >= EXT_START].copy()

                sd_e, s126_e, s49_e, s175_e = _score_single(dm, h), _score_single(m126, h), _score_single(m49, h), _score_single(m175, h)
                # Paired bootstrap vs V5_FloorDef on 175d!
                m_vs_v5 = m175[['date', 'actual_return', 'probability_up']].merge(
                    v5_175[['date', 'probability_up']].rename(columns={'probability_up': 'p_v5'}), on='date', how='inner'
                )
                boot_vs_v5 = _block_bootstrap_edge(
                    m_vs_v5['actual_return'].gt(0.0).to_numpy(dtype=float),
                    m_vs_v5['probability_up'].to_numpy(dtype=float),
                    m_vs_v5['p_v5'].to_numpy(dtype=float),
                    block_len=h,
                )
                ens_rep[ename] = dict(
                    weights=w_map, dev_504d=sd_e, holdout_126d=s126_e, bear_49d=s49_e, full_175d=s175_e,
                    boot_175d_vs_v5=boot_vs_v5,
                )
                print(
                    f'  >> [{ename:18s}] Dev504={sd_e["accuracy"]*100:.2f}% (bal={(sd_e["balanced_accuracy"] or 0)*100:.1f}%, B={sd_e["brier"]:.4f}) | '
                    f'126d={s126_e["accuracy"]*100:.2f}% | 49d_BEAR={s49_e["accuracy"]*100:.2f}% | 175d={s175_e["accuracy"]*100:.2f}% (bal={(s175_e["balanced_accuracy"] or 0)*100:.1f}%, u/d={(s175_e["up_recall"] or 0)*100:.0f}/{(s175_e["not_up_recall"] or 0)*100:.0f}%) | w={w_map}',
                    flush=True,
                )

                m175[['date', 'ticker', 'horizon', 'actual_return', 'probability_up']].to_parquet(OUT / f'{mkey}_{ename}_175d.parquet', index=False)
                dm[['date', 'ticker', 'horizon', 'actual_return', 'probability_up']].to_parquet(OUT / f'{mkey}_{ename}_dev.parquet', index=False)

                # Zero-Shot Unseen Financial Peer Transfer (using V6_Decoupled_BIN — 100% trained ONLY on Fixed-10!)
                if ename == 'V6_Decoupled_BIN' and zs_peers:
                    zs_rep = {}
                    for ptk in zs_peers:
                        pr = frame_ext.loc[frame_ext['date'].isin(days_175) & frame_ext['ticker'].eq(ptk) & frame_ext[f'return_{h}'].notna()].copy()
                        if pr.empty:
                            continue
                        p_cols = [predict_decoupled_specialist(fits_map[c], pr, actions_all, ticker_override=ptk)['probability_up'].to_numpy(dtype=float) for c in top_c]
                        z_df = pd.DataFrame(dict(date=pr['date'].to_numpy(), actual_return=pr[f'return_{h}'].to_numpy(dtype=float), probability_up=apply_log_odds_pool(np.column_stack(p_cols), w)))
                        zs_rep[ptk] = dict(
                            full_175d=_score_single(z_df, h),
                            holdout_126d=_score_single(z_df.loc[z_df['date'] < EXT_START], h),
                            bear_49d=_score_single(z_df.loc[z_df['date'] >= EXT_START], h),
                        )
                        print(f'     Zero-Shot Unseen Peer {ptk}: 175d={zs_rep[ptk]["full_175d"]["accuracy"]*100:.2f}% (bal={(zs_rep[ptk]["full_175d"]["balanced_accuracy"] or 0)*100:.1f}%) | 126d={zs_rep[ptk]["holdout_126d"]["accuracy"]*100:.2f}% | 49d_BEAR={zs_rep[ptk]["bear_49d"]["accuracy"]*100:.2f}%', flush=True)
                    ens_rep[ename]['zero_shot_peers'] = zs_rep

            mission_reports[mkey] = dict(
                ticker=tk, horizon=h, domain=dom_mode,
                v5_floor_with_dev_hurdle=dict(dev_504d=sd_v5, holdout_126d=s126_v5, bear_49d=s49_v5, full_175d=s175_v5),
                architectures=arch_rep,
                ensembles=ens_rep,
            )
            saved_champions[mkey] = dict(fits=fits_map, weights={k: v['weights'] for k, v in ens_rep.items()})

    # =========================================================================
    # STAGE 3: Full 5-Year Purged Expanding Walk-Forward Audit (2021-2026) on 2881_T+10
    # =========================================================================
    print('\n=== STAGE 3: Multi-Year Purged Walk-Forward Audit (2021..2026) on 2881_T+10 ===', flush=True)
    wf_start_idx = calendar.get_loc(pd.Timestamp('2021-01-04'))
    wf_folds = []
    idx = wf_start_idx
    while idx < pos_start:
        end_i = min(idx + 126, pos_start)
        if end_i - idx >= 40:
            wf_folds.append(calendar[idx:end_i])
        idx = end_i

    wf_cfgs = {k: v for k, v in build_decoupled_specialist_catalog('financial').items() if k in ('D1_Decoupled_MonoLGBM_1512', 'D3_Decoupled_SplineGAM_DRO', 'D4_Decoupled_MonoCatBoost', 'D5_Decoupled_EmbKNN_Domain')}
    wf_preds_by_m = {k: [] for k in wf_cfgs}
    with threadpool_limits(limits=1):
        for fd in wf_folds:
            f_in = frame_126.loc[frame_126['date'].isin(fd) & frame_126['ticker'].eq('2881')].copy()
            for cname, cfg in wf_cfgs.items():
                sf = fit_decoupled_specialist(frame_126, calendar, '2881', 10, fd[0], cfg, actions_all)
                wf_preds_by_m[cname].append(predict_decoupled_specialist(sf, f_in, actions_all))

    # Concatenate historical 2021-2026-03 walk-forward + 2026-03..12 175d out-of-sample (zero leakage!)
    wf_summary = {}
    for cname in wf_cfgs:
        df_hist = pd.concat(wf_preds_by_m[cname], ignore_index=True)
        df_post = pd.read_parquet(OUT / '2881_T+10_V6_Decoupled_BIN_175d.parquet') if cname == 'ENSEMBLE' else None
        df_hist['year'] = pd.to_datetime(df_hist['date']).dt.year
        by_yr = {}
        for yr, g in df_hist.groupby('year'):
            sc_y = _score_single(g, 10)
            by_yr[str(yr)] = dict(n=sc_y['n'], acc=sc_y['accuracy'], base=sc_y['base_up'], bal=sc_y['balanced_accuracy'], brier=sc_y['brier'])
        wf_summary[cname] = dict(all_2021_2026Q1=_score_single(df_hist, 10), by_year=by_yr)
        sc_a = wf_summary[cname]['all_2021_2026Q1']
        print(f'  [WF 2021..2026Q1 {cname:26s}] n={sc_a["n"]} acc={sc_a["accuracy"]*100:.2f}% (base={sc_a["base_up"]*100:.1f}%, bal={(sc_a["balanced_accuracy"] or 0)*100:.1f}%, B={sc_a["brier"]:.4f})', flush=True)

    # Equal-weight multi-year decoupled blend across the 4 diverse families (no snooping!)
    base_wf = pd.concat(wf_preds_by_m['D1_Decoupled_MonoLGBM_1512'], ignore_index=True)[['date', 'ticker', 'horizon', 'actual_return']].copy()
    p_cols_wf = [pd.concat(wf_preds_by_m[c], ignore_index=True)['probability_up'].to_numpy(dtype=float) for c in wf_cfgs]
    base_wf['probability_up'] = apply_log_odds_pool(np.column_stack(p_cols_wf), np.full(len(wf_cfgs), 1.0 / len(wf_cfgs)))
    post_175 = pd.read_parquet(OUT / '2881_T+10_V6_Decoupled_BIN_175d.parquet')
    full_6yr = pd.concat([base_wf, post_175], ignore_index=True).drop_duplicates('date', keep='last').sort_values('date')
    full_6yr['year'] = pd.to_datetime(full_6yr['date']).dt.year
    yr_table = {}
    for yr, g in full_6yr.groupby('year'):
        sy = _score_single(g, 10)
        yr_table[str(yr)] = dict(n=sy['n'], acc=sy['accuracy'], base=sy['base_up'], bal=sy['balanced_accuracy'], brier=sy['brier'])
        print(f'    Year {yr}: n={sy["n"]:3d} | acc={sy["accuracy"]*100:.2f}% | base={sy["base_up"]*100:.1f}% | bal={(sy["balanced_accuracy"] or 0)*100:.1f}% | B={sy["brier"]:.4f}', flush=True)
    sc_6yr = _score_single(full_6yr, 10)
    print(f'  >> FULL 6-YEAR (2021-2026, n={sc_6yr["n"]}) 2881_T+10: acc={sc_6yr["accuracy"]*100:.2f}% (base={sc_6yr["base_up"]*100:.1f}%, bal={(sc_6yr["balanced_accuracy"] or 0)*100:.1f}%, B={sc_6yr["brier"]:.4f})', flush=True)

    joblib.dump(saved_champions, OUT / 'v6_decoupled_specialists.joblib', compress=3)
    report = dict(
        evidence='historical_reconstruction',
        actual_issue_days=0,
        elapsed_sec=round(time.time() - t0, 1),
        missions=mission_reports,
        walkforward_6yr_2881_t10=dict(per_model=wf_summary, full_6yr_2021_2026=sc_6yr, by_year=yr_table),
    )
    _write_json(OUT / 'report.json', report)
    print(f'\nSpecialist-75 Run-02 complete in {time.time()-t0:.1f}s -> {OUT / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
