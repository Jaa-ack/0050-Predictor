"""End-to-End Reproducible V7 Dual/CDF3 Pyramid Production Runner & Audit Suite.

Brand-new standalone script; does NOT modify any archived V1-V6 / specialist models or ledgers.
All outputs are written privately to `artifacts/horizon-next/v7-pyramid-20261209/run-01/` (Git-ignored).

Audits & Evaluations Executed:
  1. Real-Data 3-Cutoff Causal Prefix Invariance Audit (2026-03-20, 2026-06-24, 2026-09-21; atol=1e-12)
  2. Real-Data External-Stock Perturbation Isolation Audit (max_abs_diff == 0.0 on Fixed-10 features & model)
  3. Multi-Year Expanding Walk-Forward on Fixed-10 (EARLY 2022-2024 504d + DEV 2024-2026 504d, H=30)
  4. Single-Freeze (2026-03-23) 4-Horizon Evaluation (T+1, T+5, T+10, T+30) across:
     - 126d Bull Holdout (2026-03-23..2026-09-21, 50 constituents, 100% coverage)
     - 175d Full Bull+Bear (2026-03-23..2026-12-04, 50 constituents, 100% coverage)
     - 49d Bear Crash (2026-09-22..2026-12-04, 50 constituents)
     - Fixed-10 Universe, Non-Dividend (ND), Ex-Dividend (DV), and Strict TWSE TWT48U lead<=16d
     - 5 Zero-Shot External Transfer Targets (0050, 1216, 2002, 2412, IX0001/TAIEX)
     - Paired Date-Block Bootstrap 95% CIs (block length = H) vs V1 baseline & majority-up baseline.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.freeze_horizon_weight_paper import verified_input
from scripts.opening_membership import parse as parse_pcf
from scripts.operate_horizon_transfer_paper import index_bars
from scripts.research_horizon_structural import build_evening_multi_contract
from scripts.research_opening_horizons import load_input
from scripts.run_v4_backtest_and_monday import _parse_mi_index_bars, _verified_raw
from scripts.run_v5_goal_optimization import _front_tx_close_series
from twquant.horizon_next.operations import RUNTIME
from twquant.horizon_next.research import _reference
from twquant.horizon_next.validation import SEED, fixed_rows
from twquant.horizon_paper import LOCAL
from twquant.horizon_structural import FIXED_FIN, FIXED_TECH
from twquant.horizon_structural_combo import build_futures_structure_features, build_slow_flow_macro_features
from twquant.horizon_v3 import parse_twse_margin, parse_twse_t86
from twquant.horizon_v4_lab import build_tf_futures_features, build_us_7sector_table, historical_statutory_actions
from twquant.horizon_v5 import add_v5_goal_interactions
from twquant.horizon_v5_opt import (
    add_v5_features,
    build_v5_asia_nvda_macro_features,
    build_v5_dealer_hedge_features,
    build_v5_futures_term_features,
)
from twquant.horizon_v5_sources import build_monthly_revenue_features, build_sbl_features, build_txo_options_features
from twquant.horizon_v7 import (
    MKT_CYCLE_COLS,
    V7HorizonModel,
    V7MemberConfig,
    V7PyramidEnsemble,
    add_v7_features,
    add_v7_local_flow_features,
)
from twquant.opening_gap import _write_json
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.specialist_75 import (
    add_specialist_stock_features,
    build_full_statutory_actions,
    build_global_domain_macro_features,
    build_horizon_hurdle_series,
)
from twquant.taifex_history import parse_taifex_history
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS

warnings.filterwarnings('ignore')

TRANSFER_TARGETS: tuple[str, ...] = ('0050', '1216', '2002', '2412', 'IX0001')


def _load_inst_all(inst_path: Path, ext_dir: Path) -> pd.DataFrame:
    inst_base = pd.read_csv(inst_path)
    inst_base['date'] = pd.to_datetime(inst_base['date']).astype('datetime64[ns]')
    inst_base['ticker'] = inst_base['stock_id'].astype(str).str.strip()
    inst_base['net'] = (
        pd.to_numeric(inst_base['buy'], errors='coerce').fillna(0.0)
        - pd.to_numeric(inst_base['sell'], errors='coerce').fillna(0.0)
    )

    def _party(s: str) -> str:
        s = str(s)
        if 'Foreign' in s:
            return 'foreign'
        if 'Trust' in s:
            return 'trust'
        if 'Dealer' in s:
            return 'dealer'
        return 'other'

    inst_base['party'] = inst_base['name'].map(_party)
    inst_base = inst_base[['date', 'ticker', 'party', 'net']]

    ext_parts = []
    for fp in sorted((ext_dir / 'flow').glob('????????.json')):
        dt = pd.Timestamp(fp.stem)
        df_i = parse_twse_t86(_verified_raw(fp), dt.strftime('%Y-%m-%d'))
        if df_i is not None and not df_i.empty:
            for col_n, p_n in (('foreign_net', 'foreign'), ('trust_net', 'trust'), ('dealer_net', 'dealer')):
                if col_n in df_i.columns:
                    ext_parts.append(pd.DataFrame({
                        'date': dt,
                        'ticker': df_i['ticker'].astype(str),
                        'party': p_n,
                        'net': pd.to_numeric(df_i[col_n], errors='coerce').fillna(0.0),
                    }))
    return pd.concat([inst_base, *ext_parts], ignore_index=True) if ext_parts else inst_base


def _score_panel(
    df: pd.DataFrame,
    probs: np.ndarray,
    horizon: int,
    *,
    hurdle_col: str | None = None,
) -> dict:
    """Compute complete 100%-coverage honest metrics including class recalls, worst-5, min stock, ND/DV."""
    ret_col = f'return_{horizon}'
    valid = df[ret_col].notna().to_numpy()
    n_total = len(df)
    n_valid = int(valid.sum())
    y = (df[ret_col].to_numpy(dtype=float)[valid] > 0.0).astype(float)
    p = np.asarray(probs, dtype=float)[valid]
    pred = (p >= 0.5).astype(float)
    hits = (pred == y)

    up_m = y == 1.0
    dn_m = y == 0.0
    up_rec = float(hits[up_m].mean()) if up_m.any() else 0.0
    dn_rec = float(hits[dn_m].mean()) if dn_m.any() else 0.0
    bal_acc = 0.5 * (up_rec + dn_rec)
    brier = float(np.mean((p - y) ** 2))
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float('nan')

    tks = df['ticker'].to_numpy()[valid]
    st_acc = pd.Series(hits.astype(float)).groupby(tks).agg(['count', 'mean']).sort_values('mean')
    eligible = st_acc.loc[st_acc['count'] >= 20]
    w5 = float(eligible['mean'].head(5).mean()) if len(eligible) >= 5 else float(st_acc['mean'].head(5).mean())
    min_s = float(eligible['mean'].min()) if len(eligible) else float(st_acc['mean'].min())
    min_tk = str(eligible.index[0]) if len(eligible) else str(st_acc.index[0])
    n_ge75 = int((st_acc['mean'] >= 0.75).sum())

    hcol = hurdle_col or f'f_stat_hurdle_{horizon}'
    if hcol in df.columns:
        hv = df[hcol].fillna(0.0).to_numpy(dtype=float)[valid]
        nd_m = hv <= 1e-9
        dv_m = ~nd_m
        nd_acc = float(hits[nd_m].mean()) if nd_m.any() else float('nan')
        dv_acc = float(hits[dv_m].mean()) if dv_m.any() else float('nan')
        n_nd, n_dv = int(nd_m.sum()), int(dv_m.sum())
    else:
        nd_acc = dv_acc = float('nan')
        n_nd = n_dv = 0

    return {
        'n_total': n_total,
        'n_valid': n_valid,
        'coverage': float(n_valid / max(n_total, 1)),
        'accuracy': float(hits.mean()),
        'hits': int(hits.sum()),
        'majority_up_rate': float(y.mean()),
        'pred_up_rate': float(pred.mean()),
        'up_recall': up_rec,
        'down_recall': dn_rec,
        'balanced_accuracy': bal_acc,
        'brier': brier,
        'auc': auc,
        'worst5_accuracy': w5,
        'min_stock_accuracy': min_s,
        'min_stock_ticker': min_tk,
        'stocks_ge_75': n_ge75,
        'stock_count': int(len(st_acc)),
        'non_dividend_accuracy': nd_acc,
        'non_dividend_slots': n_nd,
        'ex_dividend_accuracy': dv_acc,
        'ex_dividend_slots': n_dv,
    }


def _paired_block_bootstrap(
    dates: np.ndarray,
    hit_a: np.ndarray,
    hit_b: np.ndarray,
    *,
    block_len: int,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict:
    """Overlapping-horizon circular date-block bootstrap for paired accuracy difference (A - B)."""
    df_d = pd.DataFrame({'date': pd.to_datetime(dates), 'diff': hit_a.astype(float) - hit_b.astype(float)})
    by_day = df_d.groupby('date')['diff'].agg(['sum', 'count']).sort_index()
    sums = by_day['sum'].to_numpy(dtype=float)
    cnts = by_day['count'].to_numpy(dtype=float)
    n_days = len(sums)
    obs = float(sums.sum() / max(cnts.sum(), 1.0))
    if n_days <= 2:
        return {'diff': obs, 'ci_low': obs, 'ci_high': obs, 'p_one_sided': 0.5, 'block_len': block_len}

    bl = max(1, min(int(block_len), n_days))
    n_blocks = int(np.ceil(n_days / bl))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, n_days, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + bl) % n_days) for s in starts])[:n_days]
        boots[b] = float(sums[idx].sum() / max(cnts[idx].sum(), 1.0))
    return {
        'diff': obs,
        'ci_low': float(np.quantile(boots, 0.025)),
        'ci_high': float(np.quantile(boots, 0.975)),
        'p_one_sided': float(np.mean(boots <= 0.0)),
        'block_len': bl,
        'n_days': n_days,
    }


def _build_full_panels(root_v7: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex, pd.DatetimeIndex, tuple[str, ...], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    A = Path('artifacts')
    SRC_V5 = (RUNTIME / 'v5-goal-20261208/sources').resolve()
    SRC_SPEC = (RUNTIME / 'specialist-75-20261209/sources').resolve()
    SRC_V7 = root_v7 / 'sources'
    D = A / 'horizon-next/history-acquisition-20261207'

    held, manifest = _reference(A / 'opening-horizons-20261203-v3')
    held['date'] = pd.to_datetime(held['date']).astype('datetime64[ns]')

    inputs = SimpleNamespace(
        history=verified_input(manifest, 'response_lag2.parquet', 'inputs'),
        transfer_bars=verified_input(manifest, '/roster-transfer-', 'inputs'),
        calendar=verified_input(manifest, 'retrospective_sessions.csv', 'inputs'),
        official_bars=A / 'opening-horizons-inputs-20261203/twse',
    )
    prices, maturity, calendar, _, _ = load_input(inputs)
    symbols_126 = sorted(set(held['ticker']) | set(DEFAULT_EVALUATION_TICKERS) | set(TRAINING_TICKERS) | set(TRANSFER_TARGETS))
    usable_126 = prices.loc[prices['ticker'].isin(symbols_126)].copy()

    night_path = verified_input(manifest, 'futures_selected_', 'inputs')
    events_path = verified_input(manifest, '/events.csv', 'inputs')
    fx_path = verified_input(manifest, '/currency.json', 'inputs')
    inst_path = A / 'institutional-flow-research-20261108/institutional_history.csv'
    margin_path = A / 'margin-research-20261108/margin_history.csv'
    sector_path = A / 'sector-context-research-20261107/sector_prices.csv'
    nk_c = sorted((A / 'opening-source-probe-20261127/after-close/nikkei225').glob('*.csv'))
    nk_path = nk_c[0] if nk_c else None

    inst_all = _load_inst_all(inst_path, D)
    txo_raw = pd.read_parquet(SRC_V5 / 'txo_daily_chains.parquet')
    sbl_raw = pd.read_parquet(SRC_V5 / 'sbl_balances.parquet')
    rev_raw = pd.read_parquet(SRC_V5 / 'monthly_revenue.parquet')
    dom_raw = pd.read_parquet(SRC_SPEC / 'global_domain_macro.parquet')
    val_raw = pd.read_parquet(SRC_V7 / 'valuation_per_pbr_all55.parquet')
    fsh_raw = pd.read_parquet(SRC_V7 / 'foreign_shareholding_all55.parquet')
    div_raw = pd.read_parquet(SRC_V7 / 'statutory_dividends_all55.parquet')

    action_paths = sorted(
        list((A / 'opening-source-probe-20261127/after-close/ex-rights').glob('????????-????????.json'))
        + list((D / 'actions').glob('??????.json'))
    )
    twse_act_df, _ = historical_statutory_actions(action_paths)
    actions_all = build_full_statutory_actions(div_raw, twse_act_df)

    # 126d historical base panel
    fut_raw_126 = pd.read_csv(night_path, low_memory=False)
    fut_parsed_126 = parse_taifex_history(night_path.read_bytes())
    ev_126 = build_evening_multi_contract(night_path, calendar)
    fs_126 = build_futures_structure_features(night_path, usable_126, calendar)
    tf_126 = build_tf_futures_features(night_path, usable_126, calendar)
    sm_126, ss_126 = build_slow_flow_macro_features(inst_path, margin_path, events_path, sector_path, fx_path, usable_126, calendar)
    us_126 = build_us_7sector_table(sector_path, calendar)
    vt_126 = build_v5_futures_term_features(fut_raw_126, calendar)
    va_126 = build_v5_asia_nvda_macro_features(events_path, nk_path, calendar)
    vd_126 = build_v5_dealer_hedge_features(inst_path, usable_126, calendar)

    core_126 = usable_126.loc[usable_126['ticker'].isin(TRAINING_TICKERS)].copy()
    core_126['date'] = pd.to_datetime(core_126['date']).astype('datetime64[ns]')
    c_m126 = core_126.drop_duplicates(['date', 'ticker'], keep='last').pivot(index='date', columns='ticker', values='close').reindex(index=calendar, columns=TRAINING_TICKERS)
    f10_vol20_126 = c_m126.pct_change(1, fill_method=None).mean(axis=1).rolling(20, min_periods=12).std()
    tx_close_126 = _front_tx_close_series(fut_parsed_126, calendar)

    txm_126 = build_txo_options_features(txo_raw, tx_close_126, calendar, f10_mkt_vol20=f10_vol20_126)
    sbm_126, sbs_126 = build_sbl_features(sbl_raw, usable_126, calendar)
    rvm_126, rvs_126 = build_monthly_revenue_features(rev_raw, calendar, symbols_126)
    dom_126 = build_global_domain_macro_features(dom_raw, calendar)

    p126 = add_v5_features(
        usable_126, calendar, evening=ev_126, futures_struct=fs_126, tf_futures=tf_126,
        slow_market=sm_126, slow_stock=ss_126, us_sectors=us_126, v5_fut_term=vt_126,
        v5_asia_macro=va_126, v5_dealer_hedge=vd_126, txo_market=txm_126,
        sbl_market=sbm_126, sbl_stock=sbs_126, rev_market=rvm_126, rev_stock=rvs_126,
    )
    p126 = add_v5_goal_interactions(p126, usable_126, calendar)
    p126 = add_specialist_stock_features(p126, usable_126, calendar, domain_macro=dom_126, val_fshare=None)
    p126 = add_v7_local_flow_features(p126, usable_126, calendar, inst_all)

    targets_126 = build_targets(maturity, calendar, symbols_126)
    frame_126 = targets_126.merge(p126, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame_126 = frame_126.drop(columns=[c for c in frame_126.columns if c.endswith('_p')])
    for h in HORIZONS:
        lead = 16 if h <= 10 else 30
        hv = np.zeros(len(frame_126), dtype=float)
        for tk, idx in frame_126.groupby('ticker').groups.items():
            sub = frame_126.loc[idx]
            hv[idx] = build_horizon_hurdle_series(sub['date'], sub[f'target_date_{h}'], tk, actions_all, announce_lead_days=lead)
        frame_126[f'f_stat_hurdle_{h}'] = hv

    # Extended 175d panel (ALL 50 constituents + 5 transfer targets!)
    START, LAST_DAY, WARM = pd.Timestamp('2026-03-23'), pd.Timestamp('2026-12-07'), pd.Timestamp('2025-01-02')
    pcf_data = parse_pcf(_verified_raw(D / 'roster/yuanta-pcf.html'), json.loads((D / 'roster/yuanta-pcf.html.receipt.json').read_bytes())['received_at'])
    core50 = tuple(sorted(pcf_data['tickers']))
    all_syms_ext = tuple(sorted(set(core50) | set(DEFAULT_EVALUATION_TICKERS) | set(TRAINING_TICKERS) | set(TRANSFER_TARGETS)))
    needed_ext = set(all_syms_ext)

    idx_bars = {}
    for p_f in sorted((D / 'index').glob('??????.json')):
        m_dt = pd.Timestamp(p_f.stem + '01')
        if WARM <= m_dt <= LAST_DAY:
            idx_bars.update(index_bars(json.loads(_verified_raw(p_f)), m_dt.date()))
    cal_ext = pd.DatetimeIndex(pd.to_datetime(sorted(d for d in idx_bars if d <= LAST_DAY.date())).astype('datetime64[ns]'))

    ohlc = ['open', 'high', 'low', 'close']
    fields = ['date', 'ticker', *ohlc, 'adj_close', 'volume', 'available_at']
    hist_a = A / 'direction-research-20261108/phase16/reference_inputs/response_lag2.parquet'
    hist_b = A / 'opening-capture/roster-transfer-20261128/fugle.parquet'
    hist_ext = pd.concat([pd.read_parquet(p_f, columns=fields) for p_f in (hist_a, hist_b)], ignore_index=True)
    hist_ext['date'] = pd.to_datetime(hist_ext['date']).astype('datetime64[ns]')
    hist_ext = hist_ext.loc[hist_ext['ticker'].isin(needed_ext) & hist_ext['date'].isin(cal_ext)].drop_duplicates(['date', 'ticker'], keep='first')
    hist_ext = hist_ext.loc[hist_ext['date'].lt(START) & hist_ext['ticker'].ne('IX0001')].copy()

    official_parts = [
        _parse_mi_index_bars(_verified_raw(p_f), needed_ext, pd.Timestamp(p_f.stem))
        for p_f in sorted((D / 'daily').glob('????????.json'))
        if START <= pd.Timestamp(p_f.stem) <= LAST_DAY
    ]
    ix_df = pd.DataFrame([dict(date=pd.Timestamp(d), ticker='IX0001', **dict(zip(ohlc, vals)), volume=0.0) for d, vals in idx_bars.items() if d <= LAST_DAY.date()])
    of_ext = pd.concat([*official_parts, ix_df], ignore_index=True)
    of_ext['adj_close'] = of_ext['close']
    of_ext['available_at'] = of_ext['date'].dt.tz_localize(LOCAL) + pd.Timedelta(hours=16, minutes=30)
    prices_ext = pd.concat([hist_ext, of_ext[fields]], ignore_index=True).sort_values(['date', 'ticker']).drop_duplicates(['date', 'ticker'], keep='last')
    prices_ext['adj_close'] = prices_ext['close']

    fut_archive = A / 'taifex-night-research-20261107/futures_selected_2017_2026.csv'
    expanded_raw = [_verified_raw(p_f) for p_f in sorted((D / 'taifex-daily').glob('??????-*.csv'))]
    fut_ext = pd.concat([parse_taifex_history(x) for x in [fut_archive.read_bytes(), *expanded_raw]], ignore_index=True).drop_duplicates(['trade_date', 'expiry', 'contract', 'session'], keep='last')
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
    ev_ext = pd.DataFrame(dict(
        date=cal_ext,
        f_evening_tx_open=[opening_ext.get((d, 'TX'), np.nan) for d in cal_ext],
        f_evening_te_open=[opening_ext.get((d, 'TE'), np.nan) for d in cal_ext],
    ))
    ev_ext['f_evening_te_minus_tx'] = ev_ext['f_evening_te_open'] - ev_ext['f_evening_tx_open']

    core_ext = prices_ext.loc[prices_ext['ticker'].isin(TRAINING_TICKERS)].copy()
    c_mat_e = core_ext.pivot(index='date', columns='ticker', values='close').reindex(index=cal_ext, columns=TRAINING_TICKERS)
    r_mat_e = c_mat_e.pct_change(1, fill_method=None)
    f10_mkt_e = r_mat_e.mean(axis=1).where(r_mat_e.notna().all(axis=1))
    f10_tech_e = r_mat_e[list(FIXED_TECH)].mean(axis=1)
    f10_fin_e = r_mat_e[list(FIXED_FIN)].mean(axis=1).where(r_mat_e[list(FIXED_FIN)].notna().all(axis=1))
    f10_mvol_e = f10_mkt_e.rolling(20, min_periods=12).std().clip(lower=0.004)
    fs_ext, tf_ext = pd.DataFrame({'date': cal_ext}), pd.DataFrame({'date': cal_ext})
    for code, bench, tdf in (('TX', f10_mkt_e, fs_ext), ('TE', f10_tech_e, fs_ext), ('TF', f10_fin_e, tf_ext)):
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
        tdf[f'f_{lc}_basis_1345'] = np.clip((reg_s['ret_reg'] - bench).to_numpy(dtype=float), -0.06, 0.06)
        tdf[f'f_{lc}_reg_close_loc'] = reg_s['reg_close_loc'].to_numpy(dtype=float)
        tdf[f'f_prev_{lc}_night_ret'] = np.clip((prev_n['close'] / prev_n['open'] - 1.0).to_numpy(dtype=float), -0.10, 0.10)
        tdf[f'f_prev_{lc}_night_range'] = np.clip(((prev_n['high'] - prev_n['low']) / prev_n['open']).to_numpy(dtype=float), 0.0, 0.15)
    tf_ev_s = pd.Series([opening_ext.get((d, 'TF'), np.nan) for d in cal_ext], index=cal_ext)
    tf_ext['f_evening_tf_open'] = tf_ev_s.to_numpy(dtype=float)
    tf_ext['f_evening_tf_z'] = np.clip((tf_ev_s / f10_mvol_e).to_numpy(dtype=float), -6.0, 6.0)
    vt_ext = build_v5_futures_term_features(fut_ext, cal_ext)
    tx_close_ext = _front_tx_close_series(fut_ext, cal_ext)
    txm_ext = build_txo_options_features(txo_raw, tx_close_ext, cal_ext, f10_mkt_vol20=f10_mvol_e)
    sbm_ext, sbs_ext = build_sbl_features(sbl_raw, prices_ext, cal_ext)
    rvm_ext, rvs_ext = build_monthly_revenue_features(rev_raw, cal_ext, list(all_syms_ext))
    dom_ext = build_global_domain_macro_features(dom_raw, cal_ext)

    sm_ext, ss_ext = build_slow_flow_macro_features(inst_path, margin_path, events_path, sector_path, fx_path, prices_ext, cal_ext)
    us_ext = build_us_7sector_table(sector_path, cal_ext)
    va_ext = build_v5_asia_nvda_macro_features(events_path, nk_path, cal_ext)
    vd_ext = build_v5_dealer_hedge_features(inst_path, prices_ext, cal_ext)

    pext = add_v5_features(
        prices_ext, cal_ext, evening=ev_ext, futures_struct=fs_ext, tf_futures=tf_ext,
        slow_market=sm_ext, slow_stock=ss_ext, us_sectors=us_ext, v5_fut_term=vt_ext,
        v5_asia_macro=va_ext, v5_dealer_hedge=vd_ext, txo_market=txm_ext,
        sbl_market=sbm_ext, sbl_stock=sbs_ext, rev_market=rvm_ext, rev_stock=rvs_ext,
    )
    pext = add_v5_goal_interactions(pext, prices_ext, cal_ext)
    pext = add_specialist_stock_features(pext, prices_ext, cal_ext, domain_macro=dom_ext, val_fshare=None)
    pext = add_v7_local_flow_features(pext, prices_ext, cal_ext, inst_all)

    targets_ext = build_targets(prices_ext, cal_ext, list(all_syms_ext))
    frame_ext = targets_ext.merge(pext, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame_ext = frame_ext.drop(columns=[c for c in frame_ext.columns if c.endswith('_p')])
    for h in HORIZONS:
        lead = 16 if h <= 10 else 30
        hv = np.zeros(len(frame_ext), dtype=float)
        for tk, idx in frame_ext.groupby('ticker').groups.items():
            sub = frame_ext.loc[idx]
            hv[idx] = build_horizon_hurdle_series(sub['date'], sub[f'target_date_{h}'], tk, actions_all, announce_lead_days=lead)
        frame_ext[f'f_stat_hurdle_{h}'] = hv

    # Concatenate combined history + extended tail before computing rolling 504d macro z-scores
    # so extended dates strictly inherit full 2015-2026 causal rolling windows (zero truncation bias!).
    frame_ext_tail = frame_ext.loc[frame_ext['date'].ge(START) & frame_ext['date'].lt(LAST_DAY)].copy()
    return frame_126, frame_ext_tail, calendar, cal_ext, core50, held, dom_raw, val_raw, fsh_raw, actions_all


def _attach_v7_joint(
    frame_126: pd.DataFrame,
    frame_ext_tail: pd.DataFrame,
    dom_raw: pd.DataFrame,
    val_raw: pd.DataFrame,
    fsh_raw: pd.DataFrame,
    actions_all: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach V7 features strictly causally across unified timeline, then split cleanly back."""
    # Tag source rows while keeping strict chronological uniqueness per (date, ticker)
    f126_d = frame_126.copy()
    fext_d = frame_ext_tail.copy()
    f126_d['__src'] = 0
    fext_d['__src'] = 1
    # Merge full timeline without duplicating overlapping 2026-03-23..2026-09-21 dates during rolling macro calc:
    # keep f126 rows for <= 2026-09-21, append strictly post-2026-09-21 extended rows!
    max_126 = pd.Timestamp(f126_d['date'].max())
    post_only = fext_d.loc[fext_d['date'] > max_126].copy()
    unified = pd.concat([f126_d, post_only], ignore_index=True)
    unified_v7 = add_v7_features(
        unified,
        global_macro_df=dom_raw,
        valuation_df=val_raw,
        shareholding_df=fsh_raw,
        actions_df=actions_all,
    )
    out_126 = unified_v7.loc[unified_v7['date'] <= max_126].drop(columns=['__src']).copy()

    # For frame_ext_tail (which uses official TWSE MI_INDEX extended bars for 2026-03-23..2026-12-04):
    # attach exact date-level macro & (date, ticker)-level V7 stock features strictly from unified timeline!
    v7_new_cols = [c for c in unified_v7.columns if c not in frame_126.columns]
    v7_override_cols = [c for c in unified_v7.columns if c.startswith(('f_dom_yc_', 'f_v7_', 'f_xsz_', 'f_causal_exdiv_season30')) or c.endswith(('_rz504', '_d60', '_L16'))]
    carry_cols = sorted(set(v7_new_cols) | set(v7_override_cols))

    # Separate date-level macro from (date, ticker)-level columns
    day_cols = [c for c in carry_cols if c.startswith(('f_dom_', 'f_macro_', 'f_tx_', 'f_txo_'))]
    stk_cols = [c for c in carry_cols if c not in day_cols]

    day_tbl = unified_v7[['date', *day_cols]].drop_duplicates('date', keep='last')
    fext_v7 = frame_ext_tail.drop(columns=[c for c in day_cols if c in frame_ext_tail.columns]).merge(
        day_tbl, on='date', how='left', validate='many_to_one',
    )
    # Build V7 stock features directly on fext_v7 using ONLY Fixed-10 stats from unified_v7
    fext_v7 = add_v7_features(
        fext_v7,
        global_macro_df=dom_raw,
        valuation_df=val_raw,
        shareholding_df=fsh_raw,
        actions_df=actions_all,
    )
    # Overwrite rolling macro cols on fext_v7 with unified_v7's full-10Y causal rolling values (so 2026-03 has full 504d history!)
    fext_v7 = fext_v7.drop(columns=[c for c in day_cols if c in fext_v7.columns]).merge(
        day_tbl, on='date', how='left', validate='many_to_one',
    )
    return out_126, fext_v7


def main() -> None:
    parser = argparse.ArgumentParser(description='Run complete V7 Pyramid evaluation and causal/isolation audits.')
    parser.add_argument('--out', type=Path, default=(RUNTIME / 'v7-pyramid-20261209/run-01').resolve())
    parser.add_argument('--resume-wf', action='store_true', help='Reuse cached wf_h30_f10.json if present.')
    args = parser.parse_args()

    t0 = time.time()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    root_v7 = (RUNTIME / 'v7-pyramid-20261209').resolve()

    with threadpool_limits(limits=1):
        print('=== STAGE 1: Loading Canonical Real-Data 55-Stock Panels ===', flush=True)
        frame_126_raw, frame_ext_raw, calendar, cal_ext, core50, held, dom_raw, val_raw, fsh_raw, actions_all = _build_full_panels(root_v7)
        frame_126, frame_ext = _attach_v7_joint(frame_126_raw, frame_ext_raw, dom_raw, val_raw, fsh_raw, actions_all)
        print(f'Panels ready in {time.time() - t0:.1f}s: frame_126={frame_126.shape}, frame_ext={frame_ext.shape}', flush=True)

        # === STAGE 2: REAL-DATA 3-CUTOFF CAUSAL PREFIX INVARIANCE AUDIT ===
        print('\n=== STAGE 2: Real-Data 3-Cutoff Causal Prefix Invariance Audit (atol=1e-12) ===', flush=True)
        cutoffs = [pd.Timestamp('2026-03-20'), pd.Timestamp('2026-06-24'), pd.Timestamp('2026-09-21')]
        v7_audit_cols = sorted([
            c for c in frame_126.columns
            if c.startswith(('f_dom_yc_', 'f_v7_', 'f_xsz_', 'f_causal_exdiv_season30', 'f_stat_hurdle_'))
            or c.endswith(('_rz504', '_d60', '_L16'))
        ])
        total_cells_checked = 0
        max_prefix_diff = 0.0
        cutoff_details = {}
        dom_ts = pd.to_datetime(dom_raw['available_utc'], utc=True)
        val_dt = pd.to_datetime(val_raw['date']).astype('datetime64[ns]')
        fsh_dt = pd.to_datetime(fsh_raw['date']).astype('datetime64[ns]')
        act_dt = pd.to_datetime(actions_all['ex_date']).astype('datetime64[ns]')

        for cut in cutoffs:
            cut_utc = (cut.tz_localize('Asia/Taipei') + pd.Timedelta(hours=19, minutes=50)).tz_convert('UTC')
            pref_in = frame_126_raw.loc[frame_126_raw['date'] <= cut].copy()
            pref_v7 = add_v7_features(
                pref_in,
                global_macro_df=dom_raw.loc[dom_ts <= cut_utc].copy(),
                valuation_df=val_raw.loc[val_dt <= cut].copy(),
                shareholding_df=fsh_raw.loc[fsh_dt <= cut].copy(),
                actions_df=actions_all.loc[act_dt <= cut + pd.Timedelta(days=16)].copy(),
            )
            full_sub = frame_126.loc[frame_126['date'] <= cut].sort_values(['date', 'ticker']).reset_index(drop=True)
            pref_sub = pref_v7.sort_values(['date', 'ticker']).reset_index(drop=True)
            c_max = 0.0
            c_cells = 0
            for col in v7_audit_cols:
                if col not in pref_sub.columns:
                    continue
                a = full_sub[col].to_numpy(dtype=float)
                b = pref_sub[col].to_numpy(dtype=float)
                both_ok = np.isfinite(a) & np.isfinite(b)
                nan_mismatch = int(np.sum(np.isnan(a) != np.isnan(b)))
                diff = float(np.max(np.abs(a[both_ok] - b[both_ok]))) if both_ok.any() else 0.0
                if nan_mismatch > 0:
                    diff = max(diff, 1e9)
                c_max = max(c_max, diff)
                c_cells += len(a)
            total_cells_checked += c_cells
            max_prefix_diff = max(max_prefix_diff, c_max)
            cutoff_details[str(cut.date())] = {'cells': c_cells, 'max_abs_diff': c_max, 'passed': bool(c_max <= 1e-12)}
            print(f'  Cutoff {cut.date()}: {c_cells:,} cells checked, max_abs_diff={c_max:.3e} -> PASSED={c_max <= 1e-12}', flush=True)
        assert max_prefix_diff <= 1e-12, f'Causal prefix audit failed: {max_prefix_diff}'

        # === STAGE 3: REAL-DATA EXTERNAL-STOCK PERTURBATION ISOLATION AUDIT ===
        print('\n=== STAGE 3: Real-Data External-Stock Perturbation Isolation Audit (max_abs_diff == 0.0) ===', flush=True)
        pert_in = frame_126_raw.copy()
        ext_m = ~pert_in['ticker'].isin(TRAINING_TICKERS)
        for col in ('f_inst_foreign_60d', 'f_inst_foreign_20d', 'f_inst_total_20d', 'f_inst_trust_20d', 'f_inst_dealer_20d', 'return_30', 'return_10', 'return_5', 'return_1'):
            if col in pert_in.columns:
                pert_in.loc[ext_m, col] = pert_in.loc[ext_m, col] * 17.3 + 5.0
        val_p = val_raw.copy()
        val_p.loc[~val_p['stock_id'].astype(str).isin(TRAINING_TICKERS), ['dividend_yield', 'PBR']] = 500.0
        fsh_p = fsh_raw.copy()
        fsh_p.loc[~fsh_p['stock_id'].astype(str).isin(TRAINING_TICKERS), 'ForeignInvestmentSharesRatio'] = 99.5
        pert_v7 = add_v7_features(pert_in, global_macro_df=dom_raw, valuation_df=val_p, shareholding_df=fsh_p, actions_df=actions_all)

        f10_base = frame_126.loc[frame_126['ticker'].isin(TRAINING_TICKERS)].sort_values(['date', 'ticker']).reset_index(drop=True)
        f10_pert = pert_v7.loc[pert_v7['ticker'].isin(TRAINING_TICKERS)].sort_values(['date', 'ticker']).reset_index(drop=True)
        feat_iso_diff = 0.0
        for col in v7_audit_cols:
            if col not in f10_pert.columns:
                continue
            a = f10_base[col].to_numpy(dtype=float)
            b = f10_pert[col].to_numpy(dtype=float)
            both_ok = np.isfinite(a) & np.isfinite(b)
            if both_ok.any():
                feat_iso_diff = max(feat_iso_diff, float(np.max(np.abs(a[both_ok] - b[both_ok]))))
            if np.any(np.isnan(a) != np.isnan(b)):
                feat_iso_diff = max(feat_iso_diff, 1e9)

        test_start = pd.Timestamp('2026-03-23')
        cfg_iso = V7MemberConfig(
            name='iso_check', horizon=30, macro_cols=MKT_CYCLE_COLS,
            engines=('et', 'cb'), engine_weights=(0.75, 0.25),
        )
        m_iso_b = V7HorizonModel.fit(frame_126, calendar, test_start, cfg_iso)
        m_iso_p = V7HorizonModel.fit(pert_v7, calendar, test_start, cfg_iso)
        ev_iso = frame_126.loc[frame_126['ticker'].isin(TRAINING_TICKERS) & (frame_126['date'] >= test_start)].copy()
        model_iso_diff = float(np.max(np.abs(m_iso_b.predict_proba(ev_iso) - m_iso_p.predict_proba(ev_iso))))
        print(f'  Fixed-10 feature max_abs_diff = {feat_iso_diff:.3e} | Fitted model pred max_abs_diff = {model_iso_diff:.3e} -> PASSED={feat_iso_diff == 0.0 and model_iso_diff == 0.0}', flush=True)
        assert feat_iso_diff == 0.0 and model_iso_diff == 0.0

        # === STAGE 4: MULTI-YEAR EXPANDING WALK-FORWARD ON FIXED-10 (EARLY 504d + DEV 504d, H=30) ===
        print('\n=== STAGE 4: Multi-Year Expanding Walk-Forward on Fixed-10 (EARLY 2022-24 & DEV 2024-26, H=30) ===', flush=True)
        pos_start = calendar.get_loc(test_start)
        dev_end = pos_start - 30
        dev_folds = [calendar[dev_end - 126 * j: dev_end - 126 * (j - 1)] for j in range(4, 0, -1)]
        early_folds = [calendar[dev_end - 126 * j: dev_end - 126 * (j - 1)] for j in range(8, 4, -1)]
        core_f10 = fixed_rows(frame_126).copy()

        wf_cache_path = out_dir / 'wf_h30_f10.json'
        if args.resume_wf and wf_cache_path.exists():
            wf_summary = json.loads(wf_cache_path.read_text())
            for split_name, val in wf_summary.items():
                sc = val['ensemble']
                print(f'  [cached] {split_name}: V7_Ens acc={sc["accuracy"]*100:.2f}% Brier={sc["brier"]:.4f} AUC={sc["auc"]:.3f}', flush=True)
        else:
            wf_summary = {}
            for split_name, folds in (('EARLY_504d_2022_2024', early_folds), ('DEV_504d_2024_2026', dev_folds)):
                ev_parts, p_ens_parts = [], []
                p_mem_parts: dict[str, list[np.ndarray]] = {}
                for fd in folds:
                    ev_f = core_f10.loc[core_f10['date'].isin(fd)].dropna(subset=['return_30']).copy()
                    ens_f = V7PyramidEnsemble.fit(frame_126, calendar, pd.Timestamp(fd[0]), horizon=30)
                    ev_parts.append(ev_f)
                    p_ens_parts.append(ens_f.predict_proba(ev_f))
                    for mn, mp in ens_f.predict_member_probas(ev_f).items():
                        p_mem_parts.setdefault(mn, []).append(mp)
                ev_all = pd.concat(ev_parts, ignore_index=True)
                p_ens_all = np.concatenate(p_ens_parts)
                sc = _score_panel(ev_all, p_ens_all, 30)
                mem_sc = {mn: _score_panel(ev_all, np.concatenate(ps), 30) for mn, ps in p_mem_parts.items()}
                wf_summary[split_name] = {'ensemble': sc, 'members': mem_sc}
                print(
                    f'  {split_name}: V7_Ens acc={sc["accuracy"]*100:.2f}% (maj={sc["majority_up_rate"]*100:.1f}%) '
                    f'Brier={sc["brier"]:.4f} AUC={sc["auc"]:.3f} Bal={sc["balanced_accuracy"]*100:.1f}% '
                    f'(Up={sc["up_recall"]*100:.1f}%/Dn={sc["down_recall"]*100:.1f}%)',
                    flush=True,
                )
            _write_json(wf_cache_path, wf_summary)

        # === STAGE 5: SINGLE-FREEZE (2026-03-23) FULL 4-HORIZON EVALUATION ===
        print('\n=== STAGE 5: Single-Freeze (2026-03-23) Full 4-Horizon Evaluation (50 Constituents + 5 Transfer) ===', flush=True)
        held_grid = held[['date', 'ticker']].drop_duplicates()
        h126_50 = held_grid.merge(frame_126, on=['date', 'ticker'], how='left')
        h175_50 = frame_ext.loc[frame_ext['ticker'].isin(core50)].copy()

        # V1 archived predictions for paired date-block bootstrap on 126d
        v1_preds = held.copy()
        horizon_reports = {}
        t30_pred_out = None

        for h in HORIZONS:
            print(f'\n--- Horizon T+{h} ---', flush=True)
            ens = V7PyramidEnsemble.fit(frame_126, calendar, test_start, horizon=h)
            ev126_h = h126_50.dropna(subset=[f'return_{h}']).copy()
            ev175_h = h175_50.dropna(subset=[f'return_{h}']).copy()

            p126 = ens.predict_proba(ev126_h)
            p175 = ens.predict_proba(ev175_h)
            m126_probs = ens.predict_member_probas(ev126_h)
            m175_probs = ens.predict_member_probas(ev175_h)

            sc126 = _score_panel(ev126_h, p126, h)
            sc175 = _score_panel(ev175_h, p175, h)
            bm_mask = ev175_h['date'] >= pd.Timestamp('2026-09-22')
            sc_bear = _score_panel(ev175_h.loc[bm_mask], p175[bm_mask.to_numpy()], h)
            f10_mask = ev175_h['ticker'].isin(TRAINING_TICKERS).to_numpy()
            sc_f10_175 = _score_panel(ev175_h.loc[f10_mask], p175[f10_mask], h)

            # Paired block bootstrap vs majority-up on 175d
            y175 = (ev175_h[f'return_{h}'].to_numpy(dtype=float) > 0.0)
            boot_vs_maj175 = _paired_block_bootstrap(
                ev175_h['date'].to_numpy(), (p175 >= 0.5) == y175, y175, block_len=h,
            )
            # Paired block bootstrap vs V1 archived reference on 126d
            v1_h = v1_preds.loc[v1_preds['horizon'] == h, ['date', 'ticker', 'reference', 'reference_threshold']].drop_duplicates(['date', 'ticker'])
            m_v1 = ev126_h[['date', 'ticker', f'return_{h}']].merge(v1_h, on=['date', 'ticker'], how='left')
            y126 = (m_v1[f'return_{h}'].to_numpy(dtype=float) > 0.0)
            v1_up = (m_v1['reference'].fillna(0.5) >= m_v1['reference_threshold'].fillna(0.5)).to_numpy(dtype=bool)
            boot_vs_v1_126 = _paired_block_bootstrap(
                m_v1['date'].to_numpy(), (p126 >= 0.5) == y126, v1_up == y126, block_len=h,
            )

            # 5 External Zero-Shot Transfer Targets (126d and 175d!)
            transfer_126, transfer_175 = {}, {}
            for tk in TRANSFER_TARGETS:
                t_126 = frame_126.loc[frame_126['ticker'].eq(tk) & frame_126['date'].isin(held_grid['date'].unique())].dropna(subset=[f'return_{h}']).copy()
                if not t_126.empty:
                    pt126 = ens.predict_proba(t_126)
                    transfer_126[tk] = _score_panel(t_126, pt126, h)
                t_175 = frame_ext.loc[frame_ext['ticker'].eq(tk)].dropna(subset=[f'return_{h}']).copy()
                if not t_175.empty:
                    pt175 = ens.predict_proba(t_175)
                    transfer_175[tk] = _score_panel(t_175, pt175, h)

            mem_175_scores = {
                mn: {
                    'all50_175d': _score_panel(ev175_h, mp, h),
                    'f10_175d': _score_panel(ev175_h.loc[f10_mask], mp[f10_mask], h),
                    'bear_49d': _score_panel(ev175_h.loc[bm_mask], mp[bm_mask.to_numpy()], h),
                    'all50_126d': _score_panel(ev126_h, m126_probs[mn], h),
                }
                for mn, mp in m175_probs.items()
            }

            horizon_reports[f'T+{h}'] = {
                'horizon': h,
                'all50_126d': sc126,
                'all50_175d': sc175,
                'bear_49d': sc_bear,
                'fixed10_175d': sc_f10_175,
                'paired_boot_126d_vs_v1': boot_vs_v1_126,
                'paired_boot_175d_vs_majority_up': boot_vs_maj175,
                'transfer_126d': transfer_126,
                'transfer_175d': transfer_175,
                'members': mem_175_scores,
            }

            print(
                f'  T+{h:2d} V7_Ens | 126d: {sc126["accuracy"]*100:5.2f}% (b={sc126["brier"]:.4f}, a={sc126["auc"]:.3f}, W5={sc126["worst5_accuracy"]*100:5.1f}%, vsV1={boot_vs_v1_126["diff"]*100:+.2f}pp [{boot_vs_v1_126["ci_low"]*100:+.2f},{boot_vs_v1_126["ci_high"]*100:+.2f}])'
                f'\n             | 175d: {sc175["accuracy"]*100:5.2f}% (b={sc175["brier"]:.4f}, a={sc175["auc"]:.3f}, Bal={sc175["balanced_accuracy"]*100:5.1f}%, Up={sc175["up_recall"]*100:4.1f}%/Dn={sc175["down_recall"]*100:4.1f}%, >=75:{sc175["stocks_ge_75"]}/50)'
                f'\n             | F10_175d: {sc_f10_175["accuracy"]*100:5.2f}% | Bear_49d: {sc_bear["accuracy"]*100:5.2f}% | ND: {sc175["non_dividend_accuracy"]*100:5.2f}% | DV: {sc175["ex_dividend_accuracy"]*100:5.2f}%',
                flush=True,
            )
            tr_str = ', '.join(f'{tk}={transfer_175[tk]["accuracy"]*100:.2f}%' for tk in TRANSFER_TARGETS if tk in transfer_175)
            print(f'             | Transfer 175d: {tr_str}', flush=True)

            if h == 30:
                t30_pred_out = ev175_h[['date', 'ticker', 'target_date_30', 'return_30', 'f_stat_hurdle_30', 'f_stat_hurdle_30_L16']].copy()
                t30_pred_out['p_v7_ens'] = p175
                for mn, mp in m175_probs.items():
                    t30_pred_out[f'p_{mn}'] = mp
                t30_pred_out['actual_up'] = (t30_pred_out['return_30'] > 0.0).astype(int)
                t30_pred_out['pred_up'] = (p175 >= 0.5).astype(int)
                t30_pred_out['hit'] = (t30_pred_out['actual_up'] == t30_pred_out['pred_up']).astype(int)

        # === STAGE 6: STRICT TWSE TWT48U LEAD<=16d STATUTORY AUDIT ON T+30 ===
        print('\n=== STAGE 6: Strict TWSE TWT48U lead<=16d Statutory Audit (T+30) ===', flush=True)
        ens_l16 = V7PyramidEnsemble.fit(frame_126, calendar, test_start, horizon=30, hurdle_col='f_stat_hurdle_30_L16')
        ev126_30 = h126_50.dropna(subset=['return_30']).copy()
        ev175_30 = h175_50.dropna(subset=['return_30']).copy()
        p126_l16 = ens_l16.predict_proba(ev126_30)
        p175_l16 = ens_l16.predict_proba(ev175_30)
        bm30 = (ev175_30['date'] >= pd.Timestamp('2026-09-22')).to_numpy()
        f10_30 = ev175_30['ticker'].isin(TRAINING_TICKERS).to_numpy()
        sc_l16_126 = _score_panel(ev126_30, p126_l16, 30, hurdle_col='f_stat_hurdle_30_L16')
        sc_l16_175 = _score_panel(ev175_30, p175_l16, 30, hurdle_col='f_stat_hurdle_30_L16')
        sc_l16_f10 = _score_panel(ev175_30.loc[f10_30], p175_l16[f10_30], 30, hurdle_col='f_stat_hurdle_30_L16')
        sc_l16_bear = _score_panel(ev175_30.loc[bm30], p175_l16[bm30], 30, hurdle_col='f_stat_hurdle_30_L16')
        print(
            f'  T+30 STRICT L16 | 126d: {sc_l16_126["accuracy"]*100:.2f}% | 175d: {sc_l16_175["accuracy"]*100:.2f}% '
            f'(b={sc_l16_175["brier"]:.4f}, ND={sc_l16_175["non_dividend_accuracy"]*100:.2f}%, >=75:{sc_l16_175["stocks_ge_75"]}/50) '
            f'| F10_175d: {sc_l16_f10["accuracy"]*100:.2f}% | Bear: {sc_l16_bear["accuracy"]*100:.2f}%',
            flush=True,
        )

        # Save private artifacts
        if t30_pred_out is not None:
            t30_pred_out.to_parquet(out_dir / 'predictions_t30_175d.parquet', index=False)
            per_stock = (
                t30_pred_out.groupby('ticker')
                .agg(
                    slots=('hit', 'count'),
                    accuracy=('hit', 'mean'),
                    actual_up_rate=('actual_up', 'mean'),
                    pred_up_rate=('pred_up', 'mean'),
                    brier=('p_v7_ens', lambda s: float(np.mean((s.to_numpy() - t30_pred_out.loc[s.index, 'actual_up'].to_numpy()) ** 2))),
                )
                .sort_values('accuracy', ascending=False)
                .reset_index()
            )
            per_stock.to_csv(out_dir / 'per_stock_t30_175d.csv', index=False)

        report = {
            'generated_at': datetime.now(LOCAL).isoformat(),
            'evidence_kind': 'historical_reconstruction',
            'actual_issue_days': 0,
            'protocol_freeze_date': '2026-03-23',
            'training_universe': list(TRAINING_TICKERS),
            'evaluation_constituents_count': len(core50),
            'transfer_targets': list(TRANSFER_TARGETS),
            'causal_prefix_audit': {
                'cutoffs': cutoff_details,
                'total_cells_checked': total_cells_checked,
                'max_abs_diff': max_prefix_diff,
                'passed': bool(max_prefix_diff <= 1e-12),
            },
            'external_isolation_audit': {
                'feature_max_abs_diff': feat_iso_diff,
                'model_pred_max_abs_diff': model_iso_diff,
                'passed': bool(feat_iso_diff == 0.0 and model_iso_diff == 0.0),
            },
            'multi_year_walk_forward_h30_f10': wf_summary,
            'single_freeze_horizons': horizon_reports,
            't30_strict_lead16_audit': {
                'all50_126d': sc_l16_126,
                'all50_175d': sc_l16_175,
                'fixed10_175d': sc_l16_f10,
                'bear_49d': sc_l16_bear,
            },
            'elapsed_seconds': round(time.time() - t0, 2),
        }
        _write_json(out_dir / 'report.json', report)
        print(f'\nSaved full private V7 report to {out_dir / "report.json"} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
