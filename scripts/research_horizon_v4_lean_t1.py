"""Focused Lean-B T+1 architecture check (TX/TE/TF + pure cross-sectional, zero slow-macro dilution).

Tests the single causal hypothesis that S1-S8's T+1 gap vs V3 (61.8% vs 63.4%)
was caused by slow-macro/regime feature dilution, and compares Lean-B Linear,
CatBoost, LightGBM, Residual-MLP, and a Fixed-10 dev-fitted BIN meta-ensemble
on the exact same 126-day holdout, 29-day bearish extension, and 19-day 19:50 ticks.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from scripts.freeze_horizon_weight_paper import verified_input
from scripts.research_horizon_structural import (
    _extract_1950_multi_contract_ticks,
    _score_df,
    build_evening_multi_contract,
)
from scripts.research_opening_horizons import load_input
from scripts.research_opening_roster_replay import grids, review
from twquant.direction_audit import load_membership_snapshot
from twquant.horizon_next.operations import RUNTIME
from twquant.horizon_next.research import _reference
from twquant.horizon_next.validation import KEYS, grid
from twquant.horizon_structural import (
    EVENING_MARKET_COLS,
    MARKET_BASE_COLS,
    STOCK_CROSS_SECTIONAL_COLS,
    apply_log_odds_pool,
    bin_log_odds_pool,
    horizon_vol_scale,
)
from twquant.horizon_structural_combo import (
    FUTURES_STRUCT_COLS,
    build_futures_structure_features,
    build_slow_flow_macro_features,
)
import twquant.horizon_v4_lab as v4
from twquant.horizon_v4_lab import (
    TF_FUTURES_COLS,
    V4StrategyConfig,
    add_v4_features,
    build_statutory_hurdle_map,
    build_tf_futures_features,
    build_us_7sector_table,
    fit_v4_suite,
    historical_statutory_actions,
    predict_v4_suite,
)
from twquant.opening_gap import _write_json
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


def main():
    t0 = time.time()
    out = (RUNTIME / 'v4-lean-t1-20261208').resolve()
    if out.exists():
        raise ValueError(f'Output dir already exists: {out}')

    baseline = Path('artifacts/opening-horizons-20261203-v3')
    held, manifest = _reference(baseline)
    inputs = SimpleNamespace(
        history=verified_input(manifest, 'response_lag2.parquet', 'inputs'),
        transfer_bars=verified_input(manifest, '/roster-transfer-', 'inputs'),
        calendar=verified_input(manifest, 'retrospective_sessions.csv', 'inputs'),
        official_bars=Path('artifacts/opening-horizons-inputs-20261203/twse'),
    )
    night_path = verified_input(manifest, 'futures_selected_', 'inputs')
    events_path = verified_input(manifest, '/events.csv', 'inputs')
    fx_path = verified_input(manifest, '/currency.json', 'inputs')
    roster_path = verified_input(manifest, '/membership.json', 'inputs')
    review_paths = [verified_input(manifest, f'/{n}.json', 'inputs') for n in ('424', '450')]

    prices, maturity, calendar, _, _ = load_input(inputs)
    roster = load_membership_snapshot(roster_path)
    changes = [review(p) for p in review_paths]
    later_days = calendar[(calendar > held['date'].max()) & (calendar <= pd.Timestamp(roster['as_of']))]
    later_keys = grid({str(day.date()): tks for day, tks in grids(later_days, roster['tickers'], changes).items()})
    held_keys = grid({str(day.date()): rows['ticker'].unique() for day, rows in held.groupby('date')})
    symbols = sorted(set(held['ticker']) | set(later_keys['ticker']) | set(DEFAULT_EVALUATION_TICKERS) | set(TRAINING_TICKERS))
    usable = prices.loc[prices['ticker'].isin(symbols)].copy()

    evening_df = build_evening_multi_contract(night_path, calendar)
    futures_df = build_futures_structure_features(night_path, usable, calendar)
    tf_df = build_tf_futures_features(night_path, usable, calendar)
    slow_mkt_df, slow_stock_df = build_slow_flow_macro_features(
        Path('artifacts/institutional-flow-research-20261108/institutional_history.csv'),
        Path('artifacts/margin-research-20261108/margin_history.csv'),
        events_path,
        Path('artifacts/sector-context-research-20261107/sector_prices.csv'),
        fx_path,
        usable,
        calendar,
    )
    us_sec_df = build_us_7sector_table(Path('artifacts/sector-context-research-20261107/sector_prices.csv'), calendar)

    panel = add_v4_features(
        usable, calendar, evening=evening_df, futures_struct=futures_df,
        tf_futures=tf_df, slow_market=slow_mkt_df, slow_stock=slow_stock_df, us_sectors=us_sec_df,
    )
    targets = build_targets(maturity, calendar, symbols)
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

    held_dates = pd.DatetimeIndex(sorted(held['date'].unique()))
    pos_start = calendar.get_loc(held_dates[0])
    dev_end = pos_start - max(HORIZONS)
    dev_folds = [calendar[dev_end - 126 * j: dev_end - 126 * (j - 1)] for j in range(4, 0, -1)]
    dev_refs = [
        frame.loc[frame['date'].isin(days) & frame['ticker'].isin(TRAINING_TICKERS), ['date', 'ticker', 'return_1']]
        .rename(columns={'return_1': 'actual_return'})
        .assign(horizon=1, reference=1.0, reference_threshold=0.5)
        for days in dev_folds
    ]

    hist_rows = frame.loc[frame['date'].isin(held_dates)].copy()
    ext_dates = pd.DatetimeIndex(sorted(later_keys['date'].unique()))
    ext_rows = frame.loc[frame['date'].isin(ext_dates)].copy()
    ext_ref = later_keys.loc[later_keys['horizon'].eq(1)].merge(
        frame[['date', 'ticker', 'return_1', 'target_date_1']].rename(
            columns={'return_1': 'actual_return', 'target_date_1': 'target_date'}
        ).assign(horizon=1, reference=1.0, reference_threshold=0.5),
        on=KEYS, how='left', validate='one_to_one',
    )
    held_h1 = held.loc[held['horizon'].eq(1)].copy()
    held_keys_h1 = held_keys.loc[held_keys['horizon'].eq(1)].copy()
    later_keys_h1 = later_keys.loc[later_keys['horizon'].eq(1)].copy()

    action_paths = sorted(Path('artifacts/opening-source-probe-20261127/after-close/ex-rights').glob('????????-????????.json'))
    stat_df, _ = historical_statutory_actions(action_paths)
    statutory_map = build_statutory_hurdle_map(held, stat_df, horizons=(1,))

    # Override feature selectors cleanly to Lean-B (strictly TX/TE/TF futures + clean cross-sectional stock!)
    orig_mkt = v4._v4_market_cols
    orig_stk = v4._v4_stock_cols

    def lean_mkt_cols(cfg: V4StrategyConfig, horizon: int):
        cols = list(MARKET_BASE_COLS) + list(EVENING_MARKET_COLS) + list(FUTURES_STRUCT_COLS)
        if cfg.use_tf_futures:
            cols.extend(TF_FUTURES_COLS)
        return tuple(dict.fromkeys(cols))

    def lean_stk_cols(cfg: V4StrategyConfig, horizon: int):
        cols = list(STOCK_CROSS_SECTIONAL_COLS)
        if cfg.use_genai_features:
            cols.extend(('f_us_sector_align_1d', 'f_overhead_supply_20'))
        return tuple(dict.fromkeys(cols))

    v4._v4_market_cols = lean_mkt_cols
    v4._v4_stock_cols = lean_stk_cols

    lean_catalog = {
        'L1_LeanB_3Factor_Linear': V4StrategyConfig(
            name='L1_LeanB_3Factor_Linear', family='phys_floor',
            use_tf_futures=True, use_slow_macro=False, use_genai_features=False, use_downside_regime=False, gamma_floor=0.35,
        ),
        'L2_LeanB_3Factor_PlusUSVec': V4StrategyConfig(
            name='L2_LeanB_3Factor_PlusUSVec', family='phys_floor',
            use_tf_futures=True, use_slow_macro=False, use_genai_features=True, use_downside_regime=False, gamma_floor=0.35,
        ),
        'L3_LeanB_CatBoost': V4StrategyConfig(
            name='L3_LeanB_CatBoost', family='catboost',
            use_tf_futures=True, use_slow_macro=False, use_genai_features=True, use_downside_regime=False, gamma_floor=0.35,
        ),
        'L4_LeanB_LightGBM': V4StrategyConfig(
            name='L4_LeanB_LightGBM', family='lgbm',
            use_tf_futures=True, use_slow_macro=False, use_genai_features=True, use_downside_regime=False, gamma_floor=0.35,
        ),
        'L5_LeanB_ResidualMLP': V4StrategyConfig(
            name='L5_LeanB_ResidualMLP', family='mlp',
            use_tf_futures=True, use_slow_macro=False, use_genai_features=True, use_downside_regime=False, gamma_floor=0.35,
        ),
    }

    tick_df = _extract_1950_multi_contract_ticks(Path('artifacts/opening-gap-20261120-v1/taifex-samples'), night_path, calendar)
    tick_dates = pd.DatetimeIndex(sorted(tick_df['date'].unique()))
    tick_rows = ext_rows.loc[ext_rows['date'].isin(tick_dates)].merge(tick_df, on='date', how='left', validate='many_to_one')
    tick_meta = tick_rows[
        ['date', 'ticker', 'f_beta_overnight_stab', 'f_beta_sector', 'f_overnight_vol_20',
         'f_volatility_20', 'ret_tx', 'ret_tx_intra_night', 'ret_zef', 'ret_qff', 'ret_sxf', 'ret_unf']
    ].copy()

    results = {}
    dev_p_map, hist_p_map, stat_p_map, ext_p_map = {}, {}, {}, {}

    try:
        with threadpool_limits(limits=1):
            for name, cfg in lean_catalog.items():
                fold_p, fold_sc = [], []
                for f_idx, days in enumerate(dev_folds):
                    tr, cal_df, lh = v4._split_fixed_ten_v4(frame, calendar, days[0], 1, cfg)
                    fit1 = v4._fit_one_v4_horizon(tr, cal_df, lh, calendar, 1, cfg)
                    suite1 = v4.V4Suite(config=cfg, horizons={1: fit1}, calendar=calendar)
                    dev_in = frame.loc[frame['date'].isin(days) & frame['ticker'].isin(TRAINING_TICKERS)].copy()
                    pd1 = predict_v4_suite(suite1, dev_in, horizons=(1,))
                    fold_p.append(pd1)
                    fold_sc.append(_score_df(pd1, dev_refs[f_idx])['1'])
                dev_df = pd.concat(fold_p, ignore_index=True)

                tr_f, cal_f, lh_f = v4._split_fixed_ten_v4(frame, calendar, held_dates[0], 1, cfg)
                fit_fin = v4._fit_one_v4_horizon(tr_f, cal_f, lh_f, calendar, 1, cfg)
                suite_fin = v4.V4Suite(config=cfg, horizons={1: fit_fin}, calendar=calendar)
                p_hist = held_keys_h1.merge(predict_v4_suite(suite_fin, hist_rows, horizons=(1,)), on=KEYS, how='left', validate='one_to_one')
                p_stat = held_keys_h1.merge(predict_v4_suite(suite_fin, hist_rows, hurdle_map=statutory_map, horizons=(1,)), on=KEYS, how='left', validate='one_to_one')
                p_ext = later_keys_h1.merge(predict_v4_suite(suite_fin, ext_rows, horizons=(1,)), on=KEYS, how='left', validate='one_to_one')

                sc_ho = _score_df(p_hist, held_h1)['1']
                sc_st = _score_df(p_stat, held_h1)['1']
                sc_ex = _score_df(p_ext.loc[p_ext['target_date'].notna()], ext_ref.loc[ext_ref['target_date'].notna()])['1']

                # 19-day 19:50 tick replay
                t1_b = p_ext.merge(tick_meta, on=['date', 'ticker'], validate='one_to_one')
                t1_ref = t1_b[[*KEYS, 'probability_up', 'threshold']].rename(columns={'probability_up': 'reference', 'threshold': 'reference_threshold'})
                sig1 = horizon_vol_scale(t1_b, 1)
                beta_on = t1_b['f_beta_overnight_stab'].fillna(1.0).clip(0.0, 2.2).to_numpy()
                beta_sec = t1_b['f_beta_sector'].fillna(0.0).clip(-1.5, 1.5).to_numpy()
                ret_tx = t1_b['ret_tx_intra_night'].fillna(0.0).to_numpy()
                raw_zef = t1_b['ret_zef'].to_numpy(dtype=float)
                ret_zef = np.where(np.isfinite(raw_zef), raw_zef, t1_b['ret_tx'].fillna(0.0).to_numpy())
                ret_qff = t1_b['ret_qff'].fillna(0.0).to_numpy()
                ret_us_semi = 0.5 * t1_b['ret_sxf'].fillna(0.0).to_numpy() + 0.5 * t1_b['ret_unf'].fillna(0.0).to_numpy()
                is_2330 = t1_b['ticker'].eq('2330').to_numpy()
                base_odds = logit(np.clip(t1_b['probability_up'].to_numpy(), 1e-6, 1.0 - 1e-6))
                delta_multi = (
                    beta_on * ret_tx
                    + 0.45 * beta_sec * (ret_zef - t1_b['ret_tx'].fillna(0.0).to_numpy())
                    + 0.25 * beta_on * ret_us_semi
                    + np.where(is_2330, 0.55 * (ret_qff - t1_b['ret_tx'].fillna(0.0).to_numpy()), 0.0)
                )
                p_multi = expit(base_odds + np.clip(delta_multi / np.maximum(sig1, 0.004), -2.5, 2.5) * 1.15)
                sc_19b = _score_df(t1_b, t1_ref)['1']
                sc_19m = _score_df(t1_b.assign(probability_up=p_multi), t1_ref)['1']

                dev_b = float(np.mean([s['brier'] for s in fold_sc]))
                results[name] = dict(
                    dev_brier=dev_b, holdout_noact=sc_ho, holdout_stat=sc_st, extension=sc_ex,
                    tick19_base=sc_19b, tick19_multi=sc_19m, gamma_up=round(fit_fin.gamma_up, 4),
                )
                dev_p_map[name], hist_p_map[name], stat_p_map[name], ext_p_map[name] = dev_df, p_hist, p_stat, p_ext
                print(
                    f'  [{name:28s}] DEV_B={dev_b:.5f} | noAct={sc_ho["accuracy"]:.4f} (B={sc_ho["brier"]:.5f}) '
                    f'| stat={sc_st["accuracy"]:.4f} (B={sc_st["brier"]:.5f}) Bal={sc_st["balanced_accuracy"]:.3f} '
                    f'({sc_st["recall"]["up"]:.2f}/{sc_st["recall"]["not_up"]:.2f}) W5={sc_st["weakest_mean"]:.3f} '
                    f'| EXT={sc_ex["accuracy"]:.4f} | 19d: {sc_19b["accuracy"]:.4f}->{sc_19m["accuracy"]:.4f}',
                    flush=True,
                )

        # Lean-B BIN Meta-Ensemble
        chosen = sorted(lean_catalog.keys(), key=lambda n: results[n]['dev_brier'])[:4]
        ref_d = dev_p_map[chosen[0]].sort_values(['date', 'ticker']).reset_index(drop=True)
        mat_d = np.column_stack([dev_p_map[m].sort_values(['date', 'ticker'])['probability_up'].to_numpy() for m in chosen])
        w = bin_log_odds_pool(mat_d, ref_d['actual_return'].gt(0.0).to_numpy(dtype=float), corr_penalty=0.25, l2_penalty=0.05)
        w_dict = dict(zip(chosen, [round(float(x), 4) for x in w], strict=True))

        def _pool(dmap):
            r0 = dmap[chosen[0]].sort_values(['date', 'ticker']).reset_index(drop=True)
            m = np.column_stack([dmap[k].sort_values(['date', 'ticker'])['probability_up'].to_numpy() for k in chosen])
            return r0.assign(probability_up=apply_log_odds_pool(m, w), threshold=0.5)

        p_h_m, p_s_m, p_e_m = _pool(hist_p_map), _pool(stat_p_map), _pool(ext_p_map)
        sc_ho_m = _score_df(p_h_m, held_h1)['1']
        sc_st_m = _score_df(p_s_m, held_h1)['1']
        sc_ex_m = _score_df(p_e_m.loc[p_e_m['target_date'].notna()], ext_ref.loc[ext_ref['target_date'].notna()])['1']
        dev_ref_all = pd.concat(dev_refs, ignore_index=True)
        dev_b_m = _score_df(_pool(dev_p_map), dev_ref_all)['1']['brier']

        t1_b = p_e_m.merge(tick_meta, on=['date', 'ticker'], validate='one_to_one')
        t1_ref = t1_b[[*KEYS, 'probability_up', 'threshold']].rename(columns={'probability_up': 'reference', 'threshold': 'reference_threshold'})
        sig1 = horizon_vol_scale(t1_b, 1)
        beta_on = t1_b['f_beta_overnight_stab'].fillna(1.0).clip(0.0, 2.2).to_numpy()
        beta_sec = t1_b['f_beta_sector'].fillna(0.0).clip(-1.5, 1.5).to_numpy()
        ret_tx = t1_b['ret_tx_intra_night'].fillna(0.0).to_numpy()
        raw_zef = t1_b['ret_zef'].to_numpy(dtype=float)
        ret_zef = np.where(np.isfinite(raw_zef), raw_zef, t1_b['ret_tx'].fillna(0.0).to_numpy())
        ret_qff = t1_b['ret_qff'].fillna(0.0).to_numpy()
        ret_us_semi = 0.5 * t1_b['ret_sxf'].fillna(0.0).to_numpy() + 0.5 * t1_b['ret_unf'].fillna(0.0).to_numpy()
        is_2330 = t1_b['ticker'].eq('2330').to_numpy()
        base_odds = logit(np.clip(t1_b['probability_up'].to_numpy(), 1e-6, 1.0 - 1e-6))
        delta_multi = (
            beta_on * ret_tx
            + 0.45 * beta_sec * (ret_zef - t1_b['ret_tx'].fillna(0.0).to_numpy())
            + 0.25 * beta_on * ret_us_semi
            + np.where(is_2330, 0.55 * (ret_qff - t1_b['ret_tx'].fillna(0.0).to_numpy()), 0.0)
        )
        p_multi = expit(base_odds + np.clip(delta_multi / np.maximum(sig1, 0.004), -2.5, 2.5) * 1.15)
        sc_19b_m = _score_df(t1_b, t1_ref)['1']
        sc_19m_m = _score_df(t1_b.assign(probability_up=p_multi), t1_ref)['1']

        results['L6_LeanB_CrossFamily_BIN'] = dict(
            weights=w_dict, dev_brier=dev_b_m, holdout_noact=sc_ho_m, holdout_stat=sc_st_m,
            extension=sc_ex_m, tick19_base=sc_19b_m, tick19_multi=sc_19m_m,
        )
        print(
            f'  [{"L6_LeanB_CrossFamily_BIN":28s}] DEV_B={dev_b_m:.5f} | noAct={sc_ho_m["accuracy"]:.4f} (B={sc_ho_m["brier"]:.5f}) '
            f'| stat={sc_st_m["accuracy"]:.4f} (B={sc_st_m["brier"]:.5f}) Bal={sc_st_m["balanced_accuracy"]:.3f} '
            f'({sc_st_m["recall"]["up"]:.2f}/{sc_st_m["recall"]["not_up"]:.2f}) W5={sc_st_m["weakest_mean"]:.3f} '
            f'| EXT={sc_ex_m["accuracy"]:.4f} | 19d: {sc_19b_m["accuracy"]:.4f}->{sc_19m_m["accuracy"]:.4f}',
            flush=True,
        )
        print('  L6 weights:', w_dict, flush=True)
    finally:
        v4._v4_market_cols = orig_mkt
        v4._v4_stock_cols = orig_stk

    out.mkdir(mode=0o700, parents=True)
    _write_json(out / 'report.json', dict(evidence='historical_reconstruction', actual_issue_days=0, elapsed_sec=round(time.time() - t0, 2), results=results))
    print(f'Done in {time.time() - t0:.1f}s -> {out / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
