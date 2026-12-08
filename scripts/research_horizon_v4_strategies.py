"""Standalone multi-architecture V4 strategy backtest & audit runner.

Evaluates 8 diverse strictly causal strategies (S1-S8) plus a Fixed-10 dev-fitted
cross-family BIN log-odds meta-ensemble (S9) alongside V1 (sealed baseline) and
V3 (structural combo champion) on the exact same audited grids:
  - Full causal prefix invariance audit (3 historical cutoffs, atol=1e-12)
  - External-stock perturbation isolation audit (17.3x price & 50x flow shock)
  - 4 mature Fixed-10 development folds (504 trading days, 2023-12-29..2026-01-27)
  - 126-day x 50-stock x 4-horizon common historical holdout (25,200 slots)
  - Zero-parameter cash-only AND full statutory (權/息) corporate-action hurdles
  - 29-day bearish/correction extension window (2026-09-22..2026-11-06)
  - 19-day 19:50 multi-contract TAIFEX tick replay (2026-10-06..2026-11-04)
  - 5 zero-shot external transfer instruments (0050, 1216, 2002, 2412, IX0001)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from scripts.freeze_horizon_weight_paper import verified_input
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
from twquant.horizon_next.validation import KEYS, grid, trial
from twquant.horizon_structural import apply_log_odds_pool, bin_log_odds_pool, horizon_vol_scale
from twquant.horizon_structural_combo import (
    build_futures_structure_features,
    build_slow_flow_macro_features,
)
from twquant.horizon_v4_lab import (
    add_v4_features,
    build_statutory_hurdle_map,
    build_tf_futures_features,
    build_us_7sector_table,
    build_v4_strategy_catalog,
    fit_v4_suite,
    historical_statutory_actions,
    predict_v4_suite,
    prefix_audit_v4,
)
from twquant.opening_gap import _sha, _write_json
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


def _dev_summary(fold_scores: list[dict]) -> dict:
    out = {}
    for h in HORIZONS:
        hs = str(h)
        briers = [fs[hs]['brier'] for fs in fold_scores]
        out[hs] = dict(
            mean_brier=float(np.mean(briers)),
            worst_fold_brier=float(np.max(briers)),
            mean_log_loss=float(np.mean([fs[hs]['log_loss'] for fs in fold_scores])),
            mean_accuracy=float(np.mean([fs[hs]['accuracy'] for fs in fold_scores])),
            mean_balanced_acc=float(np.mean([fs[hs]['balanced_accuracy'] for fs in fold_scores])),
            mean_min_stock=float(np.mean([fs[hs]['minimum_stock_accuracy'] for fs in fold_scores])),
            mean_weakest5=float(np.mean([fs[hs]['weakest_mean'] for fs in fold_scores])),
            fold_briers=[round(float(x), 5) for x in briers],
            fold_accuracies=[round(float(fs[hs]['accuracy']), 4) for fs in fold_scores],
        )
    return out


def run(args):
    t0 = time.time()
    out = args.out.resolve()
    if out.exists() or not out.is_relative_to(RUNTIME) or out == RUNTIME:
        raise ValueError('Choose a new private output directory under artifacts/horizon-next')

    held, manifest = _reference(args.baseline)
    inputs = SimpleNamespace(
        history=verified_input(manifest, 'response_lag2.parquet', 'inputs'),
        transfer_bars=verified_input(manifest, '/roster-transfer-', 'inputs'),
        calendar=verified_input(manifest, 'retrospective_sessions.csv', 'inputs'),
        official_bars=args.official_bars,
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
    if len(held_keys) != 126 * 200:
        raise ValueError('Expected 126 x 200 sealed historical keys')
    symbols = sorted(set(held['ticker']) | set(later_keys['ticker']) | set(DEFAULT_EVALUATION_TICKERS) | set(TRAINING_TICKERS))
    usable = prices.loc[prices['ticker'].isin(symbols)].copy()

    print('Building strictly causal V4 feature tables (TX/TE/TF + US 7-sector + GenAI F1-F3)...', flush=True)
    evening_df = build_evening_multi_contract(night_path, calendar)
    futures_df = build_futures_structure_features(night_path, usable, calendar)
    tf_df = build_tf_futures_features(night_path, usable, calendar)
    slow_mkt_df, slow_stock_df = build_slow_flow_macro_features(
        args.inst_path, args.margin_path, events_path, args.sector_path, fx_path, usable, calendar
    )
    us_sec_df = build_us_7sector_table(args.sector_path, calendar)

    # 1. Mandatory causal prefix invariance audit across ALL V4 features
    audit_cutoffs = (
        calendar[calendar.get_loc(held['date'].min()) - 1],
        held['date'].sort_values().iloc[len(held) // 2],
        held['date'].max(),
    )
    prefix = prefix_audit_v4(
        usable,
        calendar,
        evening=evening_df,
        futures_struct=futures_df,
        tf_futures=tf_df,
        slow_market=slow_mkt_df,
        slow_stock=slow_stock_df,
        us_sectors=us_sec_df,
        cutoffs=audit_cutoffs,
    )
    if not prefix['passed']:
        raise ValueError(f'V4 Causal prefix audit FAILED: {prefix}')
    print(f'Causal prefix audit PASSED: {prefix}', flush=True)

    panel = add_v4_features(
        usable,
        calendar,
        evening=evening_df,
        futures_struct=futures_df,
        tf_futures=tf_df,
        slow_market=slow_mkt_df,
        slow_stock=slow_stock_df,
        us_sectors=us_sec_df,
    )
    targets = build_targets(maturity, calendar, symbols)
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

    # Verify raw labels match sealed baseline
    held_h1 = held.loc[held['horizon'].eq(1), ['date', 'ticker', 'actual_return']].merge(
        frame[['date', 'ticker', 'return_1']], on=['date', 'ticker'], validate='one_to_one'
    )
    if not np.allclose(held_h1['actual_return'], held_h1['return_1'], atol=1e-10, rtol=0.0, equal_nan=True):
        raise ValueError('Sealed T+1 raw labels differ from replay')

    held_dates = pd.DatetimeIndex(sorted(held['date'].unique()))
    pos_start = calendar.get_loc(held_dates[0])
    dev_end = pos_start - max(HORIZONS)
    dev_folds = [calendar[dev_end - 126 * j: dev_end - 126 * (j - 1)] for j in range(4, 0, -1)]
    dev_ref_frames = []
    for days in dev_folds:
        sub = frame.loc[frame['date'].isin(days) & frame['ticker'].isin(TRAINING_TICKERS)]
        dev_ref_frames.append(
            pd.concat(
                [
                    sub[['date', 'ticker', f'return_{h}']].rename(columns={f'return_{h}': 'actual_return'}).assign(
                        horizon=h, reference=1.0, reference_threshold=0.5
                    )
                    for h in HORIZONS
                ],
                ignore_index=True,
            )
        )

    hist_rows = frame.loc[frame['date'].isin(held_dates)].copy()
    ext_dates = pd.DatetimeIndex(sorted(later_keys['date'].unique()))
    ext_rows = frame.loc[frame['date'].isin(ext_dates)].copy()
    ext_ref = later_keys.merge(
        pd.concat(
            [
                frame[['date', 'ticker', f'return_{h}', f'target_date_{h}']].rename(
                    columns={f'return_{h}': 'actual_return', f'target_date_{h}': 'target_date'}
                ).assign(horizon=h, reference=1.0, reference_threshold=0.5)
                for h in HORIZONS
            ],
            ignore_index=True,
        ),
        on=KEYS,
        how='left',
        validate='one_to_one',
    )
    transfer_rows = frame.loc[frame['date'].isin(held_dates) & frame['ticker'].isin(DEFAULT_EVALUATION_TICKERS)].copy()

    # Load BOTH cash-only AND full statutory (權/息) corporate actions
    action_paths = sorted(Path('artifacts/opening-source-probe-20261127/after-close/ex-rights').glob('????????-????????.json'))
    cash_events, cash_cov = historical_cash(action_paths)
    cash_map = {}
    for h in (5, 10):
        sub_h = held.loc[held['horizon'].eq(h), [*KEYS, 'reference_close', 'target_date']].copy()
        y_cash = horizon_cash(sub_h, cash_events, cash_cov)
        for d, t, val in zip(sub_h['date'], sub_h['ticker'], y_cash, strict=True):
            if np.isfinite(val) and val > 0.0:
                cash_map[(d, t, h)] = float(val)

    stat_df, stat_meta = historical_statutory_actions(action_paths)
    statutory_map = build_statutory_hurdle_map(held, stat_df, horizons=(1, 5, 10))
    print(f'Corporate action slots: cash_only={len(cash_map)}, full_statutory(權/息)={len(statutory_map)}', flush=True)

    # Load V3 reference predictions if available for head-to-head paired comparison
    v3_ref_df = None
    v3_pred_path = Path('artifacts/horizon-next/structural-combo-20261205/unified_optimal_predictions.parquet')
    if v3_pred_path.exists():
        v3_raw = pd.read_parquet(v3_pred_path)
        v3_ref_df = v3_raw[[*KEYS, 'probability_up', 'threshold']].rename(
            columns={'probability_up': 'reference', 'threshold': 'reference_threshold'}
        )

    # 2. Mandatory external-stock perturbation isolation audit (17.3x price + 50x flow shock)
    print('Running Fixed-10 external-stock perturbation isolation audit...', flush=True)
    catalog = build_v4_strategy_catalog()
    pert_prices = usable.copy()
    ext_m = ~pert_prices['ticker'].isin(TRAINING_TICKERS)
    for col in ('open', 'high', 'low', 'close'):
        pert_prices.loc[ext_m, col] = pert_prices.loc[ext_m, col] * 17.3
    pert_stock = slow_stock_df.copy()
    ext_s = ~pert_stock['ticker'].isin(TRAINING_TICKERS)
    for col in [c for c in pert_stock.columns if c.startswith('f_')]:
        pert_stock.loc[ext_s, col] = pert_stock.loc[ext_s, col] * 50.0
    pert_panel = add_v4_features(
        pert_prices, calendar, evening=evening_df, futures_struct=futures_df,
        tf_futures=tf_df, slow_market=slow_mkt_df, slow_stock=pert_stock, us_sectors=us_sec_df,
    )
    pert_frame = targets.merge(pert_panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    pert_frame = pert_frame.drop(columns=[c for c in pert_frame.columns if c.endswith('_p')])

    # Check S8 (which uses EVERY new V4 feature + asymmetric beta + two-regime MoE)
    s8_cfg = catalog['S8_GenAI_CDIN_AsymRegime']
    with threadpool_limits(limits=1):
        s_clean = fit_v4_suite(frame, calendar, held_dates[0], s8_cfg)
        s_pert = fit_v4_suite(pert_frame, calendar, held_dates[0], s8_cfg)
        f10_rows = hist_rows.loc[hist_rows['ticker'].isin(TRAINING_TICKERS)]
        f10_pert = pert_frame.loc[pert_frame['date'].isin(held_dates) & pert_frame['ticker'].isin(TRAINING_TICKERS)]
        p_clean = predict_v4_suite(s_clean, f10_rows)
        p_pert = predict_v4_suite(s_pert, f10_pert)
    max_diff = float(np.max(np.abs(p_clean['probability_up'].to_numpy() - p_pert['probability_up'].to_numpy())))
    pert_audit = dict(passed=bool(max_diff <= 1e-12), max_abs_diff=max_diff, tested_strategy='S8_GenAI_CDIN_AsymRegime')
    if not pert_audit['passed']:
        raise ValueError(f'External perturbation isolation audit FAILED: {pert_audit}')
    print(f'External perturbation isolation audit PASSED: {pert_audit}', flush=True)

    # 3. Evaluate all 8 strategies S1-S8
    out.mkdir(mode=0o700, parents=True)
    identity = dict(
        source_sha256=source_sha(),
        runner_sha256=_sha(__file__),
        baseline_sha256=_sha(args.baseline / 'predictions.parquet'),
        training_tickers=TRAINING_TICKERS,
        evidence='historical_reconstruction',
    )

    variants = {}
    dev_preds, hist_preds, hist_stat_preds, ext_preds, tr_preds, final_suites = {}, {}, {}, {}, {}, {}

    print(f'\n=== Evaluating {len(catalog)} Diverse V4 Strategies (S1-S8) ===', flush=True)
    with threadpool_limits(limits=1):
        for name, cfg in catalog.items():
            st_t0 = time.time()
            with trial(out.parent, f'v4 strategy: {name}', dict(identity, strategy=name, config=cfg.__dict__)) as (tid, rec):
                fold_p, fold_sc = [], []
                for f_idx, days in enumerate(dev_folds):
                    suite_f = fit_v4_suite(frame, calendar, days[0], cfg)
                    dev_in = frame.loc[frame['date'].isin(days) & frame['ticker'].isin(TRAINING_TICKERS)].copy()
                    p_d = predict_v4_suite(suite_f, dev_in)
                    fold_p.append(p_d)
                    fold_sc.append(_score_df(p_d, dev_ref_frames[f_idx]))
                dev_df = pd.concat(fold_p, ignore_index=True)

                suite_fin = fit_v4_suite(frame, calendar, held_dates[0], cfg)
                p_hist = held_keys.merge(predict_v4_suite(suite_fin, hist_rows), on=KEYS, how='left', validate='one_to_one')
                p_hist_cash = held_keys.merge(predict_v4_suite(suite_fin, hist_rows, hurdle_map=cash_map), on=KEYS, how='left', validate='one_to_one')
                p_hist_stat = held_keys.merge(predict_v4_suite(suite_fin, hist_rows, hurdle_map=statutory_map), on=KEYS, how='left', validate='one_to_one')
                p_ext = later_keys.merge(predict_v4_suite(suite_fin, ext_rows), on=KEYS, how='left', validate='one_to_one')
                p_tr = predict_v4_suite(suite_fin, transfer_rows)

                dev_sum = _dev_summary(fold_sc)
                vs_sealed = _score_df(p_hist, held)
                vs_cash = _score_df(p_hist_cash, held)
                vs_stat = _score_df(p_hist_stat, held)
                vs_v3 = _score_df(p_hist, v3_ref_df) if v3_ref_df is not None else None
                vs_ext = _score_df(p_ext.loc[p_ext['target_date'].notna()], ext_ref.loc[ext_ref['target_date'].notna()])
                tr_sc = {
                    sym: {
                        hs: {'accuracy': v['accuracy'], 'brier': v['brier']}
                        for hs, v in _score_df(srows, srows[[*KEYS]].assign(reference=1.0, reference_threshold=0.5)).items()
                    }
                    for sym, srows in p_tr.groupby('ticker')
                }
                fit_params = {
                    str(h): dict(
                        gamma_up=round(suite_fin.horizons[h].gamma_up, 4),
                        scale_mult=round(suite_fin.horizons[h].scale_mult, 4),
                        nu=suite_fin.horizons[h].nu,
                        downside_kappa=round(suite_fin.horizons[h].downside_kappa, 4),
                        bear_prior_damp=round(suite_fin.horizons[h].bear_prior_damp, 4),
                        climatology_w=round(suite_fin.horizons[h].climatology_w, 3),
                        temperature=round(suite_fin.horizons[h].temperature, 4),
                    )
                    for h in HORIZONS
                }
                summary = dict(
                    trial_id=tid,
                    elapsed_sec=round(time.time() - st_t0, 2),
                    config=cfg.__dict__,
                    dev_summary=dev_sum,
                    historical_vs_sealed=vs_sealed,
                    historical_with_cash_vs_sealed=vs_cash,
                    historical_with_statutory_vs_sealed=vs_stat,
                    historical_vs_v3=vs_v3,
                    extension=vs_ext,
                    transfers=tr_sc,
                    fit_params=fit_params,
                )
                rec.update(summary)
                variants[name] = summary
                dev_preds[name], hist_preds[name], hist_stat_preds[name], ext_preds[name], tr_preds[name], final_suites[name] = (
                    dev_df, p_hist, p_hist_stat, p_ext, p_tr, suite_fin
                )
            print(
                f'  [{name:26s}] ({summary["elapsed_sec"]:5.1f}s) '
                + 'DEV_B: ' + ' '.join(f'H{h}={dev_sum[str(h)]["mean_brier"]:.5f}' for h in HORIZONS)
                + ' | HO_A(stat): ' + ' '.join(f'H{h}={vs_stat[str(h)]["accuracy"]:.4f}' for h in HORIZONS)
                + f' | EXT: H1={vs_ext["1"]["accuracy"]:.4f} H5={vs_ext["5"]["accuracy"]:.4f} H10={vs_ext["10"]["accuracy"]:.4f}',
                flush=True,
            )

    # 4. S9 Cross-Family BIN Log-Odds Meta-Ensemble (STRICTLY Fixed-10 dev-fitted!)
    print('\n=== Building S9 Cross-Family BIN Log-Odds Meta-Ensemble (Fixed-10 Dev Fitted) ===', flush=True)
    ranking_by_h = {}
    s9_weights, s9_members = {}, {}
    s9_dev_parts, s9_hist_parts, s9_cash_parts, s9_stat_parts, s9_ext_parts, s9_tr_parts = [], [], [], [], [], []
    all_names = list(catalog.keys())

    for h in HORIZONS:
        hs = str(h)
        ranked = sorted(
            all_names,
            key=lambda n: (
                variants[n]['dev_summary'][hs]['mean_brier'],
                -variants[n]['dev_summary'][hs]['mean_balanced_acc'],
                n,
            ),
        )
        ranking_by_h[hs] = ranked
        chosen = ranked[:4]
        s9_members[hs] = chosen

        base_dev = dev_preds[chosen[0]].loc[dev_preds[chosen[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
        mat_dev = np.column_stack([
            dev_preds[m].loc[dev_preds[m]['horizon'].eq(h)].sort_values(['date', 'ticker'])['probability_up'].to_numpy()
            for m in chosen
        ])
        y_dev = base_dev['actual_return'].gt(0.0).to_numpy(dtype=float)
        w_h = bin_log_odds_pool(mat_dev, y_dev, corr_penalty=0.25, l2_penalty=0.05)
        s9_weights[hs] = dict(zip(chosen, [round(float(x), 4) for x in w_h], strict=True))
        print(f'  H={h:2d} S9 BIN weights: {s9_weights[hs]}', flush=True)

        s9_dev_parts.append(base_dev[[*KEYS, 'actual_return']].assign(probability_up=apply_log_odds_pool(mat_dev, w_h), threshold=0.5))
        for src_dict, out_list in ((hist_preds, s9_hist_parts), (hist_stat_preds, s9_stat_parts), (ext_preds, s9_ext_parts), (tr_preds, s9_tr_parts)):
            ref0 = src_dict[chosen[0]].loc[src_dict[chosen[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
            mat = np.column_stack([
                src_dict[m].loc[src_dict[m]['horizon'].eq(h)].sort_values(['date', 'ticker'])['probability_up'].to_numpy()
                for m in chosen
            ])
            keep = [*KEYS, 'actual_return'] + (['target_date'] if 'target_date' in ref0.columns else [])
            out_list.append(ref0[keep].assign(probability_up=apply_log_odds_pool(mat, w_h), threshold=0.5))

        # Cash-only hurdle version
        if h in (5, 10):
            ref0 = hist_preds[chosen[0]].loc[hist_preds[chosen[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
            mat_c = np.column_stack([
                held_keys.loc[held_keys['horizon'].eq(h)].merge(
                    predict_v4_suite(final_suites[m], hist_rows, hurdle_map=cash_map, horizons=(h,)),
                    on=KEYS, how='left', validate='one_to_one',
                ).sort_values(['date', 'ticker'])['probability_up'].to_numpy()
                for m in chosen
            ])
            s9_cash_parts.append(ref0[[*KEYS, 'actual_return']].assign(probability_up=apply_log_odds_pool(mat_c, w_h), threshold=0.5))
        else:
            s9_cash_parts.append(s9_hist_parts[-1][[*KEYS, 'actual_return', 'probability_up', 'threshold']].copy())

    s9_dev_df = pd.concat(s9_dev_parts, ignore_index=True)
    s9_hist_df = pd.concat(s9_hist_parts, ignore_index=True)
    s9_cash_df = pd.concat(s9_cash_parts, ignore_index=True)
    s9_stat_df = pd.concat(s9_stat_parts, ignore_index=True)
    s9_ext_df = pd.concat(s9_ext_parts, ignore_index=True)
    s9_tr_df = pd.concat(s9_tr_parts, ignore_index=True)

    with trial(out.parent, 'v4 S9 cross-family BIN meta-ensemble', dict(identity, members=s9_members)) as (tid, rec):
        dev_ref_all = pd.concat(dev_ref_frames, ignore_index=True)
        dev_sc = _score_df(s9_dev_df, dev_ref_all)
        dev_sum_s9 = {
            str(h): dict(
                mean_brier=dev_sc[str(h)]['brier'],
                mean_log_loss=dev_sc[str(h)]['log_loss'],
                mean_accuracy=dev_sc[str(h)]['accuracy'],
                mean_balanced_acc=dev_sc[str(h)]['balanced_accuracy'],
                mean_min_stock=dev_sc[str(h)]['minimum_stock_accuracy'],
                mean_weakest5=dev_sc[str(h)]['weakest_mean'],
            )
            for h in HORIZONS
        }
        s9_summary = dict(
            trial_id=tid,
            bin_weights=s9_weights,
            dev_summary=dev_sum_s9,
            historical_vs_sealed=_score_df(s9_hist_df, held),
            historical_with_cash_vs_sealed=_score_df(s9_cash_df, held),
            historical_with_statutory_vs_sealed=_score_df(s9_stat_df, held),
            historical_vs_v3=_score_df(s9_hist_df, v3_ref_df) if v3_ref_df is not None else None,
            extension=_score_df(s9_ext_df.loc[s9_ext_df['target_date'].notna()], ext_ref.loc[ext_ref['target_date'].notna()]),
            transfers={
                sym: {
                    hs: {'accuracy': v['accuracy'], 'brier': v['brier']}
                    for hs, v in _score_df(srows, srows[[*KEYS]].assign(reference=1.0, reference_threshold=0.5)).items()
                }
                for sym, srows in s9_tr_df.groupby('ticker')
            },
        )
        rec.update(s9_summary)
        variants['S9_CrossFamily_BIN_Meta'] = s9_summary
        hist_preds['S9_CrossFamily_BIN_Meta'] = s9_hist_df
        ext_preds['S9_CrossFamily_BIN_Meta'] = s9_ext_df

    # 5. 19-Day 19:50 Multi-Contract TAIFEX Tick Replay on top H=1 strategies + S9
    print('\n=== Running 19-Day 19:50 Multi-Contract TAIFEX Tick Replay ===', flush=True)
    tick_df = _extract_1950_multi_contract_ticks(args.ticks, night_path, calendar)
    tick_dates = pd.DatetimeIndex(sorted(tick_df['date'].unique()))
    tick_rows = ext_rows.loc[ext_rows['date'].isin(tick_dates)].merge(tick_df, on='date', how='left', validate='many_to_one')
    tick_meta = tick_rows[
        ['date', 'ticker', 'f_beta_overnight_stab', 'f_beta_sector', 'f_overnight_vol_20',
         'f_volatility_20', 'ret_tx', 'ret_tx_intra_night', 'ret_zef', 'ret_qff', 'ret_sxf', 'ret_unf']
    ].copy()

    tick_replay = {}
    replay_targets = list(dict.fromkeys([ranking_by_h['1'][0], ranking_by_h['1'][1], 'S8_GenAI_CDIN_AsymRegime', 'S9_CrossFamily_BIN_Meta']))
    for rname in replay_targets:
        t1_b = ext_preds[rname].loc[ext_preds[rname]['horizon'].eq(1)].merge(tick_meta, on=['date', 'ticker'], validate='one_to_one')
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
        sc_base = _score_df(t1_b, t1_ref)['1']
        sc_multi = _score_df(t1_b.assign(probability_up=p_multi), t1_ref)['1']
        tick_replay[rname] = dict(base_1500=sc_base, multi_1950=sc_multi)
        print(
            f'  19d Tick Replay [{rname:26s}]: 15:00={sc_base["accuracy"]:.4f} (B={sc_base["brier"]:.5f}) '
            f'-> 19:50_multi={sc_multi["accuracy"]:.4f} (B={sc_multi["brier"]:.5f})',
            flush=True,
        )

    # Save report & predictions privately
    report = dict(
        evidence='historical_reconstruction',
        actual_issue_days=0,
        elapsed_total_sec=round(time.time() - t0, 2),
        training_tickers=list(TRAINING_TICKERS),
        transfer_tickers=list(DEFAULT_EVALUATION_TICKERS),
        prefix_audit=prefix,
        perturbation_audit=pert_audit,
        statutory_actions_meta=dict(
            cash_slots=len(cash_map),
            statutory_slots=len(statutory_map),
            raw_records=stat_meta['count'],
        ),
        ranking_by_horizon=ranking_by_h,
        s9_bin_weights=s9_weights,
        variants=variants,
        tick_replay_19d=tick_replay,
    )
    _write_json(out / 'report.json', report)
    s9_hist_df.to_parquet(out / 's9_holdout_predictions.parquet', index=False)
    s9_stat_df.to_parquet(out / 's9_holdout_statutory_predictions.parquet', index=False)
    s9_ext_df.to_parquet(out / 's9_extension_predictions.parquet', index=False)
    print(f'\nDone in {report["elapsed_total_sec"]:.1f}s. Report saved to {out / "report.json"}', flush=True)


def main():
    p = argparse.ArgumentParser(description='Run V4 multi-architecture strategies backtest & causal audits.')
    p.add_argument('--baseline', type=Path, default=Path('artifacts/opening-horizons-20261203-v3'))
    p.add_argument('--official-bars', type=Path, default=Path('artifacts/opening-horizons-inputs-20261203/twse'))
    p.add_argument('--inst-path', type=Path, default=Path('artifacts/institutional-flow-research-20261108/institutional_history.csv'))
    p.add_argument('--margin-path', type=Path, default=Path('artifacts/margin-research-20261108/margin_history.csv'))
    p.add_argument('--sector-path', type=Path, default=Path('artifacts/sector-context-research-20261107/sector_prices.csv'))
    p.add_argument('--ticks', type=Path, default=Path('artifacts/opening-gap-20261120-v1/taifex-samples'))
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())


if __name__ == '__main__':
    main()
