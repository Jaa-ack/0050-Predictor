"""Exhaustive 2^5 factorial optimization & optimal-combination backtest runner.

Tests all 5 optimization directions individually and in every exact subset
combination (32 factorial configs: BASE, 5 singles, 10 pairs, 10 triples,
5 quadruples, and ALL A+B+C+D+E), plus targeted formulation cross-checks
(Student-t, Quantile-CRPS with non-collapsing regularization, BIN log-odds
ensemble) strictly selected on mature Fixed-10 development folds.

Then executes a clean full backtest of the dev-selected optimal combination
across:
  - 4 Fixed-10 development folds (504 trading days)
  - 126-day x 50-stock x 4-horizon common historical holdout (25,200 slots)
  - 29-day bear/correction extension window (2026-09-22..2026-11-06)
  - Arm A: Zero-parameter physical cash-dividend hurdle on T+5 and T+10
  - Arm B: 19-day 19:50 multi-contract TAIFEX tick replay (950 slots)
  - 5 zero-shot external transfer instruments (0050, 1216, 2002, 2412, IX0001)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import joblib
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
    ComboConfig,
    add_combo_features,
    build_futures_structure_features,
    build_slow_flow_macro_features,
    enumerate_factorial_configs,
    fit_combo_suite,
    fit_unified_combo,
    predict_combo_suite,
    predict_unified_combo,
    prefix_audit_combo,
)
from twquant.opening_gap import _sha, _write_json
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


AXIS_META = {
    'A': ('use_micro_plus', 'Enhanced OHLCV closing-auction & liquidity microstructure proxies'),
    'B': ('use_futures_struct', 'Roll-free TAIFEX 13:30->13:45 basis, 15:00 z-score, prior night structure'),
    'C': ('use_slow_flow_macro', 'T-1 lagged institutional flows & margin + PIT US semi/macro context'),
    'D': ('use_downside_regime', 'De-biased zero-intercept sector + Fixed-10 downside stress filter + live quantile alpha'),
    'E': ('use_hetero_weak', 'Shock/calm interactions, R2-stabilized beta, shock-aware scale, mild Group DRO + RFF blend'),
}


def _dev_summary_from_folds(fold_scores: list[dict]) -> dict:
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
            mean_rank_ic=float(np.mean([fs[hs]['rank_ic'] for fs in fold_scores if fs[hs]['rank_ic'] is not None])),
            fold_briers=[round(float(x), 5) for x in briers],
            fold_accuracies=[round(float(fs[hs]['accuracy']), 4) for fs in fold_scores],
        )
    return out


def _evaluate_config(
    name: str,
    cfg: ComboConfig,
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    dev_folds: list,
    dev_ref_frames: list,
    held_dates: pd.DatetimeIndex,
    held_keys: pd.DataFrame,
    held: pd.DataFrame,
    hist_rows: pd.DataFrame,
    later_keys: pd.DataFrame,
    ext_rows: pd.DataFrame,
    ext_ref: pd.DataFrame,
    transfer_rows: pd.DataFrame,
    out_parent: Path,
    identity: dict,
):
    with trial(out_parent, f'combo ablation: {name}', dict(identity, recipe=name, config=cfg.__dict__)) as (tid, rec):
        fold_preds = []
        fold_scores = []
        for f_idx, days in enumerate(dev_folds):
            suite_f = fit_combo_suite(frame, calendar, days[0], cfg)
            dev_in = frame.loc[frame['date'].isin(days) & frame['ticker'].isin(TRAINING_TICKERS)].copy()
            p_dev = predict_combo_suite(suite_f, dev_in)
            fold_preds.append(p_dev)
            fold_scores.append(_score_df(p_dev, dev_ref_frames[f_idx]))

        dev_pred_df = pd.concat(fold_preds, ignore_index=True)
        suite_final = fit_combo_suite(frame, calendar, held_dates[0], cfg)

        p_hist = held_keys.merge(predict_combo_suite(suite_final, hist_rows), on=KEYS, how='left', validate='one_to_one')
        p_ext = later_keys.merge(predict_combo_suite(suite_final, ext_rows), on=KEYS, how='left', validate='one_to_one')
        p_tr = predict_combo_suite(suite_final, transfer_rows)

        vs_sealed = _score_df(p_hist, held)
        vs_up = _score_df(p_hist, held.assign(reference=1.0, reference_threshold=0.5))
        vs_ext = _score_df(p_ext.loc[p_ext['target_date'].notna()], ext_ref.loc[ext_ref['target_date'].notna()])
        tr_scores = {
            sym: {hs: {'accuracy': v['accuracy'], 'brier': v['brier']} for hs, v in _score_df(srows, srows[[*KEYS]].assign(reference=1.0, reference_threshold=0.5)).items()}
            for sym, srows in p_tr.groupby('ticker')
        }
        dev_summary = _dev_summary_from_folds(fold_scores)
        fit_params = {
            str(h): dict(
                gamma_up=round(suite_final.horizons[h].gamma_up, 4),
                scale_mult=round(suite_final.horizons[h].scale_mult, 4),
                nu=suite_final.horizons[h].nu,
                downside_kappa=round(suite_final.horizons[h].downside_kappa, 4),
                stress_vol_boost=round(suite_final.horizons[h].stress_vol_boost, 4),
                rff_weight=round(suite_final.horizons[h].rff_weight, 3),
                climatology_w=round(suite_final.horizons[h].climatology_w, 3),
                temperature=round(suite_final.horizons[h].temperature, 4),
                leg_mu_weight=round(suite_final.horizons[h].leg_mu_weight, 3),
            )
            for h in HORIZONS
        }
        summary = dict(
            trial_id=tid,
            config=cfg.__dict__,
            dev_summary=dev_summary,
            historical_vs_sealed=vs_sealed,
            historical_vs_always_up=vs_up,
            extension=vs_ext,
            transfers=tr_scores,
            fit_params=fit_params,
        )
        rec.update(summary)
    return summary, dev_pred_df, p_hist, p_ext, p_tr, suite_final


def _compute_factorial_main_effects(factorial_variants: dict, factorial_configs: dict[str, ComboConfig]) -> dict:
    """Compute exact 16-pair average main effect of toggling each direction A-E ON vs OFF."""
    effects = {}
    for axis, (attr, desc) in AXIS_META.items():
        by_h = {}
        for h in HORIZONS:
            hs = str(h)
            brier_deltas, acc_deltas, bal_deltas = [], [], []
            for tag, cfg in factorial_configs.items():
                if getattr(cfg, attr):
                    continue
                partner_kwargs = dict(cfg.__dict__)
                partner_kwargs[attr] = True
                partner_tag = ComboConfig(**partner_kwargs).tag
                base_d = factorial_variants[tag]['dev_summary'][hs]
                on_d = factorial_variants[partner_tag]['dev_summary'][hs]
                brier_deltas.append(on_d['mean_brier'] - base_d['mean_brier'])
                acc_deltas.append(on_d['mean_accuracy'] - base_d['mean_accuracy'])
                bal_deltas.append(on_d['mean_balanced_acc'] - base_d['mean_balanced_acc'])
            single_d = factorial_variants[axis]['dev_summary'][hs]
            zero_d = factorial_variants['BASE']['dev_summary'][hs]
            by_h[hs] = dict(
                single_vs_base_brier=round(float(single_d['mean_brier'] - zero_d['mean_brier']), 6),
                single_vs_base_acc=round(float(single_d['mean_accuracy'] - zero_d['mean_accuracy']), 5),
                single_vs_base_bal=round(float(single_d['mean_balanced_acc'] - zero_d['mean_balanced_acc']), 5),
                avg16_brier_delta=round(float(np.mean(brier_deltas)), 6),
                avg16_acc_delta=round(float(np.mean(acc_deltas)), 5),
                avg16_bal_delta=round(float(np.mean(bal_deltas)), 5),
                pairs_brier_improved=int(sum(1 for d in brier_deltas if d < 0.0)),
                total_pairs=len(brier_deltas),
            )
        effects[axis] = dict(attribute=attr, description=desc, by_horizon=by_h)
    return effects


def run(args):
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

    prices, maturity, calendar, receipts, official_check = load_input(inputs)
    roster = load_membership_snapshot(roster_path)
    changes = [review(p) for p in review_paths]
    later_days = calendar[(calendar > held['date'].max()) & (calendar <= pd.Timestamp(roster['as_of']))]
    later_keys = grid({str(day.date()): tks for day, tks in grids(later_days, roster['tickers'], changes).items()})
    held_keys = grid({str(day.date()): rows['ticker'].unique() for day, rows in held.groupby('date')})
    if len(held_keys) != 126 * 200:
        raise ValueError('Expected 126 x 200 sealed historical keys')
    symbols = sorted(set(held['ticker']) | set(later_keys['ticker']) | set(DEFAULT_EVALUATION_TICKERS) | set(TRAINING_TICKERS))
    usable = prices.loc[prices['ticker'].isin(symbols)].copy()

    print('Building strictly causal feature tables for Directions A-E...', flush=True)
    evening_df = build_evening_multi_contract(night_path, calendar)
    futures_df = build_futures_structure_features(night_path, usable, calendar)
    slow_mkt_df, slow_stock_df = build_slow_flow_macro_features(
        args.inst_path, args.margin_path, events_path, args.sector_path, fx_path, usable, calendar
    )

    # Mandatory full causal prefix audit across ALL base + A-E columns!
    audit_cutoffs = (
        calendar[calendar.get_loc(held['date'].min()) - 1],
        held['date'].sort_values().iloc[len(held) // 2],
        held['date'].max(),
    )
    prefix = prefix_audit_combo(
        usable,
        calendar,
        evening=evening_df,
        futures_struct=futures_df,
        slow_market=slow_mkt_df,
        slow_stock=slow_stock_df,
        cutoffs=audit_cutoffs,
    )
    if not prefix['passed']:
        raise ValueError(f'Causal prefix audit FAILED: {prefix}')
    print('Causal prefix audit PASSED:', prefix, flush=True)

    panel = add_combo_features(
        usable,
        calendar,
        evening=evening_df,
        futures_struct=futures_df,
        slow_market=slow_mkt_df,
        slow_stock=slow_stock_df,
    )
    targets = build_targets(maturity, calendar, symbols)
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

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

    # Load archived cash dividends for zero-parameter physical hurdle evaluation
    action_paths = sorted(Path('artifacts/opening-source-probe-20261127/after-close/ex-rights').glob('????????-????????.json'))
    cash_events, cash_cov = historical_cash(action_paths)
    hist_cash_map = {}
    for h in (5, 10):
        sub_h = held.loc[held['horizon'].eq(h), [*KEYS, 'reference_close', 'target_date']].copy()
        y_cash = horizon_cash(sub_h, cash_events, cash_cov)
        for d, t, val in zip(sub_h['date'], sub_h['ticker'], y_cash, strict=True):
            if np.isfinite(val) and val > 0.0:
                hist_cash_map[(d, t, h)] = float(val)

    out.mkdir(mode=0o700, parents=True)
    code_sha, runner_sha = source_sha(), _sha(__file__)
    identity = dict(
        source_sha256=code_sha,
        runner_sha256=runner_sha,
        baseline_sha256=_sha(args.baseline / 'predictions.parquet'),
        training_tickers=TRAINING_TICKERS,
        evidence='historical_reconstruction',
    )

    # =========================================================================
    # STAGE 1: Exhaustive 2^5 = 32 Full Factorial Combinations (A-E)
    # =========================================================================
    factorial_configs = enumerate_factorial_configs(
        formulation='ordered_three_class',
        use_evening=True,
        use_tick_hurdle=True,
        fit_mu_shift=False,
        reconciliation='path_reconciled',
        calibration='temp_climatology',
    )
    variants = {}
    all_configs: dict[str, ComboConfig] = {}
    dev_preds, hist_preds, ext_preds, tr_preds, final_suites = {}, {}, {}, {}, {}

    print(f'\n=== STAGE 1: Running all {len(factorial_configs)} factorial combinations (A-E) ===', flush=True)
    for tag, cfg in factorial_configs.items():
        summary, p_dev, p_hist, p_ext, p_tr, suite_fin = _evaluate_config(
            tag, cfg, frame, calendar, dev_folds, dev_ref_frames,
            held_dates, held_keys, held, hist_rows, later_keys, ext_rows, ext_ref, transfer_rows,
            out.parent, identity,
        )
        variants[tag] = summary
        all_configs[tag] = cfg
        dev_preds[tag], hist_preds[tag], ext_preds[tag], tr_preds[tag], final_suites[tag] = p_dev, p_hist, p_ext, p_tr, suite_fin
        print(
            f'  [{tag:10s}] DEV_B: '
            + ' '.join(f"H{h}={summary['dev_summary'][str(h)]['mean_brier']:.5f}" for h in HORIZONS)
            + ' | DEV_A: '
            + ' '.join(f"H{h}={summary['dev_summary'][str(h)]['mean_accuracy']:.4f}" for h in HORIZONS)
            + ' | HIST_A: '
            + ' '.join(f"H{h}={summary['historical_vs_sealed'][str(h)]['accuracy']:.4f}" for h in HORIZONS)
            + f" | EXT_H1={summary['extension']['1']['accuracy']:.4f}",
            flush=True,
        )

    main_effects = _compute_factorial_main_effects(variants, factorial_configs)
    print('\n=== STAGE 1 EXACT 16-PAIR MAIN EFFECTS ON FIXED-10 DEV BRIER (negative = better) ===', flush=True)
    for axis, info in main_effects.items():
        line = ' | '.join(
            f"H{h}:1v0={info['by_horizon'][str(h)]['single_vs_base_brier']:+.5f},avg16={info['by_horizon'][str(h)]['avg16_brier_delta']:+.5f}({info['by_horizon'][str(h)]['pairs_brier_improved']}/16)"
            for h in HORIZONS
        )
        print(f'  Dir {axis}: {line}', flush=True)

    # =========================================================================
    # STAGE 2: Formulation Cross-Check (Student-t & Non-Collapsing Quantile-CRPS)
    # on top Stage-1 dev-selected combinations ONLY (strictly Fixed-10 dev!)
    # =========================================================================
    stage1_tags = list(factorial_configs.keys())
    stage1_top_by_h = {}
    for h in HORIZONS:
        hs = str(h)
        stage1_top_by_h[h] = sorted(
            stage1_tags,
            key=lambda n: (variants[n]['dev_summary'][hs]['mean_brier'], -variants[n]['dev_summary'][hs]['mean_balanced_acc'], n),
        )[:3]
        print(f'  Stage-1 Dev Top-3 for H={h}: {stage1_top_by_h[h]}', flush=True)

    # Build targeted Stage-2 formulation configs from dev-winning subsets
    stage2_candidates: dict[str, ComboConfig] = {}
    # 1. Student-t hurdle on top-1 dev combo of H=1 and H=5/10/30
    st_tags = list(dict.fromkeys([stage1_top_by_h[1][0], stage1_top_by_h[1][1], stage1_top_by_h[5][0], stage1_top_by_h[10][0], stage1_top_by_h[30][0]]))
    for t in st_tags:
        base_kw = dict(factorial_configs[t].__dict__)
        base_kw['formulation'] = 'student_t_hurdle'
        stage2_candidates[f'ST__{t}'] = ComboConfig(**base_kw)

    # 2. Quantile-CRPS on BASE, D, and top-1 dev combos of H=5, H=10, H=30
    q_tags = list(dict.fromkeys(['BASE', 'D', stage1_top_by_h[5][0], stage1_top_by_h[10][0], stage1_top_by_h[30][0]]))
    for t in q_tags:
        base_kw = dict(factorial_configs[t].__dict__)
        base_kw['formulation'] = 'quantile_crps'
        base_kw['reconciliation'] = 'independent'
        stage2_candidates[f'QCRPS__{t}'] = ComboConfig(**base_kw)

    print(f'\n=== STAGE 2: Testing {len(stage2_candidates)} formulation cross-checks on dev-selected combos ===', flush=True)
    for name, cfg in stage2_candidates.items():
        summary, p_dev, p_hist, p_ext, p_tr, suite_fin = _evaluate_config(
            name, cfg, frame, calendar, dev_folds, dev_ref_frames,
            held_dates, held_keys, held, hist_rows, later_keys, ext_rows, ext_ref, transfer_rows,
            out.parent, identity,
        )
        variants[name] = summary
        all_configs[name] = cfg
        dev_preds[name], hist_preds[name], ext_preds[name], tr_preds[name], final_suites[name] = p_dev, p_hist, p_ext, p_tr, suite_fin
        print(
            f'  [{name:22s}] DEV_B: '
            + ' '.join(f"H{h}={summary['dev_summary'][str(h)]['mean_brier']:.5f}" for h in HORIZONS)
            + ' | HIST_A: '
            + ' '.join(f"H{h}={summary['historical_vs_sealed'][str(h)]['accuracy']:.4f}" for h in HORIZONS)
            + f" | EXT_H1={summary['extension']['1']['accuracy']:.4f} EXT_H5={summary['extension']['5']['accuracy']:.4f}",
            flush=True,
        )

    # =========================================================================
    # STAGE 3: Select Dev-Optimal Single Combination Per Horizon & BIN Ensemble
    # =========================================================================
    all_single_names = list(variants.keys())
    ranking_by_h = {}
    opt_single_name_by_h = {}
    opt_single_cfg_by_h = {}
    for h in HORIZONS:
        hs = str(h)
        ranked = sorted(
            all_single_names,
            key=lambda n: (
                variants[n]['dev_summary'][hs]['mean_brier'],
                -variants[n]['dev_summary'][hs]['mean_balanced_acc'],
                -variants[n]['dev_summary'][hs]['mean_weakest5'],
                n,
            ),
        )
        ranking_by_h[hs] = ranked
        opt_single_name_by_h[h] = ranked[0]
        opt_single_cfg_by_h[h] = all_configs[ranked[0]]

    # Build BIN log-odds ensemble of top-4 diverse dev-winning configs per horizon
    bin_weights = {}
    bin_members = {}
    bin_dev_parts, bin_hist_parts, bin_ext_parts, bin_tr_parts = [], [], [], []
    bin_hist_cash_parts = []
    for h in HORIZONS:
        hs = str(h)
        chosen = []
        seen_tags = set()
        form_counts = {}
        for cand_n in ranking_by_h[hs]:
            c_obj = all_configs[cand_n]
            if form_counts.get(c_obj.formulation, 0) < 2 and (c_obj.tag not in seen_tags or len(chosen) < 2):
                chosen.append(cand_n)
                seen_tags.add(c_obj.tag)
                form_counts[c_obj.formulation] = form_counts.get(c_obj.formulation, 0) + 1
            if len(chosen) == 4:
                break
        bin_members[hs] = chosen
        base_dev = dev_preds[chosen[0]].loc[dev_preds[chosen[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
        mat_dev = np.column_stack([
            dev_preds[m].loc[dev_preds[m]['horizon'].eq(h)].sort_values(['date', 'ticker'])['probability_up'].to_numpy()
            for m in chosen
        ])
        y_dev = base_dev['actual_return'].gt(0.0).to_numpy(dtype=float)
        w_h = bin_log_odds_pool(mat_dev, y_dev, corr_penalty=0.20, l2_penalty=0.05)
        bin_weights[hs] = dict(zip(chosen, [round(float(x), 4) for x in w_h], strict=True))

        bin_dev_parts.append(base_dev[[*KEYS, 'actual_return']].assign(probability_up=apply_log_odds_pool(mat_dev, w_h), threshold=0.5))
        for src_dict, out_list in ((hist_preds, bin_hist_parts), (ext_preds, bin_ext_parts), (tr_preds, bin_tr_parts)):
            ref0 = src_dict[chosen[0]].loc[src_dict[chosen[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
            mat = np.column_stack([
                src_dict[m].loc[src_dict[m]['horizon'].eq(h)].sort_values(['date', 'ticker'])['probability_up'].to_numpy()
                for m in chosen
            ])
            keep = [*KEYS, 'actual_return'] + (['target_date'] if 'target_date' in ref0.columns else [])
            out_list.append(ref0[keep].assign(probability_up=apply_log_odds_pool(mat, w_h), threshold=0.5))

        # BIN ensemble WITH physical cash hurdle on H=5, 10
        if h in (5, 10):
            ref0 = hist_preds[chosen[0]].loc[hist_preds[chosen[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
            mat_c = np.column_stack([
                held_keys.loc[held_keys['horizon'].eq(h)].merge(
                    predict_combo_suite(final_suites[m], hist_rows, cash_yields=hist_cash_map, horizons=(h,)),
                    on=KEYS, how='left', validate='one_to_one',
                ).sort_values(['date', 'ticker'])['probability_up'].to_numpy()
                for m in chosen
            ])
            bin_hist_cash_parts.append(ref0[[*KEYS, 'actual_return']].assign(probability_up=apply_log_odds_pool(mat_c, w_h), threshold=0.5))
        else:
            bin_hist_cash_parts.append(bin_hist_parts[-1][[*KEYS, 'actual_return', 'probability_up', 'threshold']].copy())

    bin_dev_df = pd.concat(bin_dev_parts, ignore_index=True)
    bin_hist_df = pd.concat(bin_hist_parts, ignore_index=True)
    bin_hist_cash_df = pd.concat(bin_hist_cash_parts, ignore_index=True)
    bin_ext_df = pd.concat(bin_ext_parts, ignore_index=True)
    bin_tr_df = pd.concat(bin_tr_parts, ignore_index=True)

    with trial(out.parent, 'combo optimal BIN log-odds ensemble (Fixed-10 dev fitted)', dict(identity, members=bin_members)) as (tid, rec):
        dev_ref_all = pd.concat(dev_ref_frames, ignore_index=True)
        dev_sc = _score_df(bin_dev_df, dev_ref_all)
        dev_summary_bin = {
            str(h): dict(
                mean_brier=dev_sc[str(h)]['brier'],
                mean_log_loss=dev_sc[str(h)]['log_loss'],
                mean_accuracy=dev_sc[str(h)]['accuracy'],
                mean_balanced_acc=dev_sc[str(h)]['balanced_accuracy'],
                mean_min_stock=dev_sc[str(h)]['minimum_stock_accuracy'],
                mean_weakest5=dev_sc[str(h)]['weakest_mean'],
                mean_rank_ic=dev_sc[str(h)]['rank_ic'],
            )
            for h in HORIZONS
        }
        bin_summary = dict(
            trial_id=tid,
            bin_weights=bin_weights,
            dev_summary=dev_summary_bin,
            historical_vs_sealed=_score_df(bin_hist_df, held),
            historical_vs_always_up=_score_df(bin_hist_df, held.assign(reference=1.0, reference_threshold=0.5)),
            historical_with_cash_vs_sealed=_score_df(bin_hist_cash_df, held),
            extension=_score_df(bin_ext_df.loc[bin_ext_df['target_date'].notna()], ext_ref.loc[ext_ref['target_date'].notna()]),
            transfers={
                sym: {hs: {'accuracy': v['accuracy'], 'brier': v['brier']} for hs, v in _score_df(srows, srows[[*KEYS]].assign(reference=1.0, reference_threshold=0.5)).items()}
                for sym, srows in bin_tr_df.groupby('ticker')
            },
        )
        rec.update(bin_summary)
        variants['OPT_BIN_ENSEMBLE'] = bin_summary

    # =========================================================================
    # STAGE 4: Clean End-to-End Unified Optimal Strategy Backtest
    # =========================================================================
    print('\n=== STAGE 4: Running clean end-to-end backtest of Unified Dev-Optimal Strategy ===', flush=True)
    for h in HORIZONS:
        print(f'  Selected H={h:2d}: {opt_single_name_by_h[h]} -> {opt_single_cfg_by_h[h]}', flush=True)

    # Fresh unified fit & full backtest (dev folds + holdout + cash hurdle + extension + 19d ticks + transfers)
    uni_dev_scores = []
    uni_dev_preds = []
    for f_idx, days in enumerate(dev_folds):
        uni_f = fit_unified_combo(frame, calendar, days[0], opt_single_cfg_by_h)
        dev_in = frame.loc[frame['date'].isin(days) & frame['ticker'].isin(TRAINING_TICKERS)].copy()
        p_d = predict_unified_combo(uni_f, dev_in)
        uni_dev_preds.append(p_d)
        uni_dev_scores.append(_score_df(p_d, dev_ref_frames[f_idx]))

    uni_final = fit_unified_combo(frame, calendar, held_dates[0], opt_single_cfg_by_h)
    uni_hist = held_keys.merge(predict_unified_combo(uni_final, hist_rows), on=KEYS, how='left', validate='one_to_one')
    uni_hist_cash = held_keys.merge(predict_unified_combo(uni_final, hist_rows, cash_yields=hist_cash_map), on=KEYS, how='left', validate='one_to_one')
    uni_ext = later_keys.merge(predict_unified_combo(uni_final, ext_rows), on=KEYS, how='left', validate='one_to_one')
    uni_tr = predict_unified_combo(uni_final, transfer_rows)

    base_ref_hist = hist_preds['BASE'][[*KEYS, 'probability_up', 'threshold']].rename(
        columns={'probability_up': 'reference', 'threshold': 'reference_threshold'}
    )
    uni_vs_sealed = _score_df(uni_hist, held)
    uni_vs_up = _score_df(uni_hist, held.assign(reference=1.0, reference_threshold=0.5))
    uni_vs_base = _score_df(uni_hist, base_ref_hist)
    uni_cash_vs_sealed = _score_df(uni_hist_cash, held)
    uni_cash_vs_nocash = _score_df(
        uni_hist_cash,
        uni_hist[[*KEYS, 'probability_up', 'threshold']].rename(columns={'probability_up': 'reference', 'threshold': 'reference_threshold'}),
    )
    uni_ext_scores = _score_df(uni_ext.loc[uni_ext['target_date'].notna()], ext_ref.loc[ext_ref['target_date'].notna()])
    uni_tr_scores = {
        sym: {hs: {'accuracy': v['accuracy'], 'brier': v['brier']} for hs, v in _score_df(srows, srows[[*KEYS]].assign(reference=1.0, reference_threshold=0.5)).items()}
        for sym, srows in uni_tr.groupby('ticker')
    }

    # Arm B: 19-day 19:50 multi-contract TAIFEX tick replay on Unified Optimal vs BASE
    tick_df = _extract_1950_multi_contract_ticks(args.ticks, night_path, calendar)
    tick_dates = pd.DatetimeIndex(sorted(tick_df['date'].unique()))
    tick_rows = ext_rows.loc[ext_rows['date'].isin(tick_dates)].merge(tick_df, on='date', how='left', validate='many_to_one')
    tick_meta = tick_rows[
        ['date', 'ticker', 'f_beta_overnight', 'f_beta_overnight_stab', 'f_beta_sector', 'f_tick_pct',
         'f_overnight_vol_20', 'f_volatility_20', 'ret_tx', 'ret_tx_intra_night', 'ret_zef', 'ret_qff', 'ret_sxf', 'ret_unf']
    ].copy()

    def _run_1950_replay(pred_base_df, fit1_obj, use_stab_beta: bool):
        t1_b = pred_base_df.loc[pred_base_df['horizon'].eq(1)].merge(tick_meta, on=['date', 'ticker'], validate='one_to_one')
        t1_ref = t1_b[[*KEYS, 'probability_up', 'threshold']].rename(columns={'probability_up': 'reference', 'threshold': 'reference_threshold'})
        sig1 = horizon_vol_scale(t1_b, 1)
        bcol = 'f_beta_overnight_stab' if use_stab_beta else 'f_beta_overnight'
        beta_on = t1_b[bcol].fillna(1.0).clip(0.0, 2.2).to_numpy()
        beta_sec = t1_b['f_beta_sector'].fillna(0.0).clip(-1.5, 1.5).to_numpy()
        ret_tx = t1_b['ret_tx_intra_night'].fillna(0.0).to_numpy()
        raw_zef = t1_b['ret_zef'].to_numpy(dtype=float)
        ret_zef = np.where(np.isfinite(raw_zef), raw_zef, t1_b['ret_tx'].fillna(0.0).to_numpy())
        ret_qff = t1_b['ret_qff'].fillna(0.0).to_numpy()
        ret_us_semi = 0.5 * t1_b['ret_sxf'].fillna(0.0).to_numpy() + 0.5 * t1_b['ret_unf'].fillna(0.0).to_numpy()
        is_2330 = t1_b['ticker'].eq('2330').to_numpy()
        base_odds = logit(np.clip(t1_b['probability_up'].to_numpy(), 1e-6, 1.0 - 1e-6))

        overlays = {
            'no_1950_base': np.zeros(len(t1_b)),
            'tx_only_1950': beta_on * np.clip(ret_tx, -0.03, 0.03),
            'tx_plus_qff_us_semi_1950': (
                beta_on * (0.75 * np.clip(ret_tx, -0.03, 0.03) + 0.25 * np.clip(ret_us_semi, -0.03, 0.03))
                + 0.35 * beta_sec * np.clip(ret_zef - t1_b['ret_tx'].fillna(0.0).to_numpy(), -0.02, 0.02)
                + np.where(is_2330, 0.50 * np.clip(ret_qff, -0.03, 0.03), 0.0)
            ),
        }
        arm_out = {}
        for oname, dmu in overlays.items():
            z_shift = np.clip(dmu / np.maximum(sig1 * fit1_obj.scale_mult, 0.004), -2.5, 2.5)
            p_new = expit(base_odds + 1.45 * z_shift) if oname != 'no_1950_base' else t1_b['probability_up'].to_numpy()
            arm_out[oname] = _score_df(t1_b[[*KEYS, 'actual_return', 'threshold']].assign(probability_up=p_new), t1_ref)['1']

        t5_b = pred_base_df.loc[pred_base_df['horizon'].eq(5) & pred_base_df['actual_return'].notna()].merge(tick_meta, on=['date', 'ticker'], validate='one_to_one')
        if not t5_b.empty:
            t5_ref = t5_b[[*KEYS, 'probability_up', 'threshold']].rename(columns={'probability_up': 'reference', 'threshold': 'reference_threshold'})
            sig5 = horizon_vol_scale(t5_b, 5)
            dmu5 = t5_b[bcol].fillna(1.0).clip(0.0, 2.2).to_numpy() * np.clip(t5_b['ret_tx'].fillna(0.0).to_numpy(), -0.03, 0.03)
            p5_new = expit(logit(np.clip(t5_b['probability_up'].to_numpy(), 1e-6, 1.0 - 1e-6)) + 1.45 * np.clip(dmu5 / np.maximum(sig5, 0.008), -1.5, 1.5))
            arm_out['t5_propagation'] = _score_df(t5_b[[*KEYS, 'actual_return', 'threshold']].assign(probability_up=p5_new), t5_ref)['5']
        return arm_out

    uni_tick_pred = later_keys.loc[later_keys['date'].isin(tick_dates)].merge(
        predict_unified_combo(uni_final, tick_rows), on=KEYS, how='left', validate='one_to_one'
    )
    base_tick_pred = later_keys.loc[later_keys['date'].isin(tick_dates)].merge(
        predict_combo_suite(final_suites['BASE'], tick_rows), on=KEYS, how='left', validate='one_to_one'
    )
    tick_eval = dict(
        evidence='historical_exchange_time_replay',
        sessions=len(tick_dates),
        unified_optimal=_run_1950_replay(uni_tick_pred, uni_final.suites_by_horizon[1].horizons[1], opt_single_cfg_by_h[1].use_hetero_weak),
        base_control=_run_1950_replay(base_tick_pred, final_suites['BASE'].horizons[1], False),
    )

    with trial(out.parent, 'combo unified dev-optimal full backtest', dict(identity, selected=opt_single_name_by_h)) as (tid, rec):
        unified_summary = dict(
            trial_id=tid,
            selected_by_horizon={str(h): opt_single_name_by_h[h] for h in HORIZONS},
            selected_configs={str(h): opt_single_cfg_by_h[h].__dict__ for h in HORIZONS},
            dev_summary=_dev_summary_from_folds(uni_dev_scores),
            historical_vs_sealed=uni_vs_sealed,
            historical_vs_always_up=uni_vs_up,
            historical_vs_base=uni_vs_base,
            historical_with_cash_vs_sealed=uni_cash_vs_sealed,
            historical_with_cash_vs_nocash=uni_cash_vs_nocash,
            extension=uni_ext_scores,
            transfers=uni_tr_scores,
            tick_1950_replay=tick_eval,
        )
        rec.update(unified_summary)

    # Save tabular factorial summary CSV, predictions parquet, and unified model joblib
    rows_csv = []
    for name, v in variants.items():
        row = dict(recipe=name)
        for h in HORIZONS:
            hs = str(h)
            row[f'dev_brier_h{h}'] = v['dev_summary'][hs]['mean_brier']
            row[f'dev_acc_h{h}'] = v['dev_summary'][hs]['mean_accuracy']
            row[f'dev_bal_h{h}'] = v['dev_summary'][hs]['mean_balanced_acc']
            row[f'hist_acc_h{h}'] = v['historical_vs_sealed'][hs]['accuracy']
            row[f'hist_brier_h{h}'] = v['historical_vs_sealed'][hs]['brier']
            row[f'hist_bal_h{h}'] = v['historical_vs_sealed'][hs]['balanced_accuracy']
            row[f'hist_wk5_h{h}'] = v['historical_vs_sealed'][hs].get('weakest5_n20_mean', np.nan)
            if hs in v['extension']:
                row[f'ext_acc_h{h}'] = v['extension'][hs]['accuracy']
                row[f'ext_brier_h{h}'] = v['extension'][hs]['brier']
        rows_csv.append(row)
    pd.DataFrame(rows_csv).to_csv(out / 'factorial_summary.csv', index=False)

    uni_hist.assign(variant='unified_optimal').to_parquet(out / 'unified_optimal_predictions.parquet', index=False)
    uni_hist_cash.assign(variant='unified_optimal_cash').to_parquet(out / 'unified_optimal_cash_predictions.parquet', index=False)
    uni_ext.assign(variant='unified_optimal_ext').to_parquet(out / 'unified_optimal_extension_predictions.parquet', index=False)
    joblib.dump(dict(unified=uni_final, bin_weights=bin_weights, bin_members=bin_members), out / 'unified_optimal_model.joblib')

    if code_sha != source_sha() or runner_sha != _sha(__file__):
        raise ValueError('Code changed during execution')

    report = dict(
        evidence='historical_reconstruction',
        actual_issue_days=0,
        code_sha256=code_sha,
        runner_sha256=runner_sha,
        prefix_audit=prefix,
        official_price_check=official_check,
        training_tickers=TRAINING_TICKERS,
        axis_meta=AXIS_META,
        development_folds=[(str(d[0].date()), str(d[-1].date())) for d in dev_folds],
        historical_dates=(str(held_dates[0].date()), str(held_dates[-1].date())),
        extension_dates=(str(ext_dates[0].date()), str(ext_dates[-1].date())),
        factorial_main_effects=main_effects,
        ranking_by_horizon=ranking_by_h,
        bin_weights=bin_weights,
        bin_members=bin_members,
        unified_optimal=unified_summary,
        variants=variants,
    )
    _write_json(out / 'report.json', report)

    print('\n================ FINAL BACKTEST SUMMARY (UNIFIED DEV-OPTIMAL) ================', flush=True)
    for h in HORIZONS:
        hs = str(h)
        d = unified_summary['dev_summary'][hs]
        hs_m = unified_summary['historical_vs_sealed'][hs]
        hc_m = unified_summary['historical_with_cash_vs_sealed'][hs]
        ex_m = unified_summary['extension'].get(hs, {})
        print(
            f"  T+{h:2d} [{opt_single_name_by_h[h]:20s}] "
            f"DEV_B={d['mean_brier']:.5f} DEV_A={d['mean_accuracy']:.4f} "
            f"| HIST_Acc={hs_m['accuracy']:.4f} (Cash={hc_m['accuracy']:.4f}) Brier={hs_m['brier']:.5f} "
            f"Bal={hs_m['balanced_accuracy']:.4f} Wk5={hs_m.get('weakest5_n20_mean', float('nan')):.4f} "
            f"| EXT_Acc={ex_m.get('accuracy', float('nan')):.4f}",
            flush=True,
        )
    print(
        f"  19d 19:50 Tick Replay (Unified Optimal): "
        f"base={tick_eval['unified_optimal']['no_1950_base']['accuracy']:.4f} -> "
        f"multi={tick_eval['unified_optimal']['tx_plus_qff_us_semi_1950']['accuracy']:.4f} "
        f"(Brier={tick_eval['unified_optimal']['tx_plus_qff_us_semi_1950']['brier']:.5f})",
        flush=True,
    )
    print('Report written to:', out / 'report.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=Path('artifacts/opening-horizons-20261203-v3'))
    parser.add_argument('--official-bars', type=Path, default=Path('artifacts/opening-horizons-inputs-20261203/twse'))
    parser.add_argument('--ticks', type=Path, default=Path('artifacts/opening-gap-20261120-v1/taifex-samples'))
    parser.add_argument('--inst-path', type=Path, default=Path('artifacts/institutional-flow-research-20261108/institutional_history.csv'))
    parser.add_argument('--margin-path', type=Path, default=Path('artifacts/margin-research-20261108/margin_history.csv'))
    parser.add_argument('--sector-path', type=Path, default=Path('artifacts/sector-context-research-20261107/sector_prices.csv'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(args)


if __name__ == '__main__':
    main()
