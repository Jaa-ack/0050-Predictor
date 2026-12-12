"""Multi-dimensional paired ablation runner for the standalone structural strategy.

Evaluates formulation, tick-size hurdle, market/residual decoupling, base
learner families, Fixed-10 Group DRO, THieF/MinT path reconciliation, causal
prior-shift / bounded adaptive calibration, BIN log-odds ensembling, physical
cash-dividend hurdles, and 19:50 multi-contract TAIFEX tick replays on the exact
frozen 20:00 opening-horizon grids. All model selection is driven strictly by
mature Fixed-10 development folds.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from scripts.freeze_horizon_weight_paper import verified_input
from scripts.research_horizon_factor_pair import historical_cash, horizon_cash
from scripts.research_opening_horizons import load_input
from scripts.research_opening_roster_replay import grids, review
from twquant.direction_audit import load_membership_snapshot
from twquant.features import point_in_time_join
from twquant.horizon_next.operations import RUNTIME, source_sha
from twquant.horizon_next.research import _reference
from twquant.horizon_next.validation import KEYS, grid, paired_scores, trial
from twquant.horizon_structural import (
    StructuralConfig,
    add_structural_features,
    apply_log_odds_pool,
    bin_log_odds_pool,
    fit_structural_suite,
    horizon_vol_scale,
    predict_structural_suite,
    prefix_audit_structural,
)
from twquant.horizon_weight_study import _brier_interval
from twquant.opening_gap import _sha, _write_json
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.taifex_history import parse_taifex_history
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


EXTRA_MACRO_COLS = ('f_macro_vix', 'f_macro_term_spread', 'f_macro_fx_ret')

RECIPES: dict[str, StructuralConfig] = {
    # --- Group 1: Formulation & Tick-Hurdle Physics (Price-Only) ---
    'ctrl_binary_pooled': StructuralConfig(
        formulation='binary_logistic', structure='pooled', learner='ridge_huber',
        weighting='uniform', reconciliation='independent', calibration='temp_climatology',
        use_tick_hurdle=False,
    ),
    'st_pooled_no_tick': StructuralConfig(
        formulation='student_t_hurdle', structure='pooled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='independent', calibration='temp_climatology',
        use_tick_hurdle=False,
    ),
    'st_pooled_tick': StructuralConfig(
        formulation='student_t_hurdle', structure='pooled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='independent', calibration='temp_climatology',
        use_tick_hurdle=True,
    ),
    'st_decoupled_tick': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='independent', calibration='temp_climatology',
        use_tick_hurdle=True,
    ),
    'ordered_3class_decoupled': StructuralConfig(
        formulation='ordered_three_class', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='independent', calibration='temp_climatology',
        use_tick_hurdle=True,
    ),
    'skew_st_decoupled': StructuralConfig(
        formulation='skew_student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='independent', calibration='temp_climatology',
        use_tick_hurdle=True,
    ),
    'quantile_crps_decoupled': StructuralConfig(
        formulation='quantile_crps', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='independent', calibration='temp_climatology',
        use_tick_hurdle=True,
    ),
    # --- Group 2: Base Learner Families ---
    'rff_ridge_decoupled': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='rff_ridge',
        weighting='neff_decay', reconciliation='independent', calibration='temp_climatology',
        use_tick_hurdle=True,
    ),
    'mlp_ens_decoupled': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='mlp_ensemble',
        weighting='neff_decay', reconciliation='independent', calibration='temp_climatology',
        use_tick_hurdle=True,
    ),
    'hgb_shallow_decoupled': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='hgb_shallow',
        weighting='neff_decay', reconciliation='independent', calibration='temp_climatology',
        use_tick_hurdle=True,
    ),
    # --- Group 3: Sample Weighting & Fixed-10 Group DRO ---
    'st_decoupled_uniform': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='uniform', reconciliation='independent', calibration='temp_climatology',
        use_tick_hurdle=True,
    ),
    'st_decoupled_group_dro': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='group_dro', reconciliation='independent', calibration='temp_climatology',
        use_tick_hurdle=True,
    ),
    # --- Group 4: Multi-Horizon Path Reconciliation (THieF/MinT) ---
    'st_decoupled_path_rec': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='path_reconciled', calibration='temp_climatology',
        use_tick_hurdle=True,
    ),
    # --- Group 5: Calibration & Prior-Shift Adaptation ---
    'st_decoupled_raw_half': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='independent', calibration='raw_half',
        use_tick_hurdle=True,
    ),
    'st_decoupled_prior_shift': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='independent', calibration='causal_prior_shift',
        use_tick_hurdle=True,
    ),
    'st_decoupled_bounded_adapt': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='independent', calibration='bounded_adaptive',
        use_tick_hurdle=True,
    ),
    # --- Group 6: Multi-Contract Evening Futures (TX + TE) & Macro Combinations ---
    'st_decoupled_evening': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='path_reconciled', calibration='temp_climatology',
        use_evening=True, use_tick_hurdle=True,
    ),
    'ordered_3class_evening': StructuralConfig(
        formulation='ordered_three_class', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='path_reconciled', calibration='temp_climatology',
        use_evening=True, use_tick_hurdle=True,
    ),
    'ordered_3class_evening_zero_shift': StructuralConfig(
        formulation='ordered_three_class', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='path_reconciled', calibration='temp_climatology',
        use_evening=True, use_tick_hurdle=True, fit_mu_shift=False,
    ),
    'st_evening_zero_shift': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='path_reconciled', calibration='temp_climatology',
        use_evening=True, use_tick_hurdle=True, fit_mu_shift=False,
    ),
    'ordered_3class_price_zero_shift': StructuralConfig(
        formulation='ordered_three_class', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='path_reconciled', calibration='temp_climatology',
        use_evening=False, use_tick_hurdle=True, fit_mu_shift=False,
    ),
    'ordered_3class_evening_dro': StructuralConfig(
        formulation='ordered_three_class', structure='decoupled', learner='ridge_huber',
        weighting='group_dro', reconciliation='path_reconciled', calibration='temp_climatology',
        use_evening=True, use_tick_hurdle=True,
    ),
    'ordered_3class_evening_adapt': StructuralConfig(
        formulation='ordered_three_class', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='path_reconciled', calibration='bounded_adaptive',
        use_evening=True, use_tick_hurdle=True,
    ),
    'skew_st_evening': StructuralConfig(
        formulation='skew_student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='path_reconciled', calibration='temp_climatology',
        use_evening=True, use_tick_hurdle=True,
    ),
    'quantile_crps_evening': StructuralConfig(
        formulation='quantile_crps', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='independent', calibration='temp_climatology',
        use_evening=True, use_tick_hurdle=True,
    ),
    'st_evening_dro_prior': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='group_dro', reconciliation='path_reconciled', calibration='causal_prior_shift',
        use_evening=True, use_tick_hurdle=True,
    ),
    'rff_evening_dro': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='rff_ridge',
        weighting='group_dro', reconciliation='path_reconciled', calibration='temp_climatology',
        use_evening=True, use_tick_hurdle=True,
    ),
    'st_evening_macro': StructuralConfig(
        formulation='student_t_hurdle', structure='decoupled', learner='ridge_huber',
        weighting='neff_decay', reconciliation='path_reconciled', calibration='temp_climatology',
        use_evening=True, use_extra_market=True, use_tick_hurdle=True, extra_cols=EXTRA_MACRO_COLS,
    ),
}


def build_evening_multi_contract(night_path: Path, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Strictly causal 15:00 evening open vs same-day regular close for TX and TE."""
    history = parse_taifex_history(night_path.read_bytes())
    prev_map = pd.Series(calendar[:-1], index=calendar[1:])
    series = {}
    for contract in ('TX', 'TE'):
        sub = history.loc[history['contract'].eq(contract)]
        night = sub.loc[
            sub['session'].eq('night') & sub['open'].gt(0) & sub['trade_date'].isin(calendar),
            ['trade_date', 'expiry', 'open'],
        ].copy()
        night['date'] = night['trade_date'].map(prev_map)
        night = night.loc[night['date'].notna() & night['expiry'].ge(night['date'].dt.strftime('%Y%m'))]
        night = night.sort_values(['date', 'expiry']).drop_duplicates('date')
        regular = sub.loc[sub['session'].eq('regular') & sub['close'].gt(0), ['trade_date', 'expiry', 'close']].rename(
            columns={'trade_date': 'date'}
        )
        pair = night.merge(regular, on=['date', 'expiry'], how='left', validate='one_to_one')
        series[contract] = pd.Series(pair['open'].to_numpy() / pair['close'].to_numpy() - 1.0, index=pair['date'])
    df = pd.DataFrame({'date': calendar})
    df['f_evening_tx_open'] = df['date'].map(series['TX'])
    df['f_evening_te_open'] = df['date'].map(series['TE'])
    df['f_evening_te_minus_tx'] = df['f_evening_te_open'] - df['f_evening_tx_open']
    return df


def build_extra_macro(events_path: Path, fx_path: Path, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Build strictly causal PIT macro features (VIX, 10Y-2Y term spread, prior USD/TWD)."""
    events = pd.read_csv(events_path, dtype={'ticker': str}, low_memory=False)
    fields = events.loc[events['feature'].isin(['fred_VIXCLS', 'fred_DGS10', 'fred_DGS2']) & events['data_kind'].eq('historical')].copy()
    daily = pd.DataFrame(
        dict(
            ticker='*',
            date=calendar,
            decision_ts=calendar.tz_localize('Asia/Taipei').tz_convert('UTC') + pd.Timedelta(hours=20),
        )
    )
    joined = point_in_time_join(daily, fields)
    same_v = joined['f_ext_fred_DGS10_age_days'].eq(joined['f_ext_fred_DGS2_age_days'])
    out = pd.DataFrame({'date': calendar})
    out['f_macro_vix'] = joined['f_ext_fred_VIXCLS'].to_numpy()
    out['f_macro_term_spread'] = (joined['f_ext_fred_DGS10'] - joined['f_ext_fred_DGS2']).where(same_v).to_numpy()
    raw_fx = json.loads(fx_path.read_bytes())
    fx_series = pd.DataFrame(raw_fx).set_index('日期')['NTD_USD'].astype(float)
    fx_series.index = pd.to_datetime(fx_series.index, format='%Y%m%d')
    prior_fx = fx_series.sort_index().pct_change(fill_method=None).reindex(calendar).shift(1)
    out['f_macro_fx_ret'] = out['date'].map(prior_fx)
    return out


def _score_df(pred_df: pd.DataFrame, ref_df: pd.DataFrame) -> dict:
    matched = pred_df[[*KEYS, 'actual_return', 'probability_up', 'threshold']].rename(
        columns={'probability_up': 'candidate', 'threshold': 'candidate_threshold'}
    ).merge(
        ref_df[[*KEYS, 'reference', 'reference_threshold']],
        on=KEYS,
        how='left',
        validate='one_to_one',
    )
    scores = paired_scores(matched)
    for h_str, m in scores.items():
        h = int(h_str)
        sub = matched.loc[matched['horizon'].eq(h)].dropna(subset=['actual_return', 'candidate'])
        if m['probability_common']:
            m['brier_interval'] = _brier_interval(matched.loc[matched['horizon'].eq(h)], h)
        # Add UP-day vs DOWN-day IC stability diagnostic & full-period min stock (n >= 20)
        ics_up, ics_dn = [], []
        for _, g in sub.groupby('date'):
            if g['candidate'].nunique() > 1 and g['actual_return'].nunique() > 1:
                ic = float(g['candidate'].corr(g['actual_return'], method='spearman'))
                if g['actual_return'].mean() > 0:
                    ics_up.append(ic)
                else:
                    ics_dn.append(ic)
        m['ic_up_days'] = float(np.mean(ics_up)) if ics_up else None
        m['ic_down_days'] = float(np.mean(ics_dn)) if ics_dn else None
        by_s = m.get('by_stock', {})
        full_stocks = {k: v['correct'] / v['expected'] for k, v in by_s.items() if v['expected'] >= 20}
        if full_stocks:
            vals = sorted(full_stocks.items(), key=lambda kv: kv[1])
            m['min_stock_n20'] = float(vals[0][1])
            m['min_stock_n20_ticker'] = vals[0][0]
            m['weakest5_n20_mean'] = float(np.mean([v for _, v in vals[:5]]))
            m['weakest5_n20'] = [k for k, _ in vals[:5]]
            m['stocks_ge_75_n20'] = int(sum(1 for _, v in vals if v >= 0.75))
            m['stocks_n20_count'] = len(vals)
    return scores


def _extract_1950_multi_contract_ticks(ticks_dir: Path, night_path: Path, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Extract 15:00-19:49:59 returns for TX, ZEF (mini-elec), QFF (mini-TSMC), SXF (PHLX semi), UNF (Nasdaq-100)."""
    hist = parse_taifex_history(night_path.read_bytes())
    tx_reg = hist.loc[hist['contract'].eq('TX') & hist['session'].eq('regular')].set_index(['trade_date', 'expiry'])['close']
    te_reg = hist.loc[hist['contract'].eq('TE') & hist['session'].eq('regular')].set_index(['trade_date', 'expiry'])['close']

    records = []
    for path in sorted(ticks_dir.glob('Daily_????_??_??.zip')):
        attr = pd.to_datetime(path.stem.removeprefix('Daily_'), format='%Y_%m_%d')
        if attr not in calendar or calendar.get_loc(attr) == 0:
            continue
        anchor = calendar[calendar.get_loc(attr) - 1]
        day_str = anchor.strftime('%Y%m%d')
        with zipfile.ZipFile(path) as zf, zf.open(zf.infolist()[0]) as f:
            raw = pd.read_csv(f, encoding='cp950', usecols=['成交日期', '商品代號', '到期月份(週別)', '成交時間', '成交價格'], dtype=str)
        d = raw['成交日期'].str.strip()
        sym = raw['商品代號'].str.strip()
        exp = raw['到期月份(週別)'].str.strip()
        tm = raw['成交時間'].str.strip()
        px = pd.to_numeric(raw['成交價格'].str.strip(), errors='coerce')
        mask_day = d.eq(day_str) & tm.between('150000', '194959') & px.gt(0)

        row = {'date': anchor}
        for code in ('TX', 'ZEF', 'QFF', 'SXF', 'UNF'):
            sub_m = mask_day & sym.eq(code) & exp.str.fullmatch(r'[0-9]{6}', na=False) & exp.ge(day_str[:6])
            if not sub_m.any():
                row[f'ret_{code.lower()}'] = np.nan
                continue
            nearest = exp.loc[sub_m].min()
            s = sub_m & exp.eq(nearest)
            idx_sorted = tm.loc[s].sort_values(kind='stable').index
            p_open = float(px.loc[idx_sorted[0]])
            p_last = float(px.loc[idx_sorted[-1]])
            if code == 'TX':
                ref = tx_reg.get((anchor, nearest), np.nan)
                row['ret_tx'] = p_last / ref - 1.0 if np.isfinite(ref) and ref > 0 else np.nan
                row['ret_tx_intra_night'] = p_last / p_open - 1.0
            elif code == 'ZEF':
                ref = te_reg.get((anchor, nearest), np.nan)
                row['ret_zef'] = p_last / ref - 1.0 if np.isfinite(ref) and ref > 0 else p_last / p_open - 1.0
            else:
                # For QFF (TSMC SSF opens 17:25), SXF, UNF: measure 15:00/17:25 -> 19:49 evening drift
                row[f'ret_{code.lower()}'] = p_last / p_open - 1.0
        records.append(row)
    return pd.DataFrame(records)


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

    evening_df = build_evening_multi_contract(night_path, calendar)
    macro_df = build_extra_macro(events_path, fx_path, calendar)

    # Mandatory causal prefix audit before any fitting!
    audit_cutoffs = (
        calendar[calendar.get_loc(held['date'].min()) - 1],
        held['date'].sort_values().iloc[len(held) // 2],
        held['date'].max(),
    )
    prefix = prefix_audit_structural(usable, calendar, evening=evening_df, cutoffs=audit_cutoffs)
    if not prefix['passed']:
        raise ValueError(f'Causal prefix audit failed: {prefix}')
    print('Causal prefix audit PASSED:', prefix, flush=True)

    panel = add_structural_features(usable, calendar, evening=evening_df, extra_market=macro_df)
    targets = build_targets(maturity, calendar, symbols)
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

    # Exact verification of sealed raw labels
    held_h1 = held.loc[held['horizon'].eq(1), ['date', 'ticker', 'actual_return']].merge(
        frame[['date', 'ticker', 'return_1']], on=['date', 'ticker'], validate='one_to_one'
    )
    if not np.allclose(held_h1['actual_return'], held_h1['return_1'], atol=1e-10, rtol=0.0, equal_nan=True):
        raise ValueError('Sealed T+1 raw labels differ from replay')

    # Reference frames for paired scoring
    held_dates = pd.DatetimeIndex(sorted(held['date'].unique()))
    pos_start = calendar.get_loc(held_dates[0])
    dev_end = pos_start - max(HORIZONS)
    dev_folds = [calendar[dev_end - 126 * j: dev_end - 126 * (j - 1)] for j in range(4, 0, -1)]
    dev_ref_frames = []
    for days in dev_folds:
        sub = frame.loc[frame['date'].isin(days) & frame['ticker'].isin(TRAINING_TICKERS)]
        pieces = [
            sub[['date', 'ticker', f'return_{h}']].rename(columns={f'return_{h}': 'actual_return'}).assign(
                horizon=h, reference=1.0, reference_threshold=0.5
            )
            for h in HORIZONS
        ]
        dev_ref_frames.append(pd.concat(pieces, ignore_index=True))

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

    variants = {}
    dev_preds = {}
    hist_preds = {}
    ext_preds = {}
    transfer_preds = {}
    final_suites = {}

    for name, cfg in RECIPES.items():
        with trial(out.parent, f'structural ablation: {name}', dict(identity, recipe=name, config=cfg.__dict__)) as (tid, rec):
            fold_preds = []
            fold_scores = []
            for f_idx, days in enumerate(dev_folds):
                suite_f = fit_structural_suite(frame, calendar, days[0], cfg)
                dev_in = frame.loc[frame['date'].isin(days) & frame['ticker'].isin(TRAINING_TICKERS)].copy()
                p_dev = predict_structural_suite(suite_f, dev_in)
                fold_preds.append(p_dev)
                fold_scores.append(_score_df(p_dev, dev_ref_frames[f_idx]))

            dev_preds[name] = pd.concat(fold_preds, ignore_index=True)

            # Final fit prior to 2026-03-23 (strictly Fixed-10 mature!)
            suite_final = fit_structural_suite(frame, calendar, held_dates[0], cfg)
            final_suites[name] = suite_final

            p_hist_all = predict_structural_suite(suite_final, hist_rows)
            p_hist = held_keys.merge(p_hist_all, on=KEYS, how='left', validate='one_to_one')
            hist_preds[name] = p_hist

            p_ext_all = predict_structural_suite(suite_final, ext_rows)
            p_ext = later_keys.merge(p_ext_all, on=KEYS, how='left', validate='one_to_one')
            ext_preds[name] = p_ext

            p_tr = predict_structural_suite(suite_final, transfer_rows)
            transfer_preds[name] = p_tr

            # Score historical vs sealed_v1 AND vs always_up
            vs_sealed = _score_df(p_hist, held)
            vs_up = _score_df(p_hist, held.assign(reference=1.0, reference_threshold=0.5))
            ext_known = p_ext.loc[p_ext['target_date'].notna()].copy()
            vs_ext = _score_df(ext_known, ext_ref.loc[ext_ref['target_date'].notna()])

            # Transfer scores
            tr_scores = {}
            for sym, srows in p_tr.groupby('ticker'):
                sref = srows[[*KEYS]].assign(reference=1.0, reference_threshold=0.5)
                tr_scores[sym] = {h_s: {'accuracy': v['accuracy'], 'brier': v['brier']} for h_s, v in _score_df(srows, sref).items()}

            # Development aggregate summary (ONLY basis for model selection!)
            dev_summary = {}
            for h in HORIZONS:
                hs = str(h)
                dev_summary[hs] = dict(
                    mean_brier=float(np.mean([fs[hs]['brier'] for fs in fold_scores])),
                    mean_log_loss=float(np.mean([fs[hs]['log_loss'] for fs in fold_scores])),
                    mean_accuracy=float(np.mean([fs[hs]['accuracy'] for fs in fold_scores])),
                    mean_balanced_acc=float(np.mean([fs[hs]['balanced_accuracy'] for fs in fold_scores])),
                    mean_min_stock=float(np.mean([fs[hs]['minimum_stock_accuracy'] for fs in fold_scores])),
                    mean_weakest5=float(np.mean([fs[hs]['weakest_mean'] for fs in fold_scores])),
                    mean_rank_ic=float(np.mean([fs[hs]['rank_ic'] for fs in fold_scores if fs[hs]['rank_ic'] is not None])),
                )

            fit_params = {
                str(h): dict(
                    gamma_up=round(suite_final.horizons[h].gamma_up, 4),
                    scale_mult=round(suite_final.horizons[h].scale_mult, 4),
                    nu=suite_final.horizons[h].nu,
                    mu_shift=round(suite_final.horizons[h].mu_shift, 4),
                    climatology_w=round(suite_final.horizons[h].climatology_w, 3),
                    temperature=round(suite_final.horizons[h].temperature, 4),
                    leg_mu_weight=round(suite_final.horizons[h].leg_mu_weight, 3),
                    threshold=round(suite_final.horizons[h].threshold, 4),
                    dro_weights=suite_final.horizons[h].dro_weights,
                )
                for h in HORIZONS
            }

            summary = dict(
                trial_id=tid,
                dev_summary=dev_summary,
                historical_vs_sealed=vs_sealed,
                historical_vs_always_up=vs_up,
                extension=vs_ext,
                transfers=tr_scores,
                fit_params=fit_params,
            )
            rec.update(summary)
            variants[name] = summary
        print(
            f'[{name:26s}] DEV Brier: '
            + ' '.join(f"H{h}={variants[name]['dev_summary'][str(h)]['mean_brier']:.5f}" for h in HORIZONS)
            + ' | HIST Acc: '
            + ' '.join(f"H{h}={variants[name]['historical_vs_sealed'][str(h)]['accuracy']:.4f}" for h in HORIZONS)
            + ' | EXT Acc: '
            + ' '.join(f"H{h}={variants[name]['extension'][str(h)]['accuracy']:.4f}" for h in (1, 5, 10)),
            flush=True,
        )

    # --- BIN Redundancy-Aware Log-Odds Ensemble (top-5 per horizon strictly by Fixed-10 dev Brier!) ---
    base_names = list(variants.keys())
    bin_weights = {}
    pool_members_by_h = {}
    bin_hist_parts, bin_ext_parts, bin_dev_parts, bin_tr_parts = [], [], [], []
    for h in HORIZONS:
        hs = str(h)
        ranked_h = sorted(
            base_names,
            key=lambda n: (variants[n]['dev_summary'][hs]['mean_brier'], -variants[n]['dev_summary'][hs]['mean_weakest5'], n),
        )
        # Pick top 5 diverse experts strictly from Fixed-10 dev ranking (at most 2 per formulation)
        chosen_h = []
        form_counts = {}
        for cand_n in ranked_h:
            f_tag = RECIPES[cand_n].formulation
            if form_counts.get(f_tag, 0) < 2:
                chosen_h.append(cand_n)
                form_counts[f_tag] = form_counts.get(f_tag, 0) + 1
            if len(chosen_h) == 5:
                break
        pool_members_by_h[hs] = chosen_h
        base_dev = dev_preds[chosen_h[0]].loc[dev_preds[chosen_h[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
        mat_dev = np.column_stack([
            dev_preds[m].loc[dev_preds[m]['horizon'].eq(h)].sort_values(['date', 'ticker'])['probability_up'].to_numpy()
            for m in chosen_h
        ])
        y_dev = base_dev['actual_return'].gt(0.0).to_numpy(dtype=float)
        w_h = bin_log_odds_pool(mat_dev, y_dev, corr_penalty=0.20, l2_penalty=0.05)
        bin_weights[hs] = dict(zip(chosen_h, [round(float(x), 4) for x in w_h], strict=True))

        p_dev_ens = apply_log_odds_pool(mat_dev, w_h)
        bin_dev_parts.append(base_dev[[*KEYS, 'actual_return']].assign(probability_up=p_dev_ens, threshold=0.5))

        for src_dict, out_list in ((hist_preds, bin_hist_parts), (ext_preds, bin_ext_parts), (transfer_preds, bin_tr_parts)):
            ref0 = src_dict[chosen_h[0]].loc[src_dict[chosen_h[0]]['horizon'].eq(h)].sort_values(['date', 'ticker']).reset_index(drop=True)
            mat = np.column_stack([
                src_dict[m].loc[src_dict[m]['horizon'].eq(h)].sort_values(['date', 'ticker'])['probability_up'].to_numpy()
                for m in chosen_h
            ])
            keep = [*KEYS, 'actual_return'] + (['target_date'] if 'target_date' in ref0.columns else [])
            out_list.append(ref0[keep].assign(probability_up=apply_log_odds_pool(mat, w_h), threshold=0.5))

    bin_dev_df = pd.concat(bin_dev_parts, ignore_index=True)
    bin_hist_df = pd.concat(bin_hist_parts, ignore_index=True)
    bin_ext_df = pd.concat(bin_ext_parts, ignore_index=True)
    bin_tr_df = pd.concat(bin_tr_parts, ignore_index=True)

    with trial(out.parent, 'structural horizon-specific BIN log-odds ensemble fitted strictly on Fixed-10 dev folds', dict(identity, members=pool_members_by_h)) as (tid, rec):
        dev_ref_all = pd.concat(dev_ref_frames, ignore_index=True)
        dev_sc = _score_df(bin_dev_df, dev_ref_all)
        dev_summary = {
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
        vs_sealed = _score_df(bin_hist_df, held)
        vs_up = _score_df(bin_hist_df, held.assign(reference=1.0, reference_threshold=0.5))
        vs_ext = _score_df(bin_ext_df.loc[bin_ext_df['target_date'].notna()], ext_ref.loc[ext_ref['target_date'].notna()])
        tr_scores = {
            sym: {hs: {'accuracy': v['accuracy'], 'brier': v['brier']} for hs, v in _score_df(srows, srows[[*KEYS]].assign(reference=1.0, reference_threshold=0.5)).items()}
            for sym, srows in bin_tr_df.groupby('ticker')
        }
        summary = dict(
            trial_id=tid,
            bin_weights=bin_weights,
            dev_summary=dev_summary,
            historical_vs_sealed=vs_sealed,
            historical_vs_always_up=vs_up,
            extension=vs_ext,
            transfers=tr_scores,
        )
        rec.update(summary)
        variants['bin_ensemble'] = summary
    print(
        f"[{'bin_ensemble':26s}] DEV Brier: "
        + ' '.join(f"H{h}={variants['bin_ensemble']['dev_summary'][str(h)]['mean_brier']:.5f}" for h in HORIZONS)
        + ' | HIST Acc: '
        + ' '.join(f"H{h}={variants['bin_ensemble']['historical_vs_sealed'][str(h)]['accuracy']:.4f}" for h in HORIZONS)
        + ' | EXT Acc: '
        + ' '.join(f"H{h}={variants['bin_ensemble']['extension'][str(h)]['accuracy']:.4f}" for h in (1, 5, 10)),
        flush=True,
    )

    # --- Select best per horizon STRICTLY by Fixed-10 development Brier (tie-break weakest5) ---
    all_names = list(variants.keys())
    selection_by_horizon = {}
    price_only_names = [n for n in RECIPES if not RECIPES[n].use_evening and not RECIPES[n].use_extra_market]
    price_only_selection = {}
    for h in HORIZONS:
        hs = str(h)
        ranked = sorted(
            all_names,
            key=lambda n: (variants[n]['dev_summary'][hs]['mean_brier'], -variants[n]['dev_summary'][hs]['mean_weakest5'], n),
        )
        selection_by_horizon[hs] = ranked
        ranked_p = sorted(
            price_only_names,
            key=lambda n: (variants[n]['dev_summary'][hs]['mean_brier'], -variants[n]['dev_summary'][hs]['mean_weakest5'], n),
        )
        price_only_selection[hs] = ranked_p

    # --- Arm A: Zero-Parameter Physical Cash-Dividend Hurdle Check on Best Structural Suite ---
    best_h5_suite_name = next((n for n in selection_by_horizon['5'] if n in final_suites), 'st_decoupled_evening')
    best_h10_suite_name = next((n for n in selection_by_horizon['10'] if n in final_suites), 'st_decoupled_evening')
    cash_eval = {}
    for h, sname in ((5, best_h5_suite_name), (10, best_h10_suite_name)):
        suite_c = final_suites[sname]
        p_no_cash = held_keys.loc[held_keys['horizon'].eq(h)].merge(
            predict_structural_suite(suite_c, hist_rows).loc[lambda d: d['horizon'].eq(h)],
            on=KEYS,
            how='left',
            validate='one_to_one',
        )
        p_with_cash = held_keys.loc[held_keys['horizon'].eq(h)].merge(
            predict_structural_suite(suite_c, hist_rows, cash_yields=hist_cash_map).loc[lambda d: d['horizon'].eq(h)],
            on=KEYS,
            how='left',
            validate='one_to_one',
        )
        affected_keys = {(d, t) for (d, t, hh) in hist_cash_map if hh == h}
        is_aff = p_with_cash.apply(lambda r: (r['date'], r['ticker']) in affected_keys, axis=1)
        ref_no_cash = p_no_cash[[*KEYS, 'probability_up', 'threshold']].rename(
            columns={'probability_up': 'reference', 'threshold': 'reference_threshold'}
        )
        cash_eval[str(h)] = dict(
            evidence='retrospective_effective_date_proxy',
            base_suite=sname,
            event_slots=int(is_aff.sum()),
            all_vs_sealed=_score_df(p_with_cash, held.loc[held['horizon'].eq(h)])[str(h)],
            all_vs_no_cash=_score_df(p_with_cash, ref_no_cash)[str(h)],
            affected_vs_no_cash=_score_df(p_with_cash.loc[is_aff], ref_no_cash.loc[is_aff])[str(h)],
        )

    # --- Arm B: 19-Day October 19:50 Multi-Contract TAIFEX Tick Replay ---
    tick_df = _extract_1950_multi_contract_ticks(args.ticks, night_path, calendar)
    tick_dates = pd.DatetimeIndex(sorted(tick_df['date'].unique()))
    tick_rows = ext_rows.loc[ext_rows['date'].isin(tick_dates)].merge(tick_df, on='date', how='left', validate='many_to_one')
    tick_meta = tick_rows[['date', 'ticker', 'f_beta_overnight', 'f_beta_shrunk', 'f_beta_sector', 'f_tick_pct', 'f_overnight_vol_20', 'f_volatility_20', 'ret_tx', 'ret_tx_intra_night', 'ret_zef', 'ret_qff', 'ret_sxf', 'ret_unf']].copy()
    tick_eval = dict(evidence='historical_exchange_time_replay', sessions=len(tick_dates), by_base={})

    for base_name in ('ordered_3class_evening_zero_shift', 'st_evening_zero_shift', 'ordered_3class_price_zero_shift'):
        base_suite = final_suites[base_name]
        base_tick_pred = later_keys.loc[later_keys['date'].isin(tick_dates)].merge(
            predict_structural_suite(base_suite, tick_rows), on=KEYS, how='left', validate='one_to_one'
        )
        t1_base = base_tick_pred.loc[base_tick_pred['horizon'].eq(1)].merge(tick_meta, on=['date', 'ticker'], validate='one_to_one')
        t1_ref = t1_base[[*KEYS, 'probability_up', 'threshold']].rename(columns={'probability_up': 'reference', 'threshold': 'reference_threshold'})
        sig1 = horizon_vol_scale(t1_base, 1)
        fit1 = base_suite.horizons[1]
        beta_on = t1_base['f_beta_overnight'].fillna(1.0).clip(0.0, 2.2).to_numpy()
        beta_sec = t1_base['f_beta_sector'].fillna(0.0).clip(-1.5, 1.5).to_numpy()
        ret_tx = t1_base['ret_tx_intra_night'].fillna(0.0).to_numpy() if RECIPES[base_name].use_evening else t1_base['ret_tx'].fillna(0.0).to_numpy()
        raw_zef = t1_base['ret_zef'].to_numpy(dtype=float)
        ret_zef = np.where(np.isfinite(raw_zef), raw_zef, t1_base['ret_tx'].fillna(0.0).to_numpy())
        ret_qff = t1_base['ret_qff'].fillna(0.0).to_numpy()
        ret_us_semi = 0.5 * t1_base['ret_sxf'].fillna(0.0).to_numpy() + 0.5 * t1_base['ret_unf'].fillna(0.0).to_numpy()
        is_2330 = t1_base['ticker'].eq('2330').to_numpy()
        base_odds = logit(np.clip(t1_base['probability_up'].to_numpy(), 1e-6, 1.0 - 1e-6))

        overlays = {
            'tx_only_1950': beta_on * np.clip(ret_tx, -0.03, 0.03),
            'tx_plus_sector_zef_1950': beta_on * np.clip(ret_tx, -0.03, 0.03) + 0.35 * beta_sec * np.clip(ret_zef - t1_base['ret_tx'].fillna(0.0).to_numpy(), -0.02, 0.02),
            'tx_plus_qff_us_semi_1950': (
                beta_on * (0.75 * np.clip(ret_tx, -0.03, 0.03) + 0.25 * np.clip(ret_us_semi, -0.03, 0.03))
                + 0.35 * beta_sec * np.clip(ret_zef - t1_base['ret_tx'].fillna(0.0).to_numpy(), -0.02, 0.02)
                + np.where(is_2330, 0.50 * np.clip(ret_qff, -0.03, 0.03), 0.0)
            ),
        }
        arm_scores = {}
        for oname, dmu in overlays.items():
            z_shift = np.clip(dmu / np.maximum(sig1 * fit1.scale_mult, 0.004), -2.5, 2.5)
            p_new = expit(base_odds + 1.45 * z_shift)
            cand = t1_base[[*KEYS, 'actual_return', 'threshold']].assign(probability_up=p_new)
            arm_scores[oname] = _score_df(cand, t1_ref)['1']
        t5_base = base_tick_pred.loc[base_tick_pred['horizon'].eq(5) & base_tick_pred['actual_return'].notna()].merge(
            tick_meta, on=['date', 'ticker'], validate='one_to_one'
        )
        if not t5_base.empty:
            t5_ref = t5_base[[*KEYS, 'probability_up', 'threshold']].rename(columns={'probability_up': 'reference', 'threshold': 'reference_threshold'})
            sig5 = horizon_vol_scale(t5_base, 5)
            dmu5 = t5_base['f_beta_overnight'].fillna(1.0).clip(0.0, 2.2).to_numpy() * np.clip(t5_base['ret_tx'].fillna(0.0).to_numpy(), -0.03, 0.03)
            p5_new = expit(logit(np.clip(t5_base['probability_up'].to_numpy(), 1e-6, 1.0 - 1e-6)) + 1.45 * np.clip(dmu5 / np.maximum(sig5, 0.008), -1.5, 1.5))
            arm_scores['t5_propagation'] = _score_df(t5_base[[*KEYS, 'actual_return', 'threshold']].assign(probability_up=p5_new), t5_ref)['5']
        tick_eval['by_base'][base_name] = arm_scores

    # Save best models & predictions
    best_models = {hs: final_suites[next((n for n in selection_by_horizon[hs] if n in final_suites), 'st_decoupled_evening')] for hs in selection_by_horizon}
    joblib.dump(dict(models=best_models, bin_weights=bin_weights, pool_members_by_h=pool_members_by_h), out / 'best_models.joblib')
    all_hist = pd.concat(
        [*(df.assign(recipe=n) for n, df in hist_preds.items()), bin_hist_df.assign(recipe='bin_ensemble')],
        ignore_index=True,
    )
    all_hist.to_parquet(out / 'historical_predictions.parquet', index=False)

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
        development_folds=[(str(d[0].date()), str(d[-1].date())) for d in dev_folds],
        historical_dates=(str(held_dates[0].date()), str(held_dates[-1].date())),
        extension_dates=(str(ext_dates[0].date()), str(ext_dates[-1].date())),
        selection_by_horizon=selection_by_horizon,
        price_only_selection=price_only_selection,
        bin_weights=bin_weights,
        variants=variants,
        cash_physical_hurdle=cash_eval,
        tick_1950_multi_contract=tick_eval,
    )
    _write_json(out / 'report.json', report)
    print('\n=== DONE! Top Dev-Selected Model Per Horizon ===')
    for hs in ('1', '5', '10', '30'):
        top3 = selection_by_horizon[hs][:3]
        print(f'  T+{hs:2s}: top3={top3}')
    print('Report written to:', out / 'report.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=Path('artifacts/opening-horizons-20261203-v3'))
    parser.add_argument('--official-bars', type=Path, default=Path('artifacts/opening-horizons-inputs-20261203/twse'))
    parser.add_argument('--ticks', type=Path, default=Path('artifacts/opening-gap-20261120-v1/taifex-samples'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(args)


if __name__ == '__main__':
    main()
