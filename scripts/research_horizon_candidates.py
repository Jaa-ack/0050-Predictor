"""Run matched 20:00 research on the frozen historical roster and later replay dates."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from scripts.freeze_horizon_weight_paper import verified_input
from scripts.research_opening_horizons import load_input
from scripts.research_opening_roster_replay import grids, review
from twquant.direction_audit import load_membership_snapshot
from twquant.horizon_next.features import build_panel, prefix_audit
from twquant.horizon_next.models import Scaler
from twquant.horizon_next.operations import RUNTIME, source_sha
from twquant.horizon_next.research import _reference
from twquant.horizon_next.validation import KEYS, fixed_rows, grid, mature_before, paired_scores, trial
from twquant.horizon_weight_study import _brier_interval, calibration_terms, direction_cutoff
from twquant.opening_gap import _sha, _write_json
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


MARKET = ('f_market_return_1', 'f_market_return_5', 'f_market_return_20',
          'f_market_breadth', 'f_market_volatility_rank')
PRICE = (*MARKET, 'f_return_1', 'f_return_5', 'f_return_20', 'f_gap', 'f_intraday',
         'f_volatility_20', 'f_range', 'f_rvol_20', 'f_close_location')
RELATIVE = (*PRICE, 'f_beta_60', 'f_residual_return_1', 'f_residual_return_5',
            'f_residual_return_20', 'f_normalized_return_5', 'f_normalized_return_20')


@dataclass(frozen=True)
class Recipe:
    columns: tuple
    family: str = 'logistic'


# The ordering and controls are fixed before any external row is scored.
RECIPES = {
    'market_logistic': Recipe(MARKET),
    'price_logistic': Recipe(PRICE),
    'relative_logistic': Recipe(RELATIVE),
    'relative_shared': Recipe(RELATIVE, 'shared'),
    'relative_full_pool': Recipe(RELATIVE, 'full_pool'),
    'relative_shallow_tree': Recipe(RELATIVE, 'tree'),
    'relative_return': Recipe(RELATIVE, 'return'),
}
CONTROLS = dict(market_logistic='price_logistic', price_logistic='market_logistic',
                relative_logistic='price_logistic', relative_shared='relative_logistic',
                relative_full_pool='relative_logistic', relative_shallow_tree='relative_logistic',
                relative_return='relative_logistic')


def chronological_split(rows, calendar, test_start, counts=(756, 126, 126)):
    """Give every horizon the same time boundaries before fitting jointly."""
    core = fixed_rows(rows)
    boundary = calendar.get_loc(test_start)
    reversed_blocks = []
    for count in reversed(counts):
        stop = boundary - max(HORIZONS)
        start = stop - count
        if start < 0:
            raise ValueError('Insufficient archive before the shared fit boundary')
        block = fixed_rows(core.loc[core.date.isin(calendar[start:stop]) & mature_before(core, calendar[boundary])])
        if set(block.horizon) != set(HORIZONS):
            raise ValueError('Every stage requires all four mature horizons')
        reversed_blocks.append(block)
        boundary = start
    return tuple(reversed(reversed_blocks))


def _core(rows):
    return fixed_rows(rows.loc[rows.actual_return.notna()])


def _joint_design(values, horizons, family):
    indicators = np.equal.outer(horizons, HORIZONS).astype(float)
    if family == 'full_pool':
        return np.column_stack((values, indicators[:, 1:]))
    deviations = (.5 * values[:, None, :] * indicators[:, :, None]).reshape(len(values), -1)
    return np.column_stack((values, indicators[:, 1:], deviations))


def _volatility_scale(rows):
    return rows.f_volatility_20.fillna(.02).clip(lower=.005).to_numpy() * np.sqrt(rows.horizon.to_numpy())


@dataclass
class StudyFit:
    family: str
    fits: dict
    corrections: dict

    def raw(self, rows):
        if self.family in ('shared', 'full_pool'):
            scaler, estimator = self.fits['all']
            design = _joint_design(scaler.transform(rows), rows.horizon.to_numpy(), self.family)
            return estimator.predict_proba(design)[:, 1]
        probability = np.empty(len(rows))
        for horizon, indexes in rows.groupby('horizon', sort=False).indices.items():
            part = rows.iloc[indexes]
            scaler, estimator = self.fits[horizon]
            design = scaler.transform(part)
            if self.family == 'return':
                residuals = self.corrections[horizon]
                negatives = np.searchsorted(residuals, -estimator.predict(design), side='right')
                probability[indexes] = (len(residuals) - negatives + 1) / (len(residuals) + 2)
            else:
                probability[indexes] = estimator.predict_proba(design)[:, 1]
        return probability

    def predict(self, rows):
        raw = self.raw(rows)
        if self.family == 'return':
            return raw
        offsets = rows.horizon.map(self.corrections).to_numpy()
        return expit(logit(np.clip(raw, 1e-6, 1 - 1e-6)) + offsets)


def fit_recipe(train, calibration, recipe):
    train, calibration = _core(train), _core(calibration)
    model = StudyFit(recipe.family, {}, {})
    if recipe.family in ('shared', 'full_pool'):
        scaler = Scaler.fit(train[list(recipe.columns)])
        design = _joint_design(scaler.transform(train), train.horizon.to_numpy(), recipe.family)
        classifier = LogisticRegression(C=.1, max_iter=300).fit(design, train.actual_return.gt(0))
        model.fits['all'] = (scaler, classifier)
    else:
        for horizon, rows in train.groupby('horizon', sort=True):
            scaler = Scaler.fit(rows[list(recipe.columns)])
            design = scaler.transform(rows)
            if recipe.family == 'return':
                scaled = (rows.actual_return.to_numpy() / _volatility_scale(rows)).clip(-6, 6)
                estimator = Ridge(alpha=30).fit(design, scaled)
            else:
                estimator = (HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=7,
                             min_samples_leaf=80, l2_regularization=8, early_stopping=False, random_state=20261204)
                             if recipe.family == 'tree' else LogisticRegression(C=.1, max_iter=300))
                estimator.fit(design, rows.actual_return.gt(0))
            model.fits[horizon] = (scaler, estimator)
    for horizon, rows in calibration.groupby('horizon', sort=True):
        if recipe.family == 'return':
            scaler, estimator = model.fits[horizon]
            residual = rows.actual_return.to_numpy() / _volatility_scale(rows) - estimator.predict(scaler.transform(rows))
            model.corrections[horizon] = np.sort(residual)
        else:
            model.corrections[horizon] = calibration_terms(model.raw(rows), rows.actual_return.gt(0), 'offset')[1]
    return model


def _predict(model, selection, rows):
    thresholds = {int(h): direction_cutoff(part, model.predict(part), 'balanced')
                  for h, part in selection.groupby('horizon')}
    return rows[[*KEYS, 'actual_return', 'target_date']].assign(
        candidate=model.predict(rows), candidate_threshold=rows.horizon.map(thresholds))


def night_overlays(rows):
    """Fixed signed and magnitude rules. The October archive supplies evaluation only."""
    base = rows.base.to_numpy()
    odds = logit(np.clip(base, 1e-6, 1 - 1e-6))
    beta = rows.f_beta_60.fillna(1).clip(0, 2)
    outputs = {}
    for name in ('early', 'late'):
        returns = rows[name]
        magnitude = (returns / .005).clip(-2, 2)
        for rule, shift in [('sign', np.sign(returns)), ('continuous', magnitude), ('beta', magnitude * beta)]:
            outputs[f'{name}_{rule}'] = np.where(returns.notna(), expit(odds + .2 * shift), base)
    return pd.DataFrame(outputs, index=rows.index)


def _matched(candidate, reference):
    return candidate.merge(reference[[*KEYS, 'candidate', 'candidate_threshold']].rename(columns={
        'candidate': 'reference', 'candidate_threshold': 'reference_threshold'}),
        how='left', on=KEYS, validate='one_to_one')


def _scored(match):
    scores = paired_scores(match)
    for horizon, rows in match.groupby('horizon'):
        if scores[str(horizon)]['probability_common']:
            scores[str(horizon)]['brier_interval'] = _brier_interval(rows, horizon)
    return scores


def _evaluation_inputs(args, manifest, held, prices, maturity, calendar):
    roster_path = verified_input(manifest, '/membership.json', 'inputs')
    roster = load_membership_snapshot(roster_path)
    changes = [review(verified_input(manifest, f'/{number}.json', 'inputs')) for number in ('424', '450')]
    later_days = calendar[(calendar > held.date.max()) & (calendar <= pd.Timestamp(roster['as_of']))]
    later = grid({str(day.date()): tickers for day, tickers in grids(later_days, roster['tickers'], changes).items()})
    held_keys = grid({str(day.date()): rows.ticker.unique() for day, rows in held.groupby('date')})
    if len(held_keys) != 126 * 200 or set(map(tuple, held_keys.to_numpy())) != set(map(tuple, held[KEYS].to_numpy())):
        raise ValueError('Unexpected sealed 126 × 50 × 4 historical roster')
    symbols = sorted(set(held.ticker) | set(later.ticker) | set(DEFAULT_EVALUATION_TICKERS) | set(TRAINING_TICKERS))
    usable = prices.loc[prices.ticker.isin(symbols)].assign(warmup=True)

    def build(available):
        return build_panel(available, calendar[calendar <= available.date.max()], adjusted=False)

    cutoffs = (calendar[calendar.get_loc(held.date.min()) - 1], held.date.sort_values().iloc[len(held)//2], held.date.max())
    audit = prefix_audit(usable, build, cutoffs)
    if not audit['passed']:
        raise ValueError('The causal feature prefix changed after later dates were included')
    panel = build(usable)
    targets = build_targets(maturity, calendar, symbols)
    pieces = [targets[['date', 'ticker', f'return_{h}', f'target_date_{h}', f'label_available_at_{h}']].rename(
        columns={f'return_{h}': 'actual_return', f'target_date_{h}': 'target_date',
                 f'label_available_at_{h}': 'label_available_at'}).assign(horizon=h) for h in HORIZONS]
    data = pd.concat(pieces, ignore_index=True).merge(panel[['date', 'ticker', *RELATIVE]],
        on=['date', 'ticker'], how='left', validate='many_to_one')
    history = held_keys.merge(data, on=KEYS, validate='one_to_one')
    checked = history.merge(held[[*KEYS, 'actual_return']], on=KEYS, validate='one_to_one', suffixes=('', '_sealed'))
    if not np.allclose(checked.actual_return, checked.actual_return_sealed, atol=1e-10, rtol=0, equal_nan=True):
        raise ValueError('A sealed raw-opening outcome differs from the replay')
    extension = later.merge(data, on=KEYS, how='left', validate='one_to_one')
    transfers = data.loc[data.ticker.isin(DEFAULT_EVALUATION_TICKERS) & data.date.isin(held.date.unique())]
    return data, history, extension, transfers, audit


def run(args):
    out = args.out.resolve()
    if out.exists() or not out.is_relative_to(RUNTIME) or out == RUNTIME:
        raise ValueError('Choose a new private result directory below artifacts/horizon-next')
    held, manifest = _reference(args.baseline)
    inputs = SimpleNamespace(history=verified_input(manifest, 'response_lag2.parquet', 'inputs'),
                            transfer_bars=verified_input(manifest, '/roster-transfer-', 'inputs'),
                            calendar=verified_input(manifest, 'retrospective_sessions.csv', 'inputs'),
                            official_bars=args.official_bars)
    code_sha, runner_sha = source_sha(), _sha(__file__)
    prices, maturity, calendar, receipts, check = load_input(inputs)
    if {str(day): info['sha256'] for day, info in receipts.items()} != {
            day: info['sha256'] for day, info in manifest['official_sources'].items()}:
        raise ValueError('Official price archive differs from the seal')
    data, history, extension, transfers, causal = _evaluation_inputs(args, manifest, held, prices, maturity, calendar)
    position = calendar.get_loc(history.date.min())
    end = position - max(HORIZONS)
    development_days = [calendar[end - 126 * j:end - 126 * (j - 1)] for j in range(4, 0, -1)]
    development = [data.loc[data.ticker.isin(TRAINING_TICKERS) & data.date.isin(days)] for days in development_days]
    blocks = [chronological_split(data, calendar, days[0]) for days in (*development_days, [history.date.min()])]
    inputs_checked = dict(source_sha256=code_sha, runner_sha256=runner_sha,
                          baseline_sha256=_sha(args.baseline/'predictions.parquet'), raw_label='open_gt_original_close',
                          training=TRAINING_TICKERS, test=manifest['final_dates'], evidence='historical_reconstruction')
    out.mkdir(mode=0o700, parents=True)
    forecasts, models, variants, development_outputs = {}, {}, {}, {}
    for name, recipe in RECIPES.items():
        with trial(out.parent, f'{name} paired to {CONTROLS[name]} with fixed-ten-only fits',
                   dict(inputs_checked, recipe=recipe.__dict__, reference=CONTROLS[name])) as (ident, result):
            evaluations = []
            for (train, calibration, selection), rows in zip(blocks[:4], development, strict=True):
                fitted = fit_recipe(train, calibration, recipe)
                evaluations.append(_predict(fitted, selection, rows))
            development_outputs[name] = evaluations
            train, calibration, selection = blocks[-1]
            model = fit_recipe(train, calibration, recipe)
            models[name] = model.__dict__
            forecasts[name] = {kind: _predict(model, selection, rows) for kind, rows in
                               [('historical', history), ('extension', extension), ('transfer', transfers)]}
            result.update(trial_id=ident, fixed_ten_development_slots=sum(map(len, evaluations)))
            variants[name] = dict(result)
        print(name, 'fit and replay complete', flush=True)
    development_scores = {}
    for name in RECIPES:
        development_scores[name] = [_scored(_matched(a, b)) for a, b in zip(
            development_outputs[name], development_outputs[CONTROLS[name]], strict=True)]
    choices = {str(h): sorted(RECIPES, key=lambda name: (
        np.mean([fold[str(h)]['brier'] for fold in development_scores[name]]),
        -np.mean([fold[str(h)]['weakest_mean'] for fold in development_scores[name]]), name)) for h in HORIZONS}
    for name in RECIPES:
        pair = forecasts[name]['historical'].merge(held[[*KEYS, 'reference', 'reference_threshold']],
            on=KEYS, validate='one_to_one')
        control = CONTROLS[name]
        ext = forecasts[name]['extension']
        ext_match = _matched(ext, forecasts[control]['extension'])
        transfer = _matched(forecasts[name]['transfer'], forecasts['price_logistic']['transfer'])
        variants[name].update(development=development_scores[name], against_sealed=_scored(pair),
            historical=_scored(_matched(forecasts[name]['historical'], forecasts[control]['historical'])),
            extension_expected=ext.groupby('horizon').size().to_dict(),
            extension_horizons=_scored(ext_match.loc[ext_match.target_date.notna()]),
            transfer={ticker: paired_scores(rows) for ticker, rows in transfer.groupby('ticker')})
    rows = [rows.assign(recipe=name, window=window) for name, blocks in forecasts.items() for window, rows in blocks.items()]
    pd.concat(rows, ignore_index=True).to_parquet(out/'predictions.parquet', index=False)
    joblib.dump(models, out/'models.joblib')
    if code_sha != source_sha() or runner_sha != _sha(__file__):
        raise ValueError('Research code changed while fitting')
    summary = dict(evidence='historical_reconstruction', actual_issue_days=0, code_sha256=code_sha,
                   runner_sha256=runner_sha, model_sha256=_sha(out/'models.joblib'), prefix_audit=causal,
                   forecasts_sha256=_sha(out/'predictions.parquet'), official_price_check=check,
                   training_tickers=TRAINING_TICKERS, selection=choices, variants=variants,
                   development_dates=[(str(days[0].date()), str(days[-1].date())) for days in development_days],
                   extension_dates=(str(extension.date.min().date()), str(extension.date.max().date())))
    _write_json(out/'report.json', summary)
    print(json.dumps({'selection': choices, 'prefix_audit': causal['passed']}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('baseline', 'official-bars', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(args)


if __name__ == '__main__':
    main()
