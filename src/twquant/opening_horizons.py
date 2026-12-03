"""Post-close forecasts of four independently scored future opening directions."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .features import _timestamps
from .opening_gap import (LOCAL, MIN_OPTIONAL_DATES, OpeningGapModel, _factor_rank,
                          _fit_source_fusion, _linear_estimator, _metrics, _paired_hits, _sessions)
from .universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


HORIZONS = (1, 5, 10, 30)
DECISION = pd.Timedelta(hours=20)
PRICE = ('f_return_1', 'f_return_5', 'f_return_10', 'f_return_20', 'f_return_30', 'f_return_60',
         'f_gap', 'f_intraday', 'f_range', 'f_close_location', 'f_rvol_20',
         'f_volatility_20', 'f_volatility_60', 'f_rsi_14', 'f_beta_60',
         'f_market_return_1', 'f_market_return_5', 'f_market_return_20')
GROUPS = {
    'price': PRICE,
    'us': ('f_ext_fmp_spy_return1', 'f_ext_fmp_nvda_return1', 'f_ext_fred_VIXCLS'),
    'adr': ('f_issuer_adr_excess',),
    'night': ('f_tx_completed_night_return', 'f_tx_completed_night_range'),
    'fx': ('f_prior_usdtwd_return',),
    'flow': ('f_flow_foreign_imbalance', 'f_flow_foreign_mean5',
             'f_flow_trust_imbalance', 'f_flow_trust_mean5'),
}
SELECTABLE = ('training_prior', 'price_linear', 'multi_linear', 'source_weighted', 'multi_tree')


def decision_time(day):
    return pd.Timestamp(day).tz_localize(LOCAL).tz_convert('UTC') + DECISION


def build_targets(prices, calendar, symbols, *, horizons=HORIZONS):
    """Use calendar endpoints even when a security did not trade at either end."""
    days = _sessions(calendar)
    names = ('date', 'ticker', 'open', 'close', 'adj_close', 'volume', 'available_at')
    bars = prices.loc[prices.ticker.isin(symbols), list(names)].copy()
    bars['date'] = pd.to_datetime(bars.date).astype('datetime64[ns]')
    bars['available_at'] = _timestamps(bars.available_at, 'available_at', allow_missing=True)
    index = pd.MultiIndex.from_product([days, symbols], names=['date', 'ticker'])
    grid = bars.set_index(['date', 'ticker']).reindex(index).reset_index()
    result = grid[['date', 'ticker']].copy()
    result['decision_ts'] = result.date.dt.tz_localize(LOCAL).dt.tz_convert('UTC') + DECISION
    # IX0001 is a non-tradable diagnostic and may have no reported volume.
    observed = grid.volume.gt(0) | grid.ticker.eq('IX0001')
    valid_anchor = observed & grid.close.gt(0) & grid.available_at.le(result.decision_ts)
    result['reference_close'] = grid.close.where(valid_anchor)
    adj_anchor = grid.adj_close.where(valid_anchor & grid.adj_close.gt(0))
    grid['valid_open'] = grid.open.where(observed & grid.open.gt(0))
    grid['adjusted_open'] = (grid.valid_open * grid.adj_close / grid.close).where(
        grid.adj_close.gt(0) & grid.close.gt(0))
    by_stock = grid.groupby('ticker', sort=False)
    for h in horizons:
        maturity = by_stock.available_at.shift(-h)
        later = by_stock.valid_open.shift(-h).where(maturity.gt(result.decision_ts))
        result[f'target_date_{h}'] = grid.date.map(pd.Series(days, index=days).shift(-h))
        result[f'return_{h}'] = later / result.reference_close - 1
        result[f'adjusted_return_{h}'] = by_stock.adjusted_open.shift(-h).where(later.notna()) / adj_anchor - 1
        result[f'label_available_at_{h}'] = maturity.where(result[f'return_{h}'].notna())
    return result


def fold_samples(frame, calendar, test_days, horizon, *, training_days=756, calibration_days=126):
    """Isolate mature fixed-ten train, probability calibration, and selection blocks."""
    core = frame.loc[frame.ticker.isin(TRAINING_TICKERS)].rename(columns={
        f'return_{horizon}': 'actual_return', f'label_available_at_{horizon}': 'label_available_at'})

    def before(boundary, count):
        end = calendar.get_loc(boundary) - horizon
        if end < count:
            raise ValueError('Insufficient market sessions for the purged split')
        window = calendar[end - count:end]
        mature = core.date.isin(window) & core.label_available_at.lt(decision_time(boundary))
        return window, core.loc[mature & core.actual_return.notna()].copy()

    selection_dates, selection = before(test_days[0], calibration_days // 2)
    calibration_dates, calibration = before(selection_dates[0], calibration_days - len(selection_dates))
    _, train = before(calibration_dates[0], training_days)
    for part in (train, calibration, selection):
        if set(part.ticker) != set(TRAINING_TICKERS):
            raise ValueError('Missing mature fixed-ten labels in a fitting stage')
    return train, calibration, selection


@dataclass
class ProbabilityModel:
    base: OpeningGapModel
    calibrator: object = None

    @staticmethod
    def log_odds(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict(self, rows):
        p = self.base.predict(rows)
        if self.calibrator is None:
            return p
        calibrated = self.calibrator.predict_proba(self.log_odds(p))[:, 1]
        return np.where(rows.reindex(columns=self.base.columns).notna().any(axis=1), calibrated, p)


def fit_candidates(train, calibration):
    y = train.actual_return.gt(0)
    prior = float(y.mean())
    if y.nunique() != 2:
        raise ValueError('Training requires both opening directions')
    candidates = {'training_prior': ProbabilityModel(OpeningGapModel('training_prior', prior, ()))}
    groups = {g: tuple(c for c in columns if train.loc[train[c].notna(), 'date'].nunique() >= MIN_OPTIONAL_DATES)
              for g, columns in GROUPS.items()}
    price = groups['price']
    if not price:
        raise ValueError('Missing eligible price features')
    full = tuple(c for members in groups.values() for c in members)
    variants = {'price_linear': price, 'multi_linear': full, 'multi_tree': full}
    for group, members in groups.items():
        if group != 'price' and members:
            removed = set(members)
            variants['plus_' + group] = (*price, *members)
            variants['without_' + group] = tuple(c for c in full if c not in removed)

    cache = {}
    for name, columns in variants.items():
        tree = name == 'multi_tree'
        key = (tree, columns)
        if key not in cache:
            estimator = (HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=11,
                         min_samples_leaf=70, l2_regularization=4., early_stopping=False, random_state=42)
                         if tree else _linear_estimator())
            cache[key] = estimator.fit(train[list(columns)], y)
        candidates[name] = ProbabilityModel(OpeningGapModel(name, prior, columns, cache[key]))
    fusion = _fit_source_fusion(train, prior, set(), groups=groups)
    if fusion is not None:
        candidates['source_weighted'] = ProbabilityModel(fusion)
    labels = calibration.actual_return.gt(0)
    for model in candidates.values():
        if not model.base.columns:
            continue
        ready = calibration[list(model.base.columns)].notna().any(axis=1)
        if labels[ready].nunique() != 2:
            continue
        p = model.base.predict(calibration.loc[ready])
        if np.ptp(p) > 1e-8:
            fitted = LogisticRegression(C=1., max_iter=300).fit(model.log_odds(p), labels[ready])
            if fitted.coef_[0, 0] > 0:
                model.calibrator = fitted
    return candidates, groups


def binary_values(values, threshold):
    return values.ge(threshold).astype(float).where(values.between(0, 1))


def score_forecast(rows, column='probability_up', threshold=.5):
    probabilities = rows[column]
    valid = probabilities.between(0, 1)
    known = rows.actual_return.notna()
    outcome = rows.actual_return.gt(0)
    votes = binary_values(probabilities, threshold)
    correct = valid & known & votes.eq(outcome)
    table = pd.DataFrame({'ticker': rows.ticker, 'correct': correct}).groupby('ticker').correct.agg(['sum', 'count'])
    result = _metrics(rows.assign(probability_up=votes), table.index)
    measured = known & valid
    result['brier'] = float(((probabilities[measured] - outcome[measured]) ** 2).mean()) if measured.any() else None
    recall = list(result['recall'].values())
    result['balanced_accuracy'] = float(np.mean(recall)) if all(v is not None for v in recall) else None
    result['by_stock'] = {s: dict(correct=int(row['sum']), expected=int(row['count']))
                          for s, row in table.iterrows()}
    return result


def choose_dual_recall(selection, probabilities):
    """Look for a useful two-sided direction cutoff using fixed-ten selection scores."""
    choices = []
    for name, p in probabilities.items():
        if name == 'training_prior' or np.ptp(p) <= 1e-8:
            continue
        trial = selection.assign(signal=p)
        for threshold in np.unique(np.r_[.5, np.quantile(p, [.15, .25, .35, .45, .55, .65, .75, .85])]):
            score = score_forecast(trial, 'signal', float(threshold))
            if all(hit is not None and hit > 0 for hit in score['recall'].values()):
                choices.append((name, float(threshold), score))
    if not choices:
        score = score_forecast(selection.assign(probability_up=probabilities['training_prior']))
        return 'training_prior', .5, score

    def key(candidate):
        _, threshold, score = candidate
        coverage, minimum, accuracy, neg_brier = _factor_rank(score)
        return coverage, minimum, score['balanced_accuracy'], accuracy, neg_brier, -abs(threshold - .5)
    return max(choices, key=key)


def compare(rows):
    baseline = rows.control_training_prior
    options = {'selected': 'probability_up', **{c.removeprefix('control_'): c for c in rows.filter(regex='^control_')}}
    scores = {}
    for name, col in options.items():
        threshold = rows.dual_recall_threshold if name == 'dual_recall' else .5
        direction = rows.assign(probability_up=binary_values(rows[col], threshold))
        result = scores[name] = dict(
            score=score_forecast(rows, col, threshold),
            paired_to_training_prior=_paired_hits(direction, baseline),
            paired_to_always_up=_paired_hits(direction, rows.control_always_up))
        if name.startswith(('plus_', 'without_')):
            reference = rows.control_price_linear if name.startswith('plus_') else rows.control_multi_linear
            result['paired_ablation'] = _paired_hits(direction, reference)
    return scores


def paired_date_blocks(rows, horizon, reference, *, candidate='probability_up', threshold=.5, draws=1000):
    """Preserve both cross-stock dependence and nearby overlapping outcomes."""
    known = rows.actual_return.notna()
    above = rows.actual_return.gt(0)
    def correct(values, cutoff):
        return (known & values.between(0, 1) & values.ge(cutoff).eq(above)).astype(float)
    delta = correct(rows[candidate], threshold) - correct(rows[reference], .5)
    by_day = delta.groupby(rows.date).mean().to_numpy()
    n = len(by_day)
    block = max(horizon, 5)
    rng = np.random.default_rng(20261203)
    starts = rng.integers(n, size=(draws, (n + block - 1) // block, 1))
    indices = ((starts + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    lower, upper = np.quantile(by_day[indices].mean(axis=1), [.025, .975])
    return dict(delta=float(by_day.mean()), lower=float(lower), upper=float(upper), block_days=block,
                draws=draws, approximate_nonoverlap_windows=n / block)


def run_backtest(frame, calendar, rosters, *, development_blocks=6):
    """Backtest recent fixed-ten folds and one common 50-stock historical holdout."""
    final_days = _sessions(sorted(rosters))
    if len(final_days) != 126 or any(len(roster) != 50 for roster in rosters.values()):
        raise ValueError('The final research grid requires 126 days with 50 stocks per day')
    ending = calendar.get_loc(final_days[-1])
    starting = calendar.get_loc(final_days[0])
    if not final_days.equals(calendar[starting:ending + 1]) or len(calendar) <= ending + max(HORIZONS):
        raise ValueError('Final days must be consecutive with all target sessions observable')
    development_end = starting - max(HORIZONS)
    first_development = development_end - development_blocks * len(final_days)
    if first_development < 0:
        raise ValueError('Insufficient development sessions before the holdout')
    blocks = [(calendar[i:i + len(final_days)], 'development') for i in
              range(first_development, development_end, len(final_days))]
    blocks.append((final_days, 'final'))
    final_keys = pd.MultiIndex.from_tuples([(d, s) for d, members in rosters.items() for s in members],
                                          names=['date', 'ticker'])
    in_basket = pd.MultiIndex.from_frame(frame[['date', 'ticker']]).isin(final_keys)
    scores, outputs, models = {}, [], {}
    with threadpool_limits(limits=1):
        for h in HORIZONS:
            folds, forecasts = [], []
            for test_days, phase in blocks:
                train, calibration, selection = fold_samples(frame, calendar, test_days, h)
                candidates, groups = fit_candidates(train, calibration)
                probabilities = {name: candidates[name].predict(selection) for name in SELECTABLE if name in candidates}
                selection_scores = {name: score_forecast(selection.assign(probability_up=p))
                                    for name, p in probabilities.items()}
                selected = max(selection_scores, key=lambda name: _factor_rank(selection_scores[name]))
                alternate, threshold, alternate_score = choose_dual_recall(selection, probabilities)
                core_or_final = (*TRAINING_TICKERS, *DEFAULT_EVALUATION_TICKERS) if phase == 'final' else TRAINING_TICKERS
                test = frame.loc[frame.date.isin(test_days) & (frame.ticker.isin(core_or_final) |
                                                              (in_basket & (phase == 'final')))]
                out = test[['date', 'ticker', 'decision_ts', 'reference_close', f'target_date_{h}',
                            f'return_{h}', f'adjusted_return_{h}', f'label_available_at_{h}']].copy()
                out.columns = ['date', 'ticker', 'decision_ts', 'reference_close', 'target_date',
                               'actual_return', 'adjusted_return', 'label_available_at']
                out['phase'] = phase
                out['horizon'] = h
                out['model'] = selected
                out['in_basket'] = pd.MultiIndex.from_frame(out[['date', 'ticker']]).isin(final_keys)
                out['control_always_up'] = 1.
                out['control_always_not_up'] = 0.
                for name, model in candidates.items():
                    out['control_' + name] = model.predict(test)
                out['probability_up'] = out['control_' + selected]
                out['control_dual_recall'] = out['control_' + alternate]
                out['dual_recall_threshold'] = threshold
                prior = out.control_training_prior
                lagged = test[f'f_return_{h}']
                out['control_price_trend'] = lagged.gt(0).astype(float).where(lagged.notna(), prior)
                forecasts.append(out)
                folds.append(dict(phase=phase, start=str(test_days[0].date()), end=str(test_days[-1].date()),
                                  model=selected, training_rows=len(train),
                                  calibration_rows=len(calibration), selection_rows=len(selection),
                                  latest_train_label=train.label_available_at.max().isoformat(),
                                  latest_calibration_label=calibration.label_available_at.max().isoformat(),
                                  latest_selection_label=selection.label_available_at.max().isoformat(),
                                  calibration_start=calibration.decision_ts.min().isoformat(),
                                  selection_start=selection.decision_ts.min().isoformat(),
                                  test_start=test.decision_ts.min().isoformat(),
                                  feature_groups=groups, selection=selection_scores,
                                  dual_recall=dict(model=alternate, threshold=threshold, selection=alternate_score)))
                if phase == 'final':
                    models[h] = dict(selected=selected, candidates=candidates,
                                     dual_recall=dict(model=alternate, threshold=threshold))
            predictions = pd.concat(forecasts, ignore_index=True)
            past = predictions.loc[predictions.phase.eq('development')]
            final = predictions.loc[predictions.phase.eq('final')]
            basket = final.loc[final.in_basket]
            if len(basket) != 6300 or basket.groupby('date').ticker.size().ne(50).any():
                raise ValueError('Final scoring must retain all required constituent slots')
            scores[str(h)] = {
                'folds': folds, 'development_fixed_ten': compare(past),
                'final_fixed_ten': compare(final.loc[final.ticker.isin(TRAINING_TICKERS)]),
                'final_constituents': compare(basket),
                'paired_block_interval': {
                    reference: paired_date_blocks(basket, h, reference)
                    for reference in ('control_training_prior', 'control_always_up')
                },
                'dual_recall_block_interval': paired_date_blocks(
                    basket, h, 'control_always_up', candidate='control_dual_recall',
                    threshold=basket.dual_recall_threshold),
                'adjusted_sensitivity': score_forecast(basket.drop(columns='actual_return').rename(
                    columns={'adjusted_return': 'actual_return'})),
                'transfers': {s: score_forecast(final.loc[final.ticker.eq(s)]) for s in DEFAULT_EVALUATION_TICKERS},
            }
            outputs.append(predictions)
    return scores, pd.concat(outputs, ignore_index=True), models
