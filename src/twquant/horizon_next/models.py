"""Fixed-ten direction, return distribution, and out-of-fold mixture estimators."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, ndtr, softmax
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

from .features import CONTEXT, PILLARS
from .validation import SEED, fixed_rows, mature_before, uniqueness
from ..universe import TRAINING_TICKERS


EXPERTS = (*PILLARS, 'mechanical_prior')
HORIZON_PILLARS = {
    1: ('price', 'flow', 'cross_market', 'events'),
    5: ('price', 'flow', 'cross_market', 'events'),
    10: ('price', 'flow', 'cross_market', 'events'),
    30: ('price', 'flow', 'cross_market', 'events'),
}
FAMILIES = ('logistic', 'hist', 'lightgbm', 'catboost', 'ridge', 'quantile', 'ngboost', 'tabpfn')


def mixture(probabilities, logits, prior):
    available = np.isfinite(probabilities)
    active = available.any(axis=1)
    weights = np.zeros_like(probabilities, dtype=float)
    weights[active] = softmax(np.where(available[active], logits[active], -np.inf), axis=1)
    return np.where(active, np.sum(weights*np.nan_to_num(probabilities), axis=1), prior), weights


def _finite_probability(values):
    return np.clip(values, 1e-6, 1-1e-6)


@dataclass
class Scaler:
    low: pd.Series
    high: pd.Series
    median: pd.Series
    robust: RobustScaler

    @classmethod
    def fit(cls, data):
        low = data.quantile(.01)
        high = data.quantile(.99)
        bounded = data.clip(low, high, axis=1)
        median = bounded.median().fillna(0)
        return cls(low, high, median, RobustScaler().fit(bounded.fillna(median).to_numpy()))

    def transform(self, data):
        columns = tuple(self.median.index)
        selected = data.reindex(columns=columns)
        numeric = self.robust.transform(selected.clip(self.low, self.high, axis=1).fillna(self.median).to_numpy())
        return np.column_stack((numeric, selected.isna().to_numpy()))


def _columns(rows, pillar, minimum):
    return tuple(column for column in rows
                 if any(column.startswith(prefix) for prefix in PILLARS[pillar])
                 and rows.loc[rows[column].notna(), 'date'].nunique() >= minimum)


def _classifier(family, columns):
    if family == 'hist':
        return HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=11, min_samples_leaf=70,
                                               l2_regularization=4., random_state=SEED, early_stopping=False)
    if family == 'lightgbm':
        from lightgbm import LGBMClassifier

        monotone = [-int(column == 'f_mechanical_hurdle') for column in columns] + [0]*len(columns)
        return LGBMClassifier(n_estimators=90, num_leaves=11, min_child_samples=70, reg_lambda=4,
                              monotone_constraints=monotone, n_jobs=1, random_state=SEED, verbosity=-1)
    if family == 'catboost':
        from catboost import CatBoostClassifier

        return CatBoostClassifier(iterations=90, depth=4, boosting_type='Ordered', has_time=True,
                                  allow_writing_files=False, random_seed=SEED, thread_count=1, verbose=False)
    if family == 'tabpfn':
        from pathlib import Path
        import os
        from tabpfn import TabPFNClassifier

        from ..opening_gap import _sha

        weights = os.environ.get('TWQUANT_TABPFN_V2_WEIGHTS')
        if (not weights or not Path(weights).is_file()
                or _sha(Path(weights)) != os.environ.get('TWQUANT_TABPFN_V2_SHA256')):
            raise ValueError('TabPFN v2 comparison requires verified local weights')
        return TabPFNClassifier(model_path=Path(weights), device='cpu', random_state=SEED)
    return LogisticRegression(C=.1, max_iter=500, random_state=SEED)


@dataclass
class Direction:
    scaler: Scaler | None
    model: object
    prior: float

    def predict(self, rows):
        if self.scaler is None:
            return np.full(len(rows), self.prior)
        visible = rows.reindex(columns=self.scaler.median.index).notna().any(axis=1)
        p = self.model.predict_proba(self.scaler.transform(rows))[:, 1]
        return np.where(visible, p, self.prior)


def _direction(rows, columns, family, weights):
    y = rows.actual_return.gt(0).to_numpy()
    prior = float((np.dot(weights, y)+1)/(weights.sum()+2))
    if not columns or np.unique(y).size != 2:
        return Direction(None, None, prior)
    scaler = Scaler.fit(rows[list(columns)])
    x = scaler.transform(rows)
    estimator = _classifier(family, columns)
    if family == 'tabpfn':
        if not np.allclose(weights, weights[0]):
            raise ValueError('TabPFN comparison requires uniform sample weights')
        estimator.fit(x, y)
    else:
        estimator.fit(x, y, sample_weight=weights)
    return Direction(scaler, estimator, prior)


QUANTILES = np.array([.05, .1, .25, .5, .75, .9, .95])


@dataclass
class Distribution:
    scaler: Scaler | None
    mean: float
    sigma: float
    model: object = None
    scale_model: object = None
    family: str = 'ridge'

    def predict(self, rows, threshold):
        if self.scaler is None:
            mean = np.full(len(rows), self.mean)
            sigma = np.full(len(rows), self.sigma)
            return ndtr((mean-threshold)/sigma), mean, sigma
        data = self.scaler.transform(rows)
        available = rows.reindex(columns=self.scaler.median.index).notna().any(axis=1)
        if self.family == 'ngboost':
            distribution = self.model.pred_dist(data)
            mean, sigma = distribution.mean(), distribution.std()
            probability = 1-distribution.cdf(threshold)
        elif self.family == 'quantile':
            values = np.sort(np.column_stack([model.predict(data) for model in self.model]), axis=1)
            mean = np.trapezoid(np.column_stack([values[:, 0], values, values[:, -1]]),
                                np.r_[0., QUANTILES, 1.], axis=1)
            sigma = np.maximum((values[:, -1]-values[:, 0])/3.29, 1e-6)
            probability = np.array([1-np.interp(h, q, QUANTILES, left=0., right=1.)
                                    for h, q in zip(threshold, values, strict=True)])
        else:
            mean = self.model.predict(data)
            sigma = (np.exp(self.scale_model.predict(data)/2).clip(self.sigma/4, self.sigma*4)
                     if self.scale_model is not None else np.full(len(rows), self.sigma))
            probability = ndtr((mean-threshold)/sigma)
        return tuple(np.where(available, a, np.nan) for a in (probability, mean, sigma))


def _distribution(rows, columns, weights, family):
    y = rows.economic_return.to_numpy()
    mean = float(np.average(y, weights=weights))
    sigma = max(float(np.sqrt(np.average((y-mean)**2, weights=weights))), 1e-6)
    if not columns:
        return Distribution(None, mean, sigma)
    scaler = Scaler.fit(rows[list(columns)])
    data = scaler.transform(rows)
    if family == 'quantile':
        estimators = [HistGradientBoostingRegressor(loss='quantile', quantile=q, max_iter=80, max_leaf_nodes=9,
                       min_samples_leaf=50, early_stopping=False, l2_regularization=4,
                       random_state=SEED).fit(data, y, sample_weight=weights) for q in QUANTILES]
        return Distribution(scaler, mean, sigma, estimators, family=family)
    if family == 'ngboost':
        from ngboost import NGBRegressor
        from ngboost.distns import Normal

        model = NGBRegressor(Dist=Normal, n_estimators=100, random_state=SEED, verbose=False)
        model.fit(data, y, sample_weight=weights)
        return Distribution(scaler, mean, sigma, model, family=family)
    model = Ridge(alpha=10).fit(data, y, sample_weight=weights)
    residual = y-model.predict(data)
    scale_model = Ridge(alpha=100).fit(data, np.log(np.maximum(residual**2, (.1*sigma)**2)), sample_weight=weights)
    return Distribution(scaler, mean, sigma, model, scale_model)


@dataclass
class Gate:
    scaler: Scaler | None = None
    parameters: np.ndarray | None = None

    def states(self, rows):
        if self.scaler is None:
            return np.full((len(rows), 4), .25)
        vol, breadth, trend, events, margin, daytrade, vix, night = self.scaler.transform(rows)[:, :len(CONTEXT)].T
        signals = np.column_stack((vol+vix+np.abs(night), breadth+trend+margin+daytrade,
                                   -np.abs(trend)-vol, events))
        return softmax(signals/2, axis=1)

    def logits(self, rows):
        if self.parameters is None:
            return np.zeros((len(rows), len(EXPERTS)))
        state = self.states(rows)
        return np.column_stack((np.ones(len(rows)), state)) @ self.parameters / 2


@dataclass
class ForecastModel:
    direction: Direction
    distributions: dict
    gate: Gate
    temperature: float = 1.
    shrinkage: float = 0.
    use_hurdle: bool = True

    @property
    def prior(self):
        return self.direction.prior

    def _expert_values(self, rows, threshold):
        if not self.use_hurdle:
            threshold = np.where(np.isfinite(threshold),0.,np.nan)
        values = np.full((3, len(rows), len(EXPERTS)), np.nan)
        for i, pillar in enumerate(EXPERTS):
            if pillar in self.distributions:
                values[:, :, i] = self.distributions[pillar].predict(rows, threshold)
        return values

    def predict_details(self, rows):
        required = rows.get('f_mechanical_hurdle', pd.Series(np.nan, index=rows.index)).to_numpy()
        expert_probabilities, means, sigmas = self._expert_values(rows, required)
        fallback = self.direction.predict(rows)
        logits = self.gate.logits(rows)
        probability, weights = mixture(expert_probabilities, logits, fallback)
        final = (1-self.shrinkage)*expit(logit(_finite_probability(probability))/self.temperature) + self.shrinkage*self.direction.prior
        neutral, _, _ = self._expert_values(rows, np.zeros(len(rows)))
        active = weights.sum(axis=1) > 0
        means = np.nan_to_num(means)
        mu = (weights*means).sum(axis=1)
        variance = (weights*(np.nan_to_num(sigmas)**2+means**2)).sum(axis=1) - mu**2
        neutral_mix = (weights*np.nan_to_num(neutral)).sum(axis=1)
        dispersion = np.sqrt((weights*(np.nan_to_num(expert_probabilities)-probability[:, None])**2).sum(axis=1))
        details = dict(probability_up=final, uncalibrated=probability, hurdle=required,
                       economic_mean=np.where(active, mu, np.nan),
                       economic_sigma=np.where(active, np.sqrt(variance.clip(min=0)), np.nan),
                       mechanical_effect=np.where(active, probability-neutral_mix, np.nan),
                       calibration_effect=final-probability, direction_fallback=~active,
                       confidence=np.abs(final-.5)*2 * (1-dispersion), expert_disagreement=dispersion)
        for i, pillar in enumerate(EXPERTS):
            details[f'weight_{pillar}'] = weights[:, i]
            details[f'probability_{pillar}'] = expert_probabilities[:, i]
            details[f'contribution_{pillar}'] = weights[:, i]*(np.nan_to_num(neutral[:, i])-.5)
        states = self.gate.states(rows)
        for i, state in enumerate(('stress', 'heated', 'quiet', 'event')):
            details[f'state_{state}'] = states[:, i]
        return pd.DataFrame(details, index=rows.index)

    def predict(self, rows):
        return self.predict_details(rows).probability_up.to_numpy()


def _weights(rows, calendar, mode):
    if mode == 'uniqueness':
        weights = uniqueness(rows, calendar)
        return weights / weights.mean()
    if mode != 'uniform':
        raise ValueError('Unknown fitting weights')
    return np.ones(len(rows))


def _fit_experts(rows, calendar, horizon, family, pillars, minimum, weighting):
    rows = fixed_rows(rows).sort_values(['date','ticker'])
    weights = _weights(rows, calendar, weighting)
    def eligible(data, pillar):
        columns = _columns(data, pillar, minimum)
        if horizon < 10:
            columns = tuple(c for c in columns if not c.startswith(('f_tdcc_', 'f_revenue_')))
        return columns

    columns = {p: eligible(rows, p) for p in pillars}
    direction_columns = tuple(c for p in pillars for c in columns[p])
    if family == 'lightgbm' and rows.get('f_mechanical_hurdle', pd.Series(dtype=float)).notna().any():
        direction_columns += ('f_mechanical_hurdle',)
    direction = _direction(rows, direction_columns, family, weights)
    economic = rows.loc[rows.economic_return.notna()]
    experts = {}
    if family in {'ridge', 'quantile', 'ngboost'} and economic.date.nunique() >= minimum:
        eligible_weights = _weights(economic, calendar, weighting)
        experts['mechanical_prior'] = _distribution(economic, (), eligible_weights, 'ridge')
        for pillar in pillars:
            columns = eligible(economic, pillar)
            if columns:
                experts[pillar] = _distribution(economic, columns, eligible_weights, family)
    return ForecastModel(direction, experts, Gate())


def _learn_gate(rows, probabilities, mode):
    if mode not in {'equal', 'static', 'dynamic'}:
        raise ValueError('Unknown gate strategy')
    if mode == 'equal' or not len(rows) or not np.isfinite(probabilities).any():
        return Gate()
    p = probabilities
    x = rows.reindex(columns=CONTEXT).fillna(0)
    gate = Gate(Scaler.fit(x))
    states = gate.states(rows)
    z = np.column_stack((np.ones(len(rows)), states if mode == 'dynamic' else np.zeros_like(states)))
    y = rows.actual_return.gt(0).to_numpy()
    prior = (y.sum()+1)/(len(y)+2)

    def loss(values):
        p_mix, _ = mixture(p, z @ values.reshape(z.shape[1], -1)/2, prior)
        p_mix = _finite_probability(p_mix)
        cross_entropy = -np.mean(np.where(y, np.log(p_mix), np.log1p(-p_mix)))
        return cross_entropy + .05*np.square(values).sum()

    fit = minimize(loss, np.zeros(z.shape[1]*len(EXPERTS)), method='L-BFGS-B')
    return Gate(gate.scaler, fit.x.reshape(z.shape[1], -1) if fit.success else None)


def _fit_temperature(p, y):
    if len(np.unique(y)) < 2 or np.ptp(p) < 1e-8:
        return 1.
    odds = logit(_finite_probability(p))

    def objective(log_temperature):
        z = odds/np.exp(log_temperature)
        return np.mean(np.logaddexp(0, z)-y*z) + .01*log_temperature**2

    return float(np.exp(minimize_scalar(objective, method='bounded', bounds=(-2., 2.)).x))


def _calibrate(model, calibration, mode):
    if mode == 'none':
        return
    if mode not in {'temperature', 'shrinkage'}:
        raise ValueError('Unknown calibration policy')
    y = calibration.actual_return.gt(0).to_numpy()
    p = model.predict_details(calibration).uncalibrated.to_numpy()
    dates = pd.DatetimeIndex(sorted(calibration.date.unique()))
    if len(dates) < 252 or len(np.unique(y)) < 2:
        return
    if mode == 'shrinkage':
        boundary = dates[len(dates)*2//3]
        inner = (calibration.date.lt(boundary) & mature_before(calibration, boundary)).to_numpy()
        validation = calibration.date.ge(boundary).to_numpy()
        if np.unique(y[inner]).size == 2:
            scale = _fit_temperature(p[inner], y[inner])
            prob = expit(logit(_finite_probability(p[validation]))/scale)
            model.shrinkage = min((0., .25, .5, .75, 1.), key=lambda w:
                (np.mean(((1-w)*prob+w*model.direction.prior-y[validation])**2), w))
    model.temperature = _fit_temperature(p, y)


@dataclass
class OffsetEnsemble:
    models: tuple

    def predict_details(self, rows):
        evaluations = [model.predict_details(rows) for model in self.models]
        combined = pd.concat(evaluations, keys=range(len(evaluations))).groupby(level=1, sort=False).mean()
        combined['direction_fallback'] = combined.direction_fallback.eq(1.)
        return combined.reindex(rows.index)

    def predict(self, rows):
        return self.predict_details(rows).probability_up.to_numpy()

    @property
    def distributions(self):
        return {name for model in self.models for name in model.distributions}

    @property
    def prior(self):
        return float(np.mean([model.prior for model in self.models]))


@threadpool_limits.wrap(limits=1)
def fit(train, calibration, calendar, horizon, *, family='ridge', gate='dynamic',
        pillars=None, minimum=63, weighting='uniform', calibrator='shrinkage', use_hurdle=True):
    train = fixed_rows(train).sort_values(['date','ticker'])
    calibration = fixed_rows(calibration)
    pillars = HORIZON_PILLARS[horizon] if pillars is None else tuple(pillars)
    if family not in FAMILIES or not set(pillars) <= set(PILLARS):
        raise ValueError('Unknown model family or feature pillar')
    if weighting == 'nonoverlap':
        eligible = {column for pillar in pillars for column in _columns(train,pillar,minimum)}
        excluded = [column for column in train if column.startswith('f_') and column not in eligible
                    and column not in {*CONTEXT,'f_mechanical_hurdle'}]
        train = train.drop(columns=excluded)
        subset_minimum = max(3,(minimum+horizon-1)//horizon)
        offsets = pd.Series(pd.DatetimeIndex(calendar).get_indexer(train.date) % horizon, index=train.index)
        fitted = []
        for _, subset in train.groupby(offsets):
            if set(subset.ticker) == set(TRAINING_TICKERS) and subset.date.nunique() >= subset_minimum:
                fitted.append(fit(subset,calibration,calendar,horizon,family=family,gate=gate,pillars=pillars,
                                  minimum=subset_minimum,weighting='uniform',calibrator=calibrator,use_hurdle=use_hurdle))
        if not fitted:
            raise ValueError('Insufficient mature non-overlapping fixed-ten training windows')
        return OffsetEnsemble(tuple(fitted))
    model = _fit_experts(train, calendar, horizon, family, pillars, minimum, weighting)
    model.use_hurdle = use_hurdle
    if model.distributions and gate != 'equal':
        dates = np.array_split(np.array(sorted(train.date.unique())), 4)
        held, probabilities = [], []
        for segment in dates[1:]:
            if not len(segment):
                continue
            boundary = pd.Timestamp(segment[0])
            past = train.loc[train.date.lt(boundary) & mature_before(train, boundary)]
            test = train.loc[train.date.isin(segment)]
            if past.date.nunique() < minimum or set(past.ticker) != set(TRAINING_TICKERS):
                continue
            expert = _fit_experts(past, calendar, horizon, family, pillars, minimum, weighting)
            expert.use_hurdle = use_hurdle
            p, _, _ = expert._expert_values(test, test.f_mechanical_hurdle.to_numpy())
            held.append(test)
            probabilities.append(p)
        if held:
            model.gate = _learn_gate(pd.concat(held), np.concatenate(probabilities), gate)
    _calibrate(model, calibration, calibrator)
    return model
