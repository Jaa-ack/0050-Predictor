"""Paired source and probability-weight research on mature fixed-ten folds."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .opening_gap import _linear_estimator
from .opening_horizons import PRICE
from .universe import TRAINING_TICKERS
from .horizon_next.models import Scaler, _fit_temperature
from .horizon_next.validation import KEYS, SEED, _interval, fixed_rows, mature_before, paired_scores, split


def blend(probabilities, weights):
    values = np.asarray(probabilities, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (values.ndim != 2 or values.shape[1] != len(weights) or not np.isfinite(values[:, 0]).all()
            or not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(),1)):
        raise ValueError('Expected a finite base probability and nonnegative source weights summing to one')
    return np.where(np.isfinite(values), values, values[:, :1]) @ weights


def learn_weights(rows, sources, *, penalty=.08):
    """Estimate a convex mix on fixed-ten selection rows using Brier loss."""
    core = fixed_rows(rows.loc[rows.actual_return.notna()])
    values = core[list(sources)].to_numpy(dtype=float)
    if not np.isfinite(values[:,0]).all():
        raise ValueError('The base probability must be available')
    values = np.where(np.isfinite(values), values, values[:,:1])
    actual = core.actual_return.gt(0).to_numpy(dtype=float)
    anchor = np.zeros(len(sources))
    anchor[0] = 1.
    exposure = core.date.map(1/core.groupby('date').ticker.size()).to_numpy() if 'date' in core else np.ones(len(core))
    exposure = exposure / exposure.sum()

    def loss(weights):
        residual = values @ weights - actual
        return np.dot(exposure, residual**2) + penalty*np.square(weights-anchor).sum()

    def gradient(weights):
        return 2*((values @ weights - actual)*exposure) @ values + 2*penalty*(weights-anchor)

    result = minimize(loss, anchor, jac=gradient, method='SLSQP', bounds=[(0.,1.)]*len(sources),
                      constraints={'type':'eq','fun':lambda weights:weights.sum()-1},
                      options={'ftol':1e-12,'maxiter':300})
    if not result.success:
        raise ValueError('Source weight optimization did not converge')
    weights = np.maximum(result.x,0)
    return weights/weights.sum()


def _probabilities(values):
    return np.clip(np.asarray(values,dtype=float),1e-6,1-1e-6)


def calibration_terms(probabilities, actual, mode):
    p = _probabilities(probabilities)
    y = np.asarray(actual,dtype=float)
    if mode == 'identity' or np.unique(y).size < 2:
        return 1.,0.
    if mode == 'temperature':
        return _fit_temperature(p,y),0.
    if mode != 'offset':
        raise ValueError('Unknown calibration mode')
    scores = logit(p)

    def loss(offset):
        z = scores + offset
        return np.mean(np.logaddexp(0,z)-y*z) + .002*offset**2

    return 1.,float(minimize_scalar(loss,bounds=(-3.,3.),method='bounded').x)


def recalibrate(probabilities, actual, mode):
    temperature, offset = calibration_terms(probabilities,actual,mode)
    return expit(logit(_probabilities(probabilities))/temperature+offset)


def direction_cutoff(rows, probabilities, mode):
    if mode == 'half':
        return .5
    if mode != 'balanced':
        raise ValueError('Unknown direction threshold mode')
    fixed = rows.ticker.isin(TRAINING_TICKERS) & rows.actual_return.notna()
    y = rows.loc[fixed,'actual_return'].gt(0).to_numpy()
    p = np.asarray(probabilities)[fixed.to_numpy()]
    if np.unique(y).size < 2 or np.ptp(p) < 1e-8:
        return .5
    order = np.sort(np.unique(p))
    candidates = np.unique(np.r_[.5, (order[1:]+order[:-1])/2])
    if len(candidates) > 32:
        candidates = np.unique(np.r_[.5,np.quantile(candidates,np.linspace(.05,.95,21))])
    def score(threshold):
        vote = p >= threshold
        r1 = vote[y].mean()
        r0 = (~vote[~y]).mean()
        return (r1+r0)/2, min(r1,r0), -abs(threshold-.5)
    return float(max(candidates,key=score))


def eligible_columns(train, columns, minimum=63):
    return tuple(column for column in columns if column in train and
                 train.loc[train[column].notna(),'date'].nunique() >= minimum)


@dataclass
class LinearForecast:
    columns: tuple
    prior: float
    classifier: object = None

    def predict(self, rows):
        if self.classifier is None:
            return np.full(len(rows), self.prior)
        values = rows.reindex(columns=self.columns)
        return np.where(values.notna().any(axis=1),self.classifier.predict_proba(values)[:,1],self.prior)


def fit_linear(train, columns):
    train = fixed_rows(train.loc[train.actual_return.notna()])
    y = train.actual_return.gt(0)
    prior = float((y.sum()+1)/(len(y)+2))
    columns = eligible_columns(train,columns)
    classifier = _linear_estimator().fit(train[list(columns)],y) if columns and y.nunique() == 2 else None
    return LinearForecast(columns,prior,classifier)


def linear_weights(classifier, columns):
    """Signed standardized log-odds slopes, including fitted missingness terms."""
    if classifier is None or not hasattr(classifier,'named_steps'):
        return {}
    imputer = classifier.named_steps['simpleimputer']
    coefs = classifier.named_steps['logisticregression'].coef_[0]
    valid = [column for column, value in zip(columns,imputer.statistics_,strict=True) if np.isfinite(value)]
    inputs = [*valid,*(columns[i]+'__missing' for i in imputer.indicator_.features_)]
    return dict(zip(inputs,map(float,coefs),strict=True))


def _economic_fit(train, test, columns):
    """Return amplitude diagnostic on the same raw-open outcome."""
    train = fixed_rows(train.loc[train.actual_return.notna()])
    columns = eligible_columns(train,columns)
    if not columns:
        return np.full(len(test),float(train.actual_return.median()))
    scaler = Scaler.fit(train[list(columns)])
    y = train.actual_return
    low, high = y.quantile([.01,.99])
    estimator = Ridge(alpha=20).fit(scaler.transform(train),y.clip(low,high))
    return estimator.predict(scaler.transform(test))


class Fold:
    """Train, calibrate, choose cutoff and evaluate on four disjoint time blocks."""

    def __init__(self, train, calibration, selection, test, price, groups):
        self.train, self.calibration, self.selection, self.test = train, calibration, selection, test
        self.price, self.groups = price, groups
        self.models = {}
        self.results = {}
        self.selected_probability = {}
        self.requested_columns = {}

    def evaluate(self, name, columns, calibration='offset', *, direction='balanced'):
        if columns not in self.models:
            model = fit_linear(self.train,columns)
            self.models[columns] = (model,*(model.predict(rows) for rows in (self.calibration,self.selection,self.test)))
        model, cal, sel, test = self.models[columns]
        temperature, offset = calibration_terms(cal,self.calibration.actual_return.gt(0),calibration)
        selected = expit(logit(_probabilities(sel))/temperature+offset)
        final = expit(logit(_probabilities(test))/temperature+offset)
        self.selected_probability[name] = selected
        self.requested_columns[name] = columns
        self.results[name] = dict(p=final, threshold=direction_cutoff(self.selection,selected,direction),
                                  weights=linear_weights(model.classifier,model.columns),
                                  temperature=temperature, offset=offset,
                                  prior=model.prior, fitted_columns=model.columns)
        return self.results[name]

    def predict_selected(self, name, rows):
        result = self.results[name]
        if name in self.requested_columns:
            model, *_ = self.models[self.requested_columns[name]]
            return expit(logit(_probabilities(model.predict(rows)))/result['temperature']+result['offset'])
        values = []
        for expert in result['weights']:
            probability = self.predict_selected(expert,rows)
            if expert != 'price_offset':
                fields = tuple(set(self.groups[expert.removeprefix('plus_')]) & set(self.results[expert]['fitted_columns']))
                probability = np.where(rows[list(fields)].notna().any(axis=1),probability,np.nan)
            values.append(probability)
        return blend(np.column_stack(values),list(result['weights'].values()))

    def pooled(self, name, experts, mode):
        active = ['price_offset',*(expert for expert in experts
                  if set(self.groups[expert.removeprefix('plus_')]) & set(self.results[expert]['fitted_columns']))]
        selection = self.selection[['date','ticker','actual_return']].copy()
        values = []
        for i, expert in enumerate(active):
            p_sel, p_test = self.selected_probability[expert], self.results[expert]['p']
            if i:
                fields = tuple(set(self.groups[expert.removeprefix('plus_')]) & set(self.results[expert]['fitted_columns']))
                p_sel = np.where(self.selection[list(fields)].notna().any(axis=1),p_sel,np.nan)
                p_test = np.where(self.test[list(fields)].notna().any(axis=1),p_test,np.nan)
            selection[expert] = p_sel
            values.append(p_test)
        weights = (learn_weights(selection, active) if mode == 'fit' else np.ones(len(active))/len(active))
        test = np.column_stack(values)
        effective = dict(zip(active, map(float, np.isfinite(test).mean(axis=0)*weights), strict=True))
        effective[active[0]] += 1-sum(effective.values())
        p_sel = blend(selection[active].to_numpy(),weights)
        self.results[name] = dict(p=blend(test,weights),threshold=direction_cutoff(self.selection,p_sel,'balanced'),
            weights=dict(zip(active,map(float,weights),strict=True)), effective_weights=effective,
            fitted_columns=tuple(sorted(set().union(*(self.results[n]['fitted_columns'] for n in active)))))


def _names(*groups):
    return tuple(dict.fromkeys(column for group in groups for column in group))


def _run_variants(fold, groups, full):
    price = fold.price
    for mode in ('identity','offset','temperature'):
        fold.evaluate('price_'+mode,price,mode)
    fold.evaluate('price_half',price,direction='half')
    fold.evaluate('prior',(),'identity')
    fold.evaluate('prior_calibrated',())
    fold.evaluate('full',full)
    fold.evaluate('full_half',full,direction='half')
    for name, columns in groups.items():
        fold.evaluate('plus_'+name,_names(price,columns))
        fold.evaluate('without_'+name,tuple(c for c in full if c not in columns))
    for column in price:
        fold.evaluate('drop_'+column,tuple(c for c in price if c != column))


def _measure(fold, name):
    p = fold.results[name]['p']
    rows = fold.test
    mask = rows.actual_return.notna().to_numpy()
    y = rows.actual_return.gt(0).to_numpy()[mask]
    loss = np.square(p[mask]-y).mean()
    vote = p[mask] >= fold.results[name]['threshold']
    recall = (float(vote[y].mean()),float((~vote[~y]).mean())) if np.unique(y).size == 2 else (0.,0.)
    return float(loss), float((vote == y).mean()), *recall


def _rank(folds,name):
    summary = np.array([_measure(fold,name) for fold in folds])
    return (float(summary[:,0].mean()),-float(summary[:,2:].mean()),-float(summary[:,1].mean()),name)


def _price_metrics(predicted, rows):
    known = rows.actual_return.notna().to_numpy()
    error = np.abs(predicted[known]-rows.actual_return.to_numpy()[known])
    return dict(mae_pct=float(error.mean()*100),median_ae_pct=float(np.median(error)*100),
                mae_ntd=float((error*rows.reference_close.to_numpy()[known]).mean()),slots=int(known.sum()))


def _brier_interval(data,horizon):
    mask = data.actual_return.notna() & data.candidate.notna() & data.reference.notna()
    rows = data.loc[mask]
    y = rows.actual_return.gt(0).astype(float)
    delta = ((rows.candidate-y)**2-(rows.reference-y)**2).groupby(rows.date).mean().to_numpy()
    return dict(delta=float(delta.mean()),**_interval(delta,max(5,horizon),2500,SEED,'numpy'))


def _report_variant(data, forecast, name, horizon, references):
    evaluated = data[[*KEYS,'actual_return','reference','reference_threshold']].copy()
    evaluated['candidate'] = forecast['p']
    evaluated['candidate_threshold'] = forecast['threshold']
    scores = paired_scores(evaluated)[str(horizon)]
    compared = {}
    for control, model in references.items():
        difference = (forecast['threshold'] != model['threshold'] or
                      not np.array_equal(evaluated.candidate,model['p']))
        if not difference:
            compared[control] = dict(accuracy_delta=0., brier_delta=0., rescued=0, added_errors=0)
            continue
        match = evaluated.assign(reference=model['p'],reference_threshold=model['threshold'])
        paired = paired_scores(match)[str(horizon)]
        compared[control] = dict(accuracy_delta=paired['date_delta'], brier_delta=paired['brier']-paired['baseline_brier'],
                                 rescued=paired['rescued'],added_errors=paired['added_errors'],
                                 interval=paired['interval'],brier_interval=_brier_interval(match,horizon))
    return dict(scores, name=name, threshold=forecast['threshold'],weights=forecast['weights'],
                fitted_columns=forecast['fitted_columns'],
                effective_weights=forecast.get('effective_weights'),
                calibration={k:forecast[k] for k in ('offset','temperature','prior') if k in forecast},
                up_calls=int(evaluated.candidate.ge(evaluated.candidate_threshold).sum()),
                against=compared,brier_interval=_brier_interval(evaluated,horizon))


def cash_parameters(development, test_start):
    core = development.loc[development.ticker.isin(TRAINING_TICKERS)
                           & mature_before(development,test_start) & development.f_cash_yield.notna()]
    if set(core.ticker) != set(TRAINING_TICKERS) or core.date.nunique() < 63 or not core.f_cash_yield.gt(0).any():
        return None
    base = logit(_probabilities(core.control_price_linear))
    cash = core.f_cash_yield.to_numpy()/.01
    y = core.actual_return.gt(0).to_numpy(dtype=float)
    def fit_proxy(use_cash):
        x = np.column_stack((np.ones(len(core)),base,cash if use_cash else np.zeros(len(core))))
        def objective(params):
            eta = x @ params
            return np.mean(np.logaddexp(0,eta)-y*eta)+.002*np.square(params).sum()
        result = minimize(objective,[.0,1.,0.],method='L-BFGS-B',
                          bounds=[(None,None),(0.,None),(None,0.) if use_cash else (0.,0.)])
        if not result.success:
            raise ValueError('Cash-only scenario failed to fit')
        return result.x
    return fit_proxy(False), fit_proxy(True), int(core.date.nunique())


def _cash_trial(development, test, horizon):
    fit = cash_parameters(development, test.date.min())
    if fit is None:
        return {'status':'insufficient_covered_fixed_ten_history'}
    untreated, treated, days = fit
    p = logit(_probabilities(test.control_price_linear))
    cash = (test.f_cash_yield.fillna(0)/.01).to_numpy()
    reference = expit(untreated[0]+untreated[1]*p)
    adjusted = np.where(test.f_cash_yield.notna(),expit(treated[0]+treated[1]*p+treated[2]*cash),reference)
    affected = test.f_cash_yield.gt(0)
    comparison = test.assign(cash_adjusted=adjusted,cash_control=reference)
    forecasts = test[[*KEYS,'actual_return']].assign(cash_adjusted=adjusted,cash_control=reference)
    report = dict(evidence='retrospective_effective_date_proxy',release_vintage_verified=False,
        covered_training_dates=days, cash_target_rows=int(affected.sum()),
        log_odds_per_cash_yield_percentage_point=float(treated[2]),
        against_price_control=paired_scores(comparison,'cash_adjusted','cash_control')[str(horizon)],
        against_sealed=paired_scores(comparison,'cash_adjusted','reference')[str(horizon)])
    if affected.any():
        report['cash_slots_only']=paired_scores(comparison.loc[affected],'cash_adjusted','cash_control')[str(horizon)]
    return report,forecasts


@threadpool_limits.wrap(limits=1)
def run_horizon(panel, history, sealed, transfer, calendar, horizon, groups):
    """Fit and evaluate one horizon with feature choice driven by earlier fixed-ten folds."""
    date = sealed.date.min()
    location = calendar.get_loc(date)
    end = location-horizon
    dates = [calendar[end-126*i:end-126*(i-1)] for i in (3,2,1)]
    price = tuple(PRICE)
    full = _names(price,*(fields for fields in groups.values()))
    if len(dates[0]) != 126 or history.date.max() >= date:
        raise ValueError('Expected three complete development blocks before the held dates')
    development = []
    for block in dates:
        train,calibration,selection = split(panel,calendar,block[0],horizon)
        test = panel.loc[panel.ticker.isin(TRAINING_TICKERS) & panel.date.isin(block) & mature_before(panel,date)].copy()
        if not set(test.ticker) == set(TRAINING_TICKERS):
            raise ValueError('Incomplete fixed-ten development coverage')
        fold = Fold(train,calibration,selection,test,price,groups)
        _run_variants(fold,groups,full)
        development.append(fold)
    ranked = sorted(groups,key=lambda g:_rank(development,'plus_'+g))
    available = [g for g in groups if sum(bool(set(fold.results['plus_'+g]['fitted_columns']) & set(groups[g]))
                 for fold in development) >= 2]
    pair_development = {}
    for a,b in combinations(available,2):
        name = 'pair_'+a+'__'+b
        for fold in development:
            fold.evaluate(name,_names(price,groups[a],groups[b]))
        pair_development[name] = _rank(development,name)[0]
    paired_choice = (min(pair_development,key=lambda name:_rank(development,name)) if pair_development else None)
    supported = [g for g in ranked if sum(_measure(fold,'plus_'+g)[0] < _measure(fold,'price_offset')[0]
                        for fold in development) >= 2]
    shortlist = supported[:3]
    for fold in development:
        for i in range(1,len(shortlist)+1):
            fold.evaluate('shortlist_'+str(i),_names(price,*(groups[g] for g in shortlist[:i])))
        if shortlist:
            fold.pooled('pool_equal',['plus_'+g for g in shortlist],'equal')
            fold.pooled('pool_learned',['plus_'+g for g in shortlist],'fit')
    choices = ('prior','prior_calibrated','price_identity','price_offset','price_temperature','full',
               *('plus_'+g for g in groups),*('without_'+g for g in groups),
               *('shortlist_'+str(i) for i in range(1,len(shortlist)+1)),
               *((paired_choice,) if paired_choice else ()),
               *(('pool_equal','pool_learned') if shortlist else ()))
    preferred = min(choices,key=lambda name:_rank(development,name))
    train, calibration, selection = split(panel,calendar,date,horizon)
    data = sealed.merge(panel.drop(columns=['actual_return','target_date','label_available_at','reference_close']),
                        on=['date','ticker'],how='left',validate='one_to_one')
    final = Fold(train,calibration,selection,data,price,groups)
    _run_variants(final,groups,full)
    if paired_choice:
        a,b = paired_choice.removeprefix('pair_').split('__')
        final.evaluate(paired_choice,_names(price,groups[a],groups[b]))
    for i in range(1,len(shortlist)+1):
        final.evaluate('shortlist_'+str(i),_names(price,*(groups[g] for g in shortlist[:i])))
    if shortlist:
        final.pooled('pool_equal',['plus_'+g for g in shortlist],'equal')
        final.pooled('pool_learned',['plus_'+g for g in shortlist],'fit')
    outcomes = {}
    forecasts = []
    for name, forecast in final.results.items():
        reference = 'full' if name.startswith('without_') else 'price_offset'
        matches = {} if name == reference else {reference:final.results[reference]}
        if name in {'pool_equal','pool_learned'}:
            if 'shortlist_'+str(len(shortlist)) in final.results:
                matches['shortlist']=final.results['shortlist_'+str(len(shortlist))]
            if name == 'pool_learned':
                matches['pool_equal']=final.results['pool_equal']
        outcomes[name] = _report_variant(data,forecast,name,horizon,matches)
        outcomes[name]['development'] = [
            dict(zip(('brier','accuracy','recall_up','recall_not_up'),_measure(fold,name),strict=True),
                 threshold=fold.results[name]['threshold'],weights=fold.results[name]['weights'])
            for fold in development]
        forecasts.append(data[[*KEYS,'actual_return']].assign(trial=name,probability_up=forecast['p'],
                                                             threshold=forecast['threshold']))
    cash = _cash_trial(history,data,horizon)
    price_cols = final.results[preferred]['fitted_columns']
    magnitude_options = {'unchanged_close':None,'price_only':price,'selected_features':price_cols,'full':full}
    magnitude_options.update({'plus_'+group:_names(price,fields) for group,fields in groups.items()})
    numbers = {}
    for name,columns in magnitude_options.items():
        errors = []
        for fold in development:
            prediction = np.zeros(len(fold.test)) if columns is None else _economic_fit(fold.train,fold.test,columns)
            errors.append(_price_metrics(prediction,fold.test)['mae_pct'])
        prediction = np.zeros(len(data)) if columns is None else _economic_fit(train,data,columns)
        numbers[name] = dict(_price_metrics(prediction,data),development_mae_pct=errors)
    amount_selection = min(numbers,key=lambda n:np.mean(numbers[n]['development_mae_pct']))
    transfers = {}
    if not transfer.empty:
        evaluated = transfer.merge(panel[[c for c in panel if c in {'date','ticker'} or c.startswith('f_')]],
                                   on=['date','ticker'],how='left',validate='one_to_one')
        evaluated['candidate'] = final.predict_selected(preferred,evaluated)
        evaluated['candidate_threshold'] = final.results[preferred]['threshold']
        transfers = {ticker:paired_scores(rows)[str(horizon)] for ticker,rows in evaluated.groupby('ticker')}
    return dict(selection=preferred,stable_groups=supported,shortlist=shortlist,variants=outcomes,
                development_pair_scores=pair_development,development_pair_choice=paired_choice,
                source_coverage={g:dict(train_mature_dates={c:int(train.loc[train[c].notna(),'date'].nunique()) for c in fields},
                    held_slots=int(data[list(fields)].notna().any(axis=1).sum())) for g,fields in groups.items()},
                price_magnitude=numbers,amount_selection=amount_selection,transfer_scores=transfers,
                cash=cash[0] if isinstance(cash,tuple) else cash), pd.concat(
                    [*forecasts,*( [cash[1].assign(trial='cash_proxy')] if isinstance(cash,tuple) else [])],ignore_index=True)
