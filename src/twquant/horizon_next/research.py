"""Reproducible one-at-a-time ablations on the legacy common historical grid."""

import json

import joblib
import numpy as np
import pandas as pd

from scripts.research_opening_horizons import load_input
from ..opening_gap import _sha, _write_json
from ..opening_horizons import HORIZONS, build_targets
from ..universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS
from .features import PILLARS, build_panel, prefix_audit
from .models import FAMILIES, fit
from .operations import runtime_versions, source_sha, targets_with_actions
from .receipts import ReceiptStore, select_snapshot
from .validation import KEYS, grid, paired_scores, split, trial


def _recipe(name):
    if name == 'raw_price':
        return dict(family='logistic', pillars=('price',), gate='equal'), False
    if name == 'price':
        return dict(family='logistic', pillars=('price',), gate='equal'), True
    if name in {'equal','static','dynamic'}:
        return dict(family='ridge', gate=name), True
    if name == 'without_hurdle':
        return dict(family='ridge', gate='dynamic', use_hurdle=False), True
    if name in {'uniqueness','nonoverlap','temperature','uncalibrated'}:
        controls = {'uniqueness': {'weighting':'uniqueness'}, 'nonoverlap': {'weighting':'nonoverlap'},
                    'temperature': {'calibrator':'temperature'}, 'uncalibrated': {'calibrator':'none'}}
        return dict(family='ridge', gate='dynamic', **controls[name]), True
    if name in FAMILIES:
        return dict(family=name, gate='dynamic'), True
    if name.startswith('plus_') and name[5:] in PILLARS and name[5:] != 'price':
        return dict(family='logistic', pillars=('price',name[5:]), gate='equal'), True
    if name.startswith('without_') and name[8:] in PILLARS:
        return dict(family='logistic', pillars=tuple(p for p in PILLARS if p != name[8:]), gate='equal'), True
    raise ValueError('Unknown ablation recipe')


def _reference(path):
    manifest = json.loads((path/'report.json').read_bytes())
    file = path/'predictions.parquet'
    if manifest['artifacts']['predictions.parquet'] != _sha(file) or tuple(manifest['training_tickers']) != TRAINING_TICKERS:
        raise ValueError('Unexpected sealed comparison predictions')
    predictions = pd.read_parquet(file)
    held = predictions.loc[predictions.phase.eq('final') & predictions.in_basket].copy()
    held['reference'] = held.probability_up.where(held.horizon.ne(1),held.control_dual_recall)
    held['reference_threshold'] = held.dual_recall_threshold.where(held.horizon.eq(1),.5)
    return held, manifest


def _with_targets(prices, symbols, calendar, h, panel, snapshots):
    targets = build_targets(prices,calendar,symbols,horizons=(h,)).rename(columns={
        f'return_{h}':'actual_return', f'target_date_{h}':'target_date', f'label_available_at_{h}':'label_available_at'})
    columns = [column for column in panel if column.startswith('f_')]
    data = targets.merge(panel[['date','ticker',*columns]],on=['date','ticker'],how='left',validate='one_to_one')
    data['economic_return'] = np.nan
    data['f_mechanical_hurdle'] = np.nan
    for day, snapshot in snapshots.items():
        index = data.index[data.date.eq(pd.Timestamp(day))]
        adjusted = targets_with_actions(data.loc[index], snapshot)
        data.loc[index,['economic_return','f_mechanical_hurdle']] = adjusted[['economic_return','f_mechanical_hurdle']]
    return data


def _rank(results, day):
    p = np.clip(results['p'],1e-6,1-1e-6)
    y = day.actual_return.gt(0).astype(float)
    correct = p.ge(.5).eq(y)
    per_stock = day.assign(hit=correct).groupby('ticker').hit.agg(['sum','size'])
    smooth = ((per_stock['sum']+1)/(per_stock['size']+2)).nsmallest(5).mean()
    return (float(((p-y)**2).mean()), float(-(y*np.log(p)+(1-y)*np.log1p(-p)).mean()), -float(smooth))


def _safe_coverage(stats):
    return {column: int(count) for column,count in stats.items() if count}


def run(args):
    code_sha = source_sha()
    versions = runtime_versions()
    baseline, _ = _reference(args.baseline)
    recipes = {name:_recipe(name) for name in args.recipe}
    prices, maturity, calendar, official, cross_check = load_input(args)
    prices = prices.assign(warmup=True)
    held_dates = pd.DatetimeIndex(sorted(baseline.date.unique()))
    rosters = {str(day.date()): sorted(rows.ticker.unique()) for day,rows in baseline.groupby('date')}
    old_keys = grid(rosters)
    if len(held_dates) != 126 or len(old_keys) != len(baseline) or baseline.duplicated(KEYS).any():
        raise ValueError('Expected the original 126-by-50 historical grid')
    symbols = sorted(set((*prices.ticker.unique(), *old_keys.ticker.unique(), *TRAINING_TICKERS,
                          *DEFAULT_EVALUATION_TICKERS)))
    source = ReceiptStore(args.root/'receipts')
    receipts = source.history(str(held_dates[-1].date()),args.receipt_evidence)
    snapshots = {d:select_snapshot(receipts,d,args.minute,args.receipt_evidence)
                 for d in sorted({doc['day'] for _,doc in receipts})}
    panel_cache = {}
    args.out.mkdir(parents=True,mode=0o700,exist_ok=False)
    for adjusted in set(use_adjustment for _,use_adjustment in recipes.values()):
        panel_cache[adjusted] = build_panel(prices,calendar,snapshots,adjusted=adjusted)
    cutoffs = held_dates[[0,len(held_dates)//2,-1]]
    def prefix_builder(rows):
        last = rows.date.max()
        visible = {day: snapshot for day,snapshot in snapshots.items() if pd.Timestamp(day) <= last}
        return build_panel(rows,calendar[calendar <= last],visible)

    causal = prefix_audit(prices,prefix_builder,cutoffs)
    if not causal['passed']:
        raise ValueError('Feature prefix audit failed')
    identity = {key:_sha(getattr(args,key)) for key in ('history','transfer_bars','calendar')}
    identity['baseline_predictions'] = _sha(args.baseline/'predictions.parquet')
    variants, winners, models, outputs = {},{},{},[]
    identity['baseline_manifest'] = _sha(args.baseline/'report.json')
    experiment_inputs = dict(hashes=identity, code_sha256=code_sha, versions=versions, seed=20261203,
                             snapshot_shas=[s.fingerprint for s in snapshots.values()], minute=args.minute,
                             receipt_evidence=args.receipt_evidence,
                             official_bar_shas={str(day):row['sha256'] for day,row in official.items()},
                             cutoff=str(held_dates[0].date()),
                             dataset='historical_reconstruction', price_clock='reconstructed_eod_2000')
    horizon_data = {}
    for h in HORIZONS:
        horizon_data[h] = {adjusted:_with_targets(maturity,symbols,calendar,h,panel,snapshots)
                           for adjusted,panel in panel_cache.items()}
    for name,(settings,adjusted) in recipes.items():
        summary = {}
        with trial(args.root, f'{name} versus sealed reference on the same opening targets',
                   dict(experiment_inputs, recipe=name, parameters=settings)) as (ident,result):
            for h in HORIZONS:
                data = horizon_data[h][adjusted]
                train, cal, selection = split(data,calendar,held_dates[0],h)
                candidate = fit(train,cal,calendar,h,**settings)
                validation = selection.assign(p=candidate.predict(selection))
                rank = _rank(validation,selection)
                if name != 'without_hurdle' and (h not in winners or rank < winners[h][0]):
                    winners[h] = (rank,name)
                    models[h] = candidate
                core = data.loc[data.date.isin(held_dates)].assign(horizon=h)
                expected = old_keys.loc[old_keys.horizon.eq(h)]
                evaluation = expected.merge(core,on=KEYS,how='left',validate='one_to_one')
                probabilities = candidate.predict_details(evaluation)
                evaluation = pd.concat([evaluation,probabilities],axis=1).merge(
                    baseline[[*KEYS,'reference','reference_threshold','actual_return']].rename(
                        columns={'actual_return':'original_actual'}),on=KEYS,validate='one_to_one',how='left')
                if not np.allclose(evaluation.actual_return,evaluation.original_actual,atol=1e-10,equal_nan=True):
                    raise ValueError('Candidate changed a sealed official direction label')
                evaluation['candidate'] = evaluation.probability_up
                transfers = core.loc[core.ticker.isin(DEFAULT_EVALUATION_TICKERS)].copy()
                transfers['candidate'] = candidate.predict(transfers)
                transfers['reference'] = candidate.prior
                report = paired_scores(evaluation,engine=args.bootstrap_engine)[str(h)]
                for control in ('control_always_up', 'control_always_not_up', 'control_training_prior'):
                    paired = evaluation.merge(baseline[[*KEYS,control]], on=KEYS,validate='one_to_one')
                    report[control] = paired_scores(paired, 'candidate', control, engine=args.bootstrap_engine)[str(h)]
                summary[str(h)] = dict(report, selection_brier=rank[0], selection_log_loss=rank[1],
                    selection_smoothed_weakest_five=-rank[2], fitted_experts=sorted(candidate.distributions),
                    covered_action_rows=int(train.f_mechanical_hurdle.notna().sum()),
                    train_feature_days=_safe_coverage(train.filter(regex='^f_').notna().groupby(train.date).any().sum()),
                    transfer={ticker:paired_scores(rows)[str(h)] for ticker,rows in transfers.groupby('ticker')})
                outputs.append(evaluation[[*KEYS,'actual_return','target_date','reference','reference_threshold',
                                            *probabilities.columns]].assign(recipe=name))
            result.update(summary)
        variants[name] = dict(trial_id=ident,horizons=summary)
    output = pd.concat(outputs,ignore_index=True)
    output.to_parquet(args.out/'predictions.parquet',index=False)
    pair_comparisons = {}
    for add, control in [('price','raw_price'),('static','equal'),('dynamic','static'),
                         ('dynamic','without_hurdle'),
                         ('uniqueness','dynamic'),('nonoverlap','dynamic'),
                         *((recipe,'price') for recipe in recipes if recipe.startswith('plus_')),
                         *((recipe,'logistic') for recipe in recipes if recipe.startswith('without_')),
                         *((recipe,'logistic') for recipe in recipes if recipe in FAMILIES and recipe != 'logistic')]:
        if add not in recipes or control not in recipes:
            continue
        candidate = output.loc[output.recipe.eq(add),[ *KEYS,'actual_return','probability_up']].rename(columns={'probability_up':'candidate'})
        reference = output.loc[output.recipe.eq(control),[*KEYS,'probability_up']].rename(columns={'probability_up':'reference'})
        pair_comparisons[add+'_vs_'+control] = dict(reference=control,
            scores=paired_scores(candidate.merge(reference,on=KEYS,validate='one_to_one'),engine=args.bootstrap_engine))
    joblib.dump(models,args.out/'models.joblib')
    if code_sha != source_sha() or versions != runtime_versions():
        raise ValueError('Research code or model environment changed during the run')
    report = dict(evidence='historical_proxy', training_as_of=str(held_dates[0].date()), training_tickers=TRAINING_TICKERS,
        code_sha256=code_sha, model_sha256=_sha(args.out/'models.joblib'), prefix_audit=causal,
        selection={str(h):name for h,(_,name) in winners.items()}, forecasts_sha256=_sha(args.out/'predictions.parquet'),
        use_adjusted_prices={str(h):recipes[name][1] for h,(_,name) in winners.items()},
        history_evidence='already_examined_126_session_historical_reconstruction', actual_issue_days=0,
        official_price_check=cross_check, evidence_inputs=experiment_inputs, variants=variants,
        pair_comparisons=pair_comparisons)
    _write_json(args.out/'report.json',report)
    return dict(experiments={name:trial['trial_id'] for name,trial in variants.items()},
                selection=report['selection'], prefix_audit=causal['passed'], actual_issue_days=0)
