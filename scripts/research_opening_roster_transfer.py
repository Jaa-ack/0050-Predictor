"""Apply a sealed opening model to historical members absent from the original holdout."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import research_opening_company_actions as actions, research_opening_roster_replay as roster
from twquant import opening_gap as gap
from twquant.direction_audit import load_membership_snapshot
from twquant.features import build_features
from twquant.institutional_flow import add_institutional_flow_features
from twquant.margin_flow import add_margin_features
from twquant.source_store import SourceStore
from twquant.universe import TRAINING_TICKERS


def common_context(rows, columns):
    groups = rows.loc[rows.ticker.isin(TRAINING_TICKERS)].groupby('date')[columns]
    if groups.nunique().gt(1).any().any():
        raise ValueError('Issuer-dependent factor cannot be copied as market context')
    return groups.first()


def historical_inputs(reference, calendar, candles, sources, symbols):
    bars = pd.read_parquet(candles)
    if (set(bars.ticker) != set(symbols) or not bars.source.eq('fugle').all()
            or not bars.availability_basis.eq('reconstructed_eod').all()
            or not bars.adjustment_source.eq('fugle_latest_backward_adjusted').all()):
        raise ValueError('Expected reconstructed raw and adjusted Fugle daily candles for the transfer issuers')
    dates = pd.DatetimeIndex(pd.read_csv(calendar,parse_dates=['date']).date)
    dates = dates[(dates >= bars.date.min()) & (dates <= bars.date.max())]
    price = ['date','ticker','open','high','low','close','adj_close','volume','available_at']
    common = [*gap.US,*gap.NIGHT,*gap.OTHER[5:],*(c+'_age_days' for c in gap.NIGHT)]
    core = pd.read_parquet(reference,columns=[*price,*common],filters=[
        ('date','>=',dates.min()),('date','<=',dates.max()),('ticker','in',[*TRAINING_TICKERS,'0050'])])
    features = build_features(pd.concat([core[price], bars[price]],ignore_index=True),mode='preopen')
    history = {}
    receipts = []
    flows = {'TaiwanStockInstitutionalInvestorsBuySell':'finmind_historical_institutional',
             'TaiwanStockMarginPurchaseShortSale':'finmind_historical_margin_short'}
    for item in sources.manifests():
        dataset, symbol = item['dataset'], item['metadata'].get('symbol')
        if item['provider'] != 'finmind' or dataset not in flows or symbol not in symbols:
            continue
        batch = sources.read(item['snapshot_id'])
        data = pd.DataFrame(batch.records)
        if (dataset,symbol) in history or not data.stock_id.eq(symbol).all():
            raise ValueError('Ambiguous issuer history')
        history[dataset,symbol] = data.assign(source=flows[dataset])
        receipts.append(dict(dataset=dataset,ticker=symbol,received_at=batch.retrieved_at,sha256=item['sha256']))
    for dataset,attach in zip(flows,(add_institutional_flow_features,add_margin_features),strict=True):
        tables = [data for (name,_),data in history.items() if name == dataset]
        if tables:
            features = attach(features,pd.concat(tables,ignore_index=True),lag_sessions=2)
    features = features.loc[features.ticker.isin(symbols)].join(common_context(core,common),on='date',validate='many_to_one')
    return gap.build_opening_gap_panel(features,dates,symbols), dict(
        candles_sha256=gap._sha(candles), candles_received_min=bars.retrieved_at.min(),
        candles_received_max=bars.retrieved_at.max(), flow_receipts=receipts,
        bar_availability='reconstructed_eod', flow_receipt_lag_sessions=2, historical_receipt_verified=False)


def run(study, reference, calendar, membership, reviews, previous, prices, candles, sources, action_tables=None):
    predictions = study/'predictions.parquet'
    report = json.loads((study/'report.json').read_bytes())
    if any(gap._sha(study/name) != report['artifacts'][name]
           for name in ('models.joblib','protocol.json','predictions.parquet')):
        raise ValueError('Opening study artifact checksum mismatch')
    protocol = json.loads((study/'protocol.json').read_bytes())
    fold, = [entry for entry in report['folds'] if entry['phase'] == 'final']
    if (protocol['task'] != gap.TASK or protocol['evidence_kind'] != 'historical'
            or tuple(protocol['training_symbols']) != tuple(TRAINING_TICKERS)
            or any(gap._sha(path) != protocol['hashes'][name] for name,path in
                   [('frame',reference),('calendar',calendar),('membership',membership)])
            or not (pd.Timestamp(fold['train_label_available_max']) < pd.Timestamp(fold['calibration_decision_start'])
                    <= pd.Timestamp(fold['calibration_label_available_max']) < pd.Timestamp(fold['test_decision_start']))):
        raise ValueError('Unexpected opening protocol, source or fold boundary')
    model = joblib.load(study/'models.joblib')[fold['model_version']]
    final = pd.read_parquet(predictions,filters=[('phase','=','final')])
    if (model.name != fold['model'] or list(model.columns) != fold['candidate_features'][model.name]
            or set(final.model_version) != {fold['model_version']} or final.duplicated(['date','ticker']).any()
            or final.decision_ts.min() != pd.Timestamp(fold['test_decision_start'])
            or final.date.nunique() != fold['test_dates'] or final.date.max() != pd.Timestamp(fold['test_end'])
            or not np.allclose(model.predict(final),final.probability_up,rtol=0,atol=1e-12)):
        raise ValueError('Frozen model failed to reproduce the sealed holdout')
    changes = [roster.review(path) for path in reviews]
    by_day = roster.grids(final.date.unique(),load_membership_snapshot(membership)['tickers'],changes)
    required = pd.MultiIndex.from_tuples([(d,s) for d in sorted(by_day) for s in sorted(by_day[d])],
                                         names=['date','ticker'])
    absent = required.difference(pd.MultiIndex.from_frame(final[['date','ticker']]))
    targets = sorted(set(absent.get_level_values('ticker')))
    control = '2002'
    if not targets or set([*targets,control]).intersection(TRAINING_TICKERS) or control in targets:
        raise ValueError('Expected absent external issuers and a sealed 2002 transfer control')
    panel, provenance = historical_inputs(reference,calendar,candles,SourceStore(sources),[*targets,control])
    panel = panel.set_index(['date','ticker'])
    rows = panel.loc[absent].reset_index()
    baseline = gap.OpeningGapModel('overnight_sign',model.prior,gap.OVERNIGHT_SIGNAL)
    rows['probability_up'] = model.predict(rows)
    rows['control_overnight_sign'] = baseline.predict(rows)
    original = final.loc[final.ticker.eq(control)].set_index(['date','ticker']).sort_index()
    check = panel.loc[original.index]
    matches = np.isclose(check[list(model.columns)],original[list(model.columns)],rtol=1e-7,atol=1e-10,equal_nan=True)
    mismatches = dict(zip(model.columns,(~matches).sum(axis=0).tolist(),strict=True))
    control_p = model.predict(check)
    result = roster.run(predictions,membership,changes,SourceStore(prices),previous,rows)
    if action_tables:
        action_report = actions.score_study(calendar,reference,predictions,membership,action_tables,
                                            grid=required,supplements=rows)
        effects = action_report['review_rosters']
        for base_arm,adjusted in [('reconstructed','original_coverage'),('transfer_replay','full_transfer')]:
            expected = result[base_arm]['score']
            baseline_score = effects[adjusted]['reconstruction']['baseline']
            if any(expected[k] != baseline_score[k] for k in ('expected','correct','known','answered','recall')):
                raise ValueError('Corporate-action grid disagrees with original roster evaluation')
        result['company_actions'] = action_report
    ablations = {}
    for group,columns in gap.BASE_GROUPS.items():
        keep = set(columns)
        for mode,omit in [('only',set(model.columns)-keep),('without',keep)]:
            variant = rows.assign(probability_up=model.predict(rows.drop(columns=list(omit),errors='ignore')))
            ablations[f'{mode}_{group}'] = dict(score=gap._metrics(variant,targets),
                                                 paired_to_full=gap._paired_hits(variant,rows.probability_up))
    result['transfer_diagnostics'] = dict(
        model=fold['model_version'], model_sha256=report['artifacts']['models.joblib'],
        sealed_probabilities_reproduced=len(final), sources=provenance,
        reviews=[{k:v for k,v in json.loads(p.read_bytes()).items() if k in ('url','received_at','sha256')} for p in reviews],
        control=dict(symbol=control,expected=len(original),
                     matching_directions=int(np.sum((control_p>=.5)==original.probability_up.ge(.5))),
                     matching_probabilities=int(np.isclose(control_p,original.probability_up,rtol=0,atol=1e-12).sum()),
                     differing_feature_rows={k:v for k,v in mismatches.items() if v}),
        added=gap._metrics(rows,targets), added_paired_to_night=gap._paired_hits(rows,rows.control_overnight_sign),
        missing_inputs={c:[f'{d:%Y-%m-%d}/{s}' for d,s in rows.loc[rows[c].isna(),['date','ticker']].itertuples(index=False)]
                        for c in model.columns if rows[c].isna().any()}, masked_inputs=ablations)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('study','reference','calendar','membership','prices','candles','sources'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--reviews',type=Path,nargs='+',required=True)
    parser.add_argument('--action-tables',type=Path,nargs='+',help='TWSE ex-rights tables for a matched action comparison')
    parser.add_argument('--previous',type=pd.Timestamp,required=True)
    with threadpool_limits(limits=1):
        result = run(**vars(parser.parse_args()))
    print(json.dumps(result,allow_nan=False,indent=2))


if __name__ == '__main__':
    main()
