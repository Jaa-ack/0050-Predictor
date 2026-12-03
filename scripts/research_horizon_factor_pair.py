"""Matched shadow comparison of retrospective cash actions and institutional flow."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.research_opening_company_actions import parse, verify_source
from twquant.features import _timestamps
from twquant.institutional_flow import add_institutional_flow_features
from twquant.opening_gap import _linear_estimator, _paired_hits, _sessions, _sha, _write_json
from twquant.opening_horizons import GROUPS, HORIZONS, decision_time, paired_date_blocks, score_forecast
from twquant.universe import TRAINING_TICKERS


def historical_cash(paths):
    frames, spans = [], []
    for path in paths:
        document = json.loads(path.read_bytes())
        meta = json.loads(path.with_suffix('.meta.json').read_bytes())
        if meta['sha256'] != _sha(path):
            raise ValueError('Corporate action snapshot fingerprint mismatch')
        verify_source(meta, document)
        dates = [pd.to_datetime(document[key],format='%Y%m%d') for key in ('strDate','endDate')]
        reading = parse(document)[['date','ticker']]
        fields = pd.DataFrame(document['data'],columns=document['fields'])
        amount = pd.to_numeric(fields['權值+息值'].str.replace(',','',regex=False),errors='coerce')
        reading = reading.assign(cash=amount).loc[fields['權/息'].eq('息') & amount.gt(0) & np.isfinite(amount)]
        frames.append(reading)
        spans.append(tuple(dates))
    events = pd.concat(frames,ignore_index=True).drop_duplicates()
    if events.duplicated(['date','ticker']).any():
        raise ValueError('Conflicting retrospective action amounts')
    connected = []
    for left,right in sorted(spans):
        if connected and left <= connected[-1][1]+pd.Timedelta(days=1):
            connected[-1] = (connected[-1][0],max(connected[-1][1],right))
        else:
            connected.append((left,right))
    return events,connected


def horizon_cash(rows, events, covered):
    """Cash from effective dates after T through the target; open price is never an input."""
    visible = pd.Series(False,index=rows.index)
    for first,last in covered:
        visible |= rows.date.ge(first) & rows.target_date.le(last)
    amount = pd.Series(0.,index=rows.index)
    for ticker, positives in events.groupby('ticker'):
        mask = rows.ticker.eq(ticker) & visible
        segment = rows.loc[mask]
        actions = positives.sort_values('date')
        days = actions.date.to_numpy(dtype='datetime64[ns]')
        sums = np.r_[0.,actions.cash.cumsum()]
        start = np.searchsorted(days,segment.date.to_numpy(dtype='datetime64[ns]'),side='right')
        end = np.searchsorted(days,segment.target_date.to_numpy(dtype='datetime64[ns]'),side='right')
        amount.loc[mask] = sums[end]-sums[start]
    return (amount/rows.reference_close.where(rows.reference_close.gt(0))).where(visible)


def comparison(predictions, flow, calendar, cash, spans):
    calendar = _sessions(pd.read_csv(calendar,usecols=['date']).date)
    universe = sorted(set(predictions.ticker))
    grid = pd.MultiIndex.from_product([calendar,universe],names=['date','ticker']).to_frame(index=False)
    grid['decision_ts'] = grid.date.dt.tz_localize('Asia/Taipei') + pd.Timedelta(hours=20)
    history = pd.read_csv(flow,dtype={'stock_id':str})
    flow_grid = add_institutional_flow_features(grid,history,lag_sessions=2)
    predictors = predictions.merge(flow_grid[['date','ticker',*GROUPS['flow']]],
                                   on=['date','ticker'],how='left',validate='many_to_one')
    predictors['f_cash_yield'] = horizon_cash(predictors,cash,spans)
    details, scored = {}, []
    variants = {
        'recalibrated': ['base_margin'],
        'with_cash': ['base_margin','f_cash_yield'],
        'with_flow': ['base_margin',*GROUPS['flow']],
        'with_both': ['base_margin','f_cash_yield',*GROUPS['flow']],
    }
    with threadpool_limits(limits=1):
        for horizon in HORIZONS:
            rows = predictors.loc[predictors.horizon.eq(horizon)].copy()
            p = rows.control_dual_recall if horizon == 1 else rows.probability_up
            threshold = rows.dual_recall_threshold if horizon == 1 else .5
            rows['archive'] = p.ge(threshold).astype(float).where(p.between(0,1))
            rows['base_margin'] = rows.control_price_linear-.5
            held = rows.loc[rows.phase.eq('final') & rows.in_basket].copy()
            if len(held)!=6300 or held.groupby('date').ticker.nunique().ne(50).any():
                raise ValueError('Expected the original common 126-by-50 evaluation grid')
            train = rows.loc[rows.phase.eq('development') & rows.ticker.isin(TRAINING_TICKERS)
                             & _timestamps(rows.label_available_at,'label_available_at',allow_missing=True).lt(
                                 decision_time(held.date.min()))
                             & rows.actual_return.notna() & rows.f_cash_yield.notna()].copy()
            if (set(train.ticker) != set(TRAINING_TICKERS) or train.date.nunique() < 63
                    or not train.f_cash_yield.gt(0).any()):
                raise ValueError('Insufficient matched fixed-ten development observations')
            y = train.actual_return.gt(0)
            for name,columns in variants.items():
                model = _linear_estimator().fit(train[columns],y)
                held[name] = model.predict_proba(held[columns])[:,1]
            scores = {}
            for name in ('archive',*variants,'always_up'):
                if name == 'always_up':
                    held[name] = 1.
                pair = held.assign(probability_up=held[name].ge(.5).astype(float).where(held[name].notna()))
                scores[name] = dict(score=score_forecast(held,name),paired_to_archive=_paired_hits(pair,held.archive),
                                    paired_to_recalibrated=_paired_hits(pair,held.recalibrated),
                                    interval_to_recalibrated=paired_date_blocks(
                                        held,horizon,'recalibrated',candidate=name))
            removal = {}
            for name,base in (('cash','with_flow'),('flow','with_cash')):
                pair = held.assign(probability_up=held.with_both.ge(.5).astype(float))
                removal[name] = dict(paired=_paired_hits(pair,held[base]),
                                     interval=paired_date_blocks(held,horizon,base,candidate='with_both'))
            details[str(horizon)] = dict(training_rows=len(train),training_dates=train.date.nunique(),
                 training_last_label=train.label_available_at.max().isoformat(),
                 cash_event_rows=int(held.f_cash_yield.gt(0).sum()),cash_known=int(held.f_cash_yield.notna().sum()),
                 flow_known=int(held[list(GROUPS['flow'])].notna().any(axis=1).sum()),
                 scores=scores,incremental_given_other=removal)
            scored.append(held[['date','ticker','target_date','horizon','actual_return','archive',
                                *variants,'always_up','f_cash_yield',*GROUPS['flow']]])
    return details,pd.concat(scored,ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('baseline','calendar','flow','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--actions',type=Path,nargs='+',required=True)
    args = parser.parse_args()
    source = args.baseline/'predictions.parquet'
    manifest = json.loads((args.baseline/'report.json').read_bytes())
    if (manifest['evidence_kind']!='historical_reconstruction'
            or manifest['artifacts']['predictions.parquet']!=_sha(source)
            or tuple(manifest['training_tickers'])!=TRAINING_TICKERS):
        parser.error('Expected the signed-off fixed-ten historical baseline')
    actions, spans = historical_cash(args.actions)
    scores,rows = comparison(pd.read_parquet(source),args.flow,args.calendar,actions,spans)
    files = [source,args.calendar,args.flow,*args.actions,*(p.with_suffix('.meta.json') for p in args.actions)]
    os.umask(0o077)
    args.out.mkdir(parents=True,exist_ok=False)
    rows.to_parquet(args.out/'paired.parquet',index=False)
    report = dict(evidence='historical_reconstruction',timely_actual_factor_sessions=0,
                  publication_dates_verified=False,training_tickers=TRAINING_TICKERS,
                  company='Cash-only effective-date proxy from a subsequently acquired result table',
                  flow='FinMind reconstructed with two-session lag',inputs={str(p):_sha(p) for p in files},
                  by_horizon=scores)
    _write_json(args.out/'report.json',report)
    for h,x in scores.items():
        print(h,{key:round(value['score']['accuracy']*100,2) for key,value in x['scores'].items()},
              'cash_event_rows',x['cash_event_rows'],'flow_known',x['flow_known'])


if __name__ == '__main__':
    main()
