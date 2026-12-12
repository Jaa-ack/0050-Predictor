"""Revisit sealed 20:00 weights and compare source combinations on fixed-ten folds."""

import argparse
import io
import json
import os
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.research_horizon_factor_pair import historical_cash, horizon_cash
from scripts.research_opening_horizons import build_inputs, load_input
from scripts.research_opening_roster_replay import grids, review
from twquant import horizon_weight_study
from twquant.direction_audit import load_membership_snapshot
from twquant.features import point_in_time_join
from twquant.horizon_next.features import build_panel
from twquant.horizon_next.operations import RUNTIME, source_sha
from twquant.horizon_next.validation import KEYS, paired_scores, trial
from twquant.horizon_weight_study import linear_weights, run_horizon
from twquant.margin_flow import add_margin_features
from twquant.opening_gap import _sha, _write_json
from twquant.opening_horizons import GROUPS, HORIZONS
from twquant.taifex_history import parse_taifex_history, taifex_night_events
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


ADDITIONS = {
    'us_equity': GROUPS['us'][:2],
    'volatility_index': (GROUPS['us'][2],'f_hws_vix_change_5'),
    'tx_night': GROUPS['night']+('f_hws_tx_volume_ratio',),
    'sector_futures': ('f_hws_te_relative_tx','f_hws_tf_relative_tx'),
    'currency': GROUPS['fx'],
    'adr': GROUPS['adr'],
    'foreign_flow': GROUPS['flow'][:2],
    'trust_flow': GROUPS['flow'][2:],
    'margin_long': ('f_margin_finance_balance_change','f_margin_finance_mean5','f_margin_finance_utilization'),
    'margin_short': ('f_margin_short_balance_change','f_margin_short_mean5','f_margin_short_utilization'),
    'us_rates': ('f_hws_term_spread','f_hws_dgs10_change_5'),
    'anchors': ('f_price_high_distance_20','f_price_high_distance_60','f_price_low_distance_60','f_price_weighted_typical_distance_20'),
    'relative_strength': ('f_normalized_return_5','f_normalized_return_20','f_residual_return_5','f_residual_return_20'),
    'asymmetric_risk': ('f_price_semivariance_ratio','f_price_garman_klass_20'),
    'candles': ('f_price_signed_streak','f_price_upper_wick','f_price_lower_wick','f_price_gap_exhaustion'),
    'market_breadth': ('f_market_breadth','f_market_volatility_rank'),
    'cross_market_beta': ('f_hws_tx_beta','f_hws_spy_beta'),
}


def _safe_out(path):
    if not path.resolve().is_relative_to(RUNTIME) or path.resolve() == RUNTIME or path.exists():
        raise ValueError('Choose a new private output below artifacts/horizon-next')
    return path


def load_seal(args):
    manifest = json.loads((args.baseline/'report.json').read_bytes())
    if (manifest['evidence_kind'] != 'historical_reconstruction' or
            tuple(manifest['training_tickers']) != TRAINING_TICKERS or
            manifest['label'] != 'future_raw_open_over_anchor_raw_close'):
        raise ValueError('Expected the original 20:00 research manifest')
    for filename, checksum in manifest['artifacts'].items():
        if filename not in {'models.joblib','predictions.parquet'} or _sha(args.baseline/filename) != checksum:
            raise ValueError('Sealed predictions or models failed their fingerprint')
    source_files = {str(x) for x in (args.history,args.transfer_bars,args.calendar,args.events,args.flows,
                                      args.night,args.fx,args.fx.with_suffix('.meta.json'),args.membership,*args.reviews)}
    supplied = {path: checksum for path,checksum in manifest['inputs'].items() if str(Path(path)) in source_files}
    if len(supplied) != len(source_files) or any(_sha(path) != checksum for path,checksum in supplied.items()):
        raise ValueError('Archived source checksum mismatch')
    predictions = pd.read_parquet(args.baseline/'predictions.parquet')
    return manifest, predictions, joblib.load(args.baseline/'models.joblib')


def _daily_changes(panel, calendar, events, futures):
    fields = events.loc[events.feature.isin(['fred_DGS10','fred_DGS2']) & events.data_kind.eq('historical')].copy()
    if fields.empty or not fields.ticker.eq('*').all():
        raise ValueError('Expected archived common FRED interest-rate observations')
    daily = pd.DataFrame(dict(ticker='*',date=calendar,
                              decision_ts=calendar.tz_localize('Asia/Taipei').tz_convert('UTC')+pd.Timedelta(hours=20)))
    rates = point_in_time_join(daily,fields)
    common_vintage = rates.f_ext_fred_DGS10_age_days.eq(rates.f_ext_fred_DGS2_age_days)
    rates['f_hws_term_spread'] = (rates.f_ext_fred_DGS10-rates.f_ext_fred_DGS2).where(common_vintage)
    rates['f_hws_dgs10_change_5'] = rates.f_ext_fred_DGS10.diff(5)
    volatility = panel.loc[panel.ticker.isin(TRAINING_TICKERS),['date','f_ext_fred_VIXCLS']]
    if volatility.groupby('date').f_ext_fred_VIXCLS.nunique().gt(1).any():
        raise ValueError('Conflicting common VIX input on a market date')
    vix = volatility.groupby('date').f_ext_fred_VIXCLS.first().reindex(calendar)
    rates['f_hws_vix_change_5'] = vix.pct_change(5,fill_method=None).to_numpy()
    night = taifex_night_events(parse_taifex_history(futures.read_bytes()))
    previous = pd.Series(calendar[:-1],index=calendar[1:])
    good = night.loc[night.reference_date.eq(night.trade_date.map(previous))]
    values = good.pivot(index='trade_date',columns='feature',values='value')
    rates['f_hws_tx_volume_ratio'] = rates.date.map(values['taifex_tx_night_volume_ratio'])
    for contract in ('te','tf'):
        relative = values.get(f'taifex_{contract}_night_return',pd.Series(np.nan,index=values.index))
        rates[f'f_hws_{contract}_relative_tx'] = rates.date.map(relative-values['taifex_tx_night_return'])
    return rates[['date',*(c for c in rates if c.startswith('f_hws_'))]]


def add_sources(panel, prices, calendar, args):
    technical = build_panel(prices.assign(warmup=True),calendar,adjusted=False)
    new_price_fields = tuple(c for source in ('anchors','relative_strength','asymmetric_risk','candles','market_breadth')
                             for c in ADDITIONS[source])
    panel = panel.merge(technical[['date','ticker',*new_price_fields]],on=['date','ticker'],how='left',validate='one_to_one')
    rates = _daily_changes(panel,calendar,pd.read_csv(args.events,dtype={'ticker':str},low_memory=False),args.night)
    panel = panel.merge(rates,on='date',how='left',validate='many_to_one')
    panel['f_hws_tx_beta'] = panel.f_beta_60*panel.f_tx_completed_night_return
    panel['f_hws_spy_beta'] = panel.f_beta_60*panel.f_ext_fmp_spy_return1
    # The archived convention publishes T-2 at T 21:00. One extra exchange
    # session makes the dated T-3 quantities eligible for a 20:00 decision.
    margin = add_margin_features(panel[['date','ticker','decision_ts']].assign(
        decision_ts=panel.decision_ts+pd.Timedelta(hours=1)),pd.read_csv(args.margin,dtype={'stock_id':str}),lag_sessions=3)
    for c in (*ADDITIONS['margin_long'],*ADDITIONS['margin_short']):
        panel[c] = margin[c]
    return panel.replace([np.inf,-np.inf],np.nan)


def audit_prefix(full,prices,calendar,symbols,args,cutoffs):
    columns = tuple(c for c in full if c.startswith('f_'))
    checks = []
    for stop in cutoffs:
        known = prices.loc[prices.date.le(stop)]
        dates = calendar[calendar <= stop]
        base = build_inputs(known,known,dates,symbols,args)
        revised = add_sources(base,known,dates,args).set_index(['date','ticker']).sort_index()
        reference = full.loc[full.date.le(stop)].set_index(['date','ticker']).sort_index()
        equal = np.isclose(revised[list(columns)],reference[list(columns)],atol=1e-12,rtol=1e-10,equal_nan=True)
        if not reference.index.equals(revised.index) or not equal.all():
            raise ValueError('Source study prefix replay differs from the same sealed dates')
        checks.append(dict(date=str(stop.date()),compared_cells=int(equal.size)))
    return checks


def _source_weights(model):
    base = model.base
    estimator = base.estimator
    if hasattr(estimator,'source_weights'):
        experts = {name:linear_weights(expert,columns) for name,columns,expert,_ in estimator.experts}
        data = dict(group_logit_coefficients=estimator.source_weights(),within_group_slope=experts)
    else:
        data = dict(standardized_logit_coefficients=linear_weights(estimator,base.columns))
    if model.calibrator is not None:
        data['calibration'] = dict(slope=float(model.calibrator.coef_[0,0]),
                                   intercept=float(model.calibrator.intercept_[0]))
    return dict(data,training_prior=base.prior)


def audit_legacy(sealed, panel, fitted, choice, horizon):
    data = sealed.merge(panel, on=['date','ticker'], how='left', validate='one_to_one',
                        suffixes=('','_panel'))
    predicted = fitted.predict(data)
    error = np.abs(predicted-data.reference)
    if error.max() > 1e-9 or not np.allclose(data.actual_return,data[f'return_{horizon}'],equal_nan=True):
        raise ValueError('Failed to reproduce sealed probabilities or raw opening labels')
    group_masks = {group:tuple(column for column in fields if column in fitted.base.columns)
                   for group,fields in GROUPS.items()}
    individual = {column:(column,) for column in fitted.base.columns}
    comparisons = {}
    for prefix,masks in [('source',group_masks),('feature',individual)]:
        for label,columns in masks.items():
            if not columns:
                continue
            masked = data.assign(**dict.fromkeys(columns,np.nan))
            forecast = data[[*KEYS,'actual_return','reference','reference_threshold']].assign(
                candidate=fitted.predict(masked),candidate_threshold=choice)
            score = paired_scores(forecast)[str(horizon)]
            comparisons[f'{prefix}:{label}'] = {field:score[field] for field in
               ('accuracy','date_delta','rescued','added_errors','brier','brier_skill','interval','minimum_stock_accuracy','recall')}
    return dict(max_probability_error=float(error.max()), probabilities_reproduced=len(data),
                threshold=float(choice), **_source_weights(fitted), mask_comparisons=comparisons)


def tx_windows(content, anchor):
    """Last trade before each cutoff on the same known monthly TX contract."""
    if len(content) > 30_000_000:
        raise ValueError('TAIFEX archive exceeds size bound')
    fields = ['成交日期','商品代號','到期月份(週別)','成交時間','成交價格']
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        files = archive.infolist()
        if len(files)!=1 or files[0].flag_bits & 1 or files[0].file_size>200_000_000:
            raise ValueError('Expected one bounded unencrypted TAIFEX tick file')
        with archive.open(files[0]) as file:
            data = pd.read_csv(file,encoding='cp950',usecols=fields,dtype=str)
    day,ticker,expiry,clock,price = (data[c].str.strip() for c in fields)
    matching = (day.eq(anchor.strftime('%Y%m%d')) & ticker.eq('TX') &
                expiry.str.fullmatch(r'[0-9]{6}',na=False) & expiry.ge(anchor.strftime('%Y%m'))
                & clock.str.fullmatch(r'[0-9]{6}',na=False))
    earlier = matching & clock.ge('150000') & clock.lt('195000')
    if not earlier.any():
        return None
    month = expiry[earlier].min()
    matched = pd.DataFrame(dict(clock=clock,price=price)).loc[
        matching & expiry.eq(month) & clock.ge('150000') & clock.lt('195500')].sort_values('clock',kind='stable')
    snapshots = [float(matched.loc[matched.clock.lt(limit),'price'].iloc[-1]) for limit in ('195000','195500')]
    if not all(value > 0 and np.isfinite(value) for value in snapshots):
        raise ValueError('Invalid last trade for a TAIFEX snapshot')
    return month,*snapshots


def replay_night(panel, calendar, archive, futures, membership, reviews, fitted, frozen_end):
    """A prior-declared T+1 rule on the separately archived October exchange ticks."""
    history = parse_taifex_history(futures.read_bytes())
    closes = history.loc[history.contract.eq('TX') & history.session.eq('regular')].set_index(
        ['trade_date','expiry']).close
    roots = load_membership_snapshot(membership)
    days = {}
    source_shas = {}
    for path in sorted(archive.glob('Daily_????_??_??.zip')):
        target = pd.to_datetime(path.stem.removeprefix('Daily_'),format='%Y_%m_%d')
        if target not in calendar or target <= frozen_end:
            continue
        index = calendar.get_loc(target)
        if index < 1:
            continue
        anchor = calendar[index-1]
        raw = path.read_bytes()
        source_shas[str(target.date())] = _sha(path)
        snap = tx_windows(raw,anchor)
        days[anchor] = np.nan,np.nan
        if snap is None:
            continue
        expiry, early, late = snap
        close = closes.get((anchor,expiry),np.nan)
        if np.isfinite(close) and close > 0:
            days[anchor] = (early/close-1,late/close-1)
    if not days or max(days)>pd.Timestamp(roots['as_of']):
        raise ValueError('The separate night replay requires dated roster coverage')
    roster = grids(pd.DatetimeIndex(list(days)),roots['tickers'],[review(path) for path in reviews])
    keys = pd.DataFrame([(day,s) for day,symbols in sorted(roster.items()) for s in sorted(symbols)],columns=['date','ticker'])
    data = keys.merge(panel,on=['date','ticker'],how='left',validate='one_to_one').assign(horizon=1)
    data = data.rename(columns={'return_1':'actual_return'})
    threshold = fitted['dual_recall']['threshold']
    historical = fitted['candidates'][fitted['dual_recall']['model']].predict(data)
    values = pd.DataFrame.from_dict(days,orient='index',columns=['early','late'])
    forecasts = data[[*KEYS,'actual_return']].assign(reference=historical,reference_threshold=threshold)
    for col in ('early','late'):
        sign = np.sign(data.date.map(values[col]))
        odds = logit(np.clip(historical,1e-6,1-1e-6)) + .2*sign.fillna(0)
        forecasts[col] = expit(odds)
        forecasts[col+'_threshold'] = threshold
    comparisons = {f'{name}_vs_{baseline}':paired_scores(forecasts,name,baseline)['1'] for name,baseline in
                   [('early','reference'),('late','reference'),('late','early')]}
    return dict(evidence='historical_exchange_time_replay', original_receipt_verified=False,
                source_sha256=source_shas, first_anchor=str(min(days).date()),last_anchor=str(max(days).date()),
                anchors=len(days), covered=int(values.notna().all(axis=1).sum()),shock_log_odds=.2,
                sign_reversals=int((np.sign(values.early)!=np.sign(values.late)).where(values.notna().all(axis=1),False).sum()),
                comparisons=comparisons)


def run(args):
    out = _safe_out(args.out)
    source_version = source_sha()
    script_sha = _sha(__file__)
    study_sha = _sha(horizon_weight_study.__file__)
    manifest, predictions, models = load_seal(args)
    prices, labels, calendar, received, quality = load_input(args)
    cohort = predictions.loc[predictions.phase.eq('final') & predictions.in_basket]
    transfers = predictions.loc[predictions.phase.eq('final') & predictions.ticker.isin(DEFAULT_EVALUATION_TICKERS)]
    symbols = sorted(set(cohort.ticker)|set(DEFAULT_EVALUATION_TICKERS)|set(TRAINING_TICKERS))
    panel = build_inputs(prices,labels,calendar,symbols,args)
    overlay = add_sources(panel,prices,calendar,args)
    first = calendar.get_loc(cohort.date.min())
    prefixes = audit_prefix(overlay,prices,calendar,symbols,args,[calendar[first-1],calendar[first+63]])
    outcomes, rows = {}, []
    cash, coverage = historical_cash(args.actions)
    inputs = {str(path):_sha(path) for path in (args.margin,*args.actions,
          *(path.with_suffix('.meta.json') for path in args.actions),args.baseline/'report.json',
          args.baseline/'models.joblib',args.baseline/'predictions.parquet')}
    records = dict(input_sha256=inputs, archived_input_sha256=manifest['inputs'],
                   code_sha256=source_version,script_sha256=script_sha,study_sha256=study_sha,
                   historical_receipt_assumptions={'price':'end_of_day_archive','flow':'two_session_delay',
                        'margin':'three_session_delay_from_21:00_release_convention','fx':'prior_exchange_session',
                        'night':'already completed night session ascribed to T',
                        'cash':'effective-date data acquired later, analyzed separately'})
    # Each horizon has a reproducible single-factor battery in the private experiment registry.
    out.mkdir(parents=True,mode=0o700)
    for horizon in HORIZONS:
        sealed = cohort.loc[cohort.horizon.eq(horizon)].copy()
        test_transfer = transfers.loc[transfers.horizon.eq(horizon)].copy()
        old = models[horizon]
        name = old['dual_recall']['model'] if horizon==1 else old['selected']
        threshold = float(old['dual_recall']['threshold']) if horizon==1 else .5
        for frame in (sealed,test_transfer):
            frame['reference'] = frame.control_dual_recall if horizon==1 else frame.probability_up
            frame['reference_threshold'] = threshold
            frame['f_cash_yield'] = horizon_cash(frame,cash,coverage)
        if len(sealed)!=6300 or sealed.groupby('date').ticker.nunique().ne(50).any() or sealed.duplicated(KEYS).any():
            raise ValueError('The original reconstructed 126-by-50 roster is required')
        history = predictions.loc[predictions.phase.eq('development') & predictions.horizon.eq(horizon)].copy()
        history['f_cash_yield'] = horizon_cash(history,cash,coverage)
        study_panel = overlay.rename(columns={f'return_{horizon}':'actual_return',f'target_date_{horizon}':'target_date',
                                               f'label_available_at_{horizon}':'label_available_at'})
        label_check = sealed.merge(study_panel[['date','ticker','actual_return']],on=['date','ticker'],how='left',
                                   validate='one_to_one',suffixes=('','_reconstructed'))
        if not np.allclose(label_check.actual_return,label_check.actual_return_reconstructed,equal_nan=True):
            raise ValueError('The extended study changed a sealed label')
        with trial(out.parent,'T+'+str(horizon)+' paired source, calibration and weight comparisons',
                   dict(records,horizon=horizon,recipes=ADDITIONS)) as (ident,result):
            legacy = audit_legacy(sealed,panel,old['candidates'][name],threshold,horizon)
            data, forecasts = run_horizon(study_panel,history,sealed,test_transfer,calendar,horizon,ADDITIONS)
            result.update(data,legacy=legacy, trial_id=ident)
            outcomes[str(horizon)] = result
        rows.append(forecasts)
        print('T+'+str(horizon), 'locked development choice:',data['selection'],flush=True)
    if (source_version != source_sha() or script_sha != _sha(__file__)
            or study_sha != _sha(horizon_weight_study.__file__)):
        raise ValueError('Study code changed during the run')
    pd.concat(rows,ignore_index=True).to_parquet(out/'predictions.parquet',index=False)
    night = replay_night(panel,calendar,args.ticks,args.night,args.membership,args.reviews,models[1],cohort.date.max())
    report = dict(records, evidence='historical_reconstruction',actual_issue_days=0,training_tickers=TRAINING_TICKERS,
                  historical_dates=[str(d.date()) for d in sorted(cohort.date.unique())],prefix_audit=prefixes,
                  official_price_audit=quality,official_receipt_sha256={str(d):r['sha256'] for d,r in received.items()},
                  output_sha256=_sha(out/'predictions.parquet'),by_horizon=outcomes,night_window_replay=night)
    _write_json(out/'report.json',report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('baseline','history','transfer-bars','calendar','official-bars','events','flows','night','fx','adr','margin',
                 'membership','ticks','out'):
        parser.add_argument('--'+path,type=Path,required=True)
    parser.add_argument('--actions',type=Path,nargs='+',required=True)
    parser.add_argument('--reviews',type=Path,nargs='+',required=True)
    args = parser.parse_args()
    os.umask(0o077)
    run(args)


if __name__ == '__main__':
    main()
