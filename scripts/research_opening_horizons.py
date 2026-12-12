"""Run the offline 20:00 opening-horizon research from archived inputs."""
import argparse
import json
from pathlib import Path
import os

import joblib
import numpy as np
import pandas as pd

from scripts.research_opening_adr import ISSUERS, load_bars
from scripts.research_opening_book import bar_receipts
from scripts.research_opening_regional import snapshot
from scripts.research_opening_roster_replay import grids, review
from twquant.direction_audit import load_membership_snapshot
from twquant.features import build_features
from twquant.institutional_flow import add_institutional_flow_features
from twquant.opening_gap import LOCAL, _sessions, _sha, _write_json
from twquant.opening_horizons import DECISION, GROUPS, HORIZONS, build_targets, run_backtest
from twquant.taifex_history import parse_taifex_history, taifex_night_events
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


PRICE_FIELDS = ['date', 'ticker', 'open', 'high', 'low', 'close', 'adj_close', 'volume', 'available_at']


def align_market_events(frame, night, currency, adr):
    if night:
        events = taifex_night_events(parse_taifex_history(night.read_bytes()))
        tx = events.loc[events.contract.eq('TX')].copy()
        previous = pd.Series(frame.date.unique()).sort_values(ignore_index=True)
        expected = dict(zip(previous[1:], previous[:-1], strict=True))
        tx = tx.loc[tx.reference_date.eq(tx.trade_date.map(expected))]
        night_features = tx.pivot(index='trade_date', columns='feature', values='value')
        for measure in ('return', 'range'):
            frame['f_tx_completed_night_' + measure] = frame.date.map(night_features['taifex_tx_night_' + measure])
    if currency:
        raw, _ = snapshot(currency)
        series = pd.DataFrame(json.loads(raw)).set_index('日期').NTD_USD.astype(float)
        series.index = pd.to_datetime(series.index, format='%Y%m%d')
        if not series.index.is_unique or not (np.isfinite(series) & series.gt(0)).all():
            raise ValueError('Invalid historical USD/TWD series')
        date_index = pd.DatetimeIndex(sorted(frame.date.unique()))
        prior_fx = series.sort_index().pct_change(fill_method=None).reindex(date_index).shift()
        frame['f_prior_usdtwd_return'] = frame.date.map(prior_fx)
    if adr:
        us, _ = load_bars(adr)
        spy = us['SPY'][0]
        frame['f_issuer_adr_excess'] = np.nan
        for ticker, symbol in ISSUERS.items():
            if symbol not in us:
                continue
            relative = (1 + us[symbol][0].reindex(spy.index)) / (1 + spy) - 1
            available = (relative.index + pd.Timedelta(hours=17)).tz_localize('America/New_York').tz_convert('UTC')
            rows = frame.loc[frame.ticker.eq(ticker), ['decision_ts']].sort_values('decision_ts')
            observed = pd.DataFrame({'decision_ts': available.astype(rows.decision_ts.dtype),
                                     'value': relative.to_numpy()})
            aligned = pd.merge_asof(rows, observed, on='decision_ts', tolerance=pd.Timedelta(days=5))
            frame.loc[rows.index, 'f_issuer_adr_excess'] = aligned.value.to_numpy()
    return frame


def load_input(args):
    def load_prices(path):
        frame = pd.read_parquet(path, columns=PRICE_FIELDS + ['availability_basis', 'source'])
        if not frame.availability_basis.eq('reconstructed_eod').all() or not frame.source.eq('fugle').all():
            raise ValueError('Expected the archived Fugle historical price snapshots')
        return frame[PRICE_FIELDS].copy()

    primary = load_prices(args.history)
    transfers = load_prices(args.transfer_bars)
    overlap = pd.MultiIndex.from_frame(transfers[['date', 'ticker']]).isin(
        pd.MultiIndex.from_frame(primary[['date', 'ticker']]))
    prices = pd.concat([primary, transfers.loc[~overlap]], ignore_index=True)
    calendar = _sessions(pd.read_csv(args.calendar, usecols=['date']).date)
    if prices.date.max() != calendar[-1] or not calendar.equals(_sessions(
            sorted(prices.loc[prices.ticker.isin(TRAINING_TICKERS), 'date'].unique()))):
        raise ValueError('The fixed-ten history must span the authoritative research calendar')
    observed_days = sorted(pd.to_datetime([p.stem for p in args.official_bars.glob('????????.json')],
                                          format='%Y%m%d').date)
    official, receipts = bar_receipts(args.official_bars, observed_days)
    amended = prices.set_index(['date', 'ticker'])
    available_symbols = set(prices.ticker)
    cross_check = dict(paired=0, open_mismatches=0, close_mismatches=0)
    extra = []
    for day, rows in official.items():
        date = pd.Timestamp(day)
        for ticker, (opening, close) in rows.items():
            if ticker not in available_symbols:
                continue
            if date > calendar[-1]:
                extra.append(dict(date=date, ticker=ticker, open=opening, close=close,
                                  volume=float(opening is not None),
                                  available_at=pd.Timestamp(receipts[day]['received_at']).tz_convert('UTC')))
            elif (date, ticker) in amended.index and opening and close:
                state = amended.loc[(date, ticker)]
                cross_check['paired'] += 1
                cross_check['open_mismatches'] += int(not np.isclose(state.open, opening, atol=1e-8, rtol=0))
                cross_check['close_mismatches'] += int(not np.isclose(state.close, close, atol=1e-8, rtol=0))
    label_prices = pd.concat([prices, pd.DataFrame(extra)], ignore_index=True) if extra else prices
    extended = _sessions(sorted(set(calendar) | {r['date'] for r in extra}))
    return prices, label_prices, extended, receipts, cross_check


def build_inputs(prices, label_prices, calendar, symbols, args):
    external = None
    if args.events:
        events = pd.read_csv(args.events, dtype={'ticker': str}, low_memory=False)
        allowed = {feature.removeprefix('f_ext_') for feature in GROUPS['us']}
        external = events.loc[events.feature.isin(allowed) & events.data_kind.eq('historical')].copy()
    # Ex-post adjustment levels are used for the sensitivity label only.
    feature_prices = prices.assign(adj_close=prices.close)
    features = build_features(feature_prices, external=external, mode='postclose')
    features = features.loc[features.ticker.isin(symbols)].reset_index(drop=True)
    close = features.close.where(features.available_at.le(features.decision_ts) & features.volume.gt(0))
    features['f_return_30'] = close.groupby(features.ticker).pct_change(30, fill_method=None)
    if args.flows:
        flows = pd.read_csv(args.flows, dtype={'stock_id': str})
        features = add_institutional_flow_features(features, flows, lag_sessions=2)
    features = align_market_events(features, args.night, args.fx, args.adr)
    columns = ['date', 'ticker', *(c for names in GROUPS.values() for c in names)]
    features = features.reindex(columns=columns).replace([np.inf, -np.inf], np.nan)
    return build_targets(label_prices, calendar, symbols).merge(features, on=['date', 'ticker'],
                                                               how='left', validate='one_to_one')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('history', 'transfer-bars', 'calendar', 'membership', 'official-bars', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    for key in ('events', 'flows', 'night', 'fx', 'adr'):
        parser.add_argument('--' + key, type=Path)
    parser.add_argument('--reviews', nargs='+', type=Path, required=True)
    parser.add_argument('--test-start', type=pd.Timestamp, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new private output directory')

    prices, label_prices, calendar, receipts, cross_check = load_input(args)
    anchor = load_membership_snapshot(args.membership)
    start = calendar.get_loc(args.test_start)
    test_days = calendar[start:start + 126]
    if len(test_days) != 126 or test_days[-1] > pd.Timestamp(anchor['as_of']):
        parser.error('Expected 126 consecutive sessions at or before the roster snapshot')
    roster = grids(test_days, anchor['tickers'], [review(path) for path in args.reviews])
    symbols = sorted(set().union(*roster.values(), TRAINING_TICKERS, DEFAULT_EVALUATION_TICKERS))
    frame = build_inputs(prices, label_prices, calendar, symbols, args)
    results, predictions, models = run_backtest(frame, calendar, roster)

    files = [args.history, args.transfer_bars, args.calendar, args.membership, *args.reviews]
    files.extend(p for p in (args.events, args.flows, args.night, args.fx) if p)
    if args.fx:
        files.append(args.fx.with_suffix('.meta.json'))
    report = dict(evidence_kind='historical_reconstruction', timely_issued_sessions=0,
                  decision='20:00 Asia/Taipei', label='future_raw_open_over_anchor_raw_close',
                  horizons=HORIZONS, training_tickers=TRAINING_TICKERS,
                  roster_basis='reconstructed_from_index_reviews', historical_membership_verified=False,
                  final_dates=[str(day.date()) for day in test_days], official_cross_check=cross_check,
                  supplemental_dates=[str(d.date()) for d in calendar[calendar > prices.date.max()]],
                  official_sources={str(d): r for d, r in receipts.items()},
                  source_note='Historical availability conventions; no archived timely paper issuance',
                  inputs={str(p): _sha(p) for p in files}, by_horizon=results,
                  runner_sha256=_sha(__file__))
    if args.adr:
        _, report['adr_sources'] = load_bars(args.adr)
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    predictions.to_parquet(args.out / 'predictions.parquet', index=False)
    joblib.dump(models, args.out / 'models.joblib')
    report['artifacts'] = {name: _sha(args.out / name) for name in ('models.joblib', 'predictions.parquet')}
    _write_json(args.out / 'report.json', report)
    for h, result in results.items():
        score = result['final_constituents']['selected']['score']
        print(f"{h:>2} days  {result['folds'][-1]['model']:<16} {score['correct']:>4}/{score['expected']}  "
              f"{score['accuracy']:.2%}", flush=True)


if __name__ == '__main__':
    main()
