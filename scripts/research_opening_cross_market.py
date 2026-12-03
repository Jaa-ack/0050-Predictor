"""Replay a fixed cross-market vote on the same grid as the 08:59 trial rule."""
import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.audit_opening_lead import RECIPE
from scripts.research_opening_adr import ISSUERS, load_bars, market_windows, signals
from scripts.research_opening_book import bar_receipts
from scripts.research_opening_capture_models import _night
from scripts.research_opening_regional import market_snapshots, regional_returns
from twquant import opening_gap as gap
from twquant.direction_audit import load_membership_snapshot
from twquant.opening_capture import WINDOW_START, session_us
from twquant.universe import TRAINING_TICKERS


INPUT_CUTOFF = gap.DECISION - pd.Timedelta(seconds=1)
GROUPS = ('night', 'us', 'adr', 'japan', 'fx')


def cutoffs(days):
    return pd.Series(days.tz_localize(gap.LOCAL) + INPUT_CUTOFF, index=days)


def as_observed(values, received, cutoff, *, strict):
    stamp = pd.Timestamp(received)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError('Expected a timezone-aware source receipt')
    return values.where(cutoff.reindex(values.index).gt(stamp)) if strict else values


def policies(rows):
    base = rows.direct_trial
    weak = rows.weak_trial & base.notna()
    votes = np.sign(rows[list(GROUPS)])

    def apply_vote(net, mask, minimum):
        return base.mask(mask & net.abs().ge(minimum), net.gt(0).astype(float))

    total = votes.sum(axis=1)
    result = {
        'direct_trial': base,
        'all_trial_consensus': apply_vote(total, base.notna(), 2),
        'weak_trial_consensus': apply_vote(total, weak, 2),
        'missing_trial_consensus': apply_vote(total, rows.missing_trial & base.notna(), 2),
    }
    for group in GROUPS:
        result['only_' + group] = apply_vote(votes[group], weak, 1)
        result['without_' + group] = apply_vote(total - votes[group].fillna(0), weak, 2)
    return pd.DataFrame(result, index=rows.index)


def market_rows(rows, sessions, night, us, japan, currency, japan_receipt, fx_receipt, *, strict):
    rows = rows.copy()
    dates = sessions[1:]
    cutoff = cutoffs(dates)
    day_links = pd.DataFrame({'trade_date': dates, 'reference_date': sessions[:-1]})
    rows['night'] = np.nan
    for batch, stamp in night:
        returns = batch.loc[batch.feature.eq('taifex_tx_night_return')]
        if returns.empty:
            continue
        aligned = day_links.merge(returns, on=['trade_date', 'reference_date'], how='left', validate='one_to_one')
        eligible = as_observed(aligned.set_index('trade_date').value, stamp, cutoff, strict=strict)
        rows['night'] = rows.date.map(eligible)
    market, market_receipt = us['SPY']
    gains = {}
    for day, _, window in market_windows(sessions, market, decision=INPUT_CUTOFF):
        selected = market.loc[window]
        gains[day] = (1 + selected).prod() - 1 if not selected.empty and selected.notna().all() else np.nan
    rows['us'] = rows.date.map(as_observed(pd.Series(gains), market_receipt, cutoff, strict=strict))
    adr = signals(sessions, us, strict=strict, decision=INPUT_CUTOFF)
    rows['adr'] = adr.relative.reindex(pd.MultiIndex.from_frame(rows[['date', 'ticker']])).to_numpy()
    regional = regional_returns(sessions, japan, currency)
    rows['japan'] = rows.date.map(as_observed(regional.japan, japan_receipt, cutoff, strict=strict))
    rows['fx'] = -rows.date.map(as_observed(regional.fx, fx_receipt, cutoff, strict=strict))
    return rows


def trial_grid(sessions, symbols, pairs, observations, references, bars):
    if pairs['recipe'] != RECIPE:
        raise ValueError('Expected the one-second publication-reserve replay')
    rows = []
    cutoff = cutoffs(sessions[1:])
    for previous, day in zip(sessions[:-1], sessions[1:], strict=True):
        key = str(day.date())
        stop = int(cutoff.loc[day].value // 1000)
        window_start = session_us(day.date(), WINDOW_START)
        panel = pairs['observed'].get(key, [])
        trials = observations.get(key, [])
        paired = {row['ticker']: row for row in panel}
        prices = {row['ticker']: row for row in trials}
        if len(paired) != len(panel) or len(prices) != len(trials) or (paired.keys() | prices.keys()) - set(symbols):
            raise ValueError('Unexpected or duplicate constituent in the archived trial grid')
        for ticker in symbols:
            pair = paired.get(ticker, {})
            vote, fallback = pair.get('one_second_early'), pair.get('early_fallback')
            valid = type(vote) is bool and type(fallback) is bool and not (vote and fallback)
            if not valid and (vote is not None or fallback is not None):
                raise ValueError('Invalid archived trial direction or fallback')
            quote = references.get(key, {}).get(ticker, {})
            trial = prices.get(ticker, {})
            exchange, receipt, reference = (trial.get('trial_exchange_us'), trial.get('trial_received_us'),
                                            quote.get('received_us'))
            flat = (vote is False and fallback is False and all(type(t) is int for t in (exchange, receipt, reference))
                    and window_start <= exchange <= receipt < stop and 0 < reference < stop
                    and quote.get('close') is not None and trial.get('trial_price') == quote['close'])
            opening = bars.get(day.date(), {}).get(ticker, (None, None))[0]
            close = bars.get(previous.date(), {}).get(ticker, (None, None))[1]
            rows.append(dict(date=day, ticker=ticker, direct_trial=float(vote) if valid else np.nan,
                             weak_trial=fallback is True or flat, missing_trial=fallback is True,
                             actual_return=opening / close - 1 if opening and close else np.nan))
    return pd.DataFrame(rows)


def score(rows, symbols):
    results = {}
    for name, answers in policies(rows).items():
        forecast = rows.assign(probability_up=answers)
        results[name] = dict(score=gap._metrics(forecast, symbols),
                             paired_to_direct=gap._paired_hits(forecast, rows.direct_trial))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('membership', 'pairs', 'observations', 'references', 'bars', 'night', 'us', 'japan', 'fx'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--sessions', type=date.fromisoformat, nargs='+', required=True,
                        help='Consecutive Taiwan sessions, including the preceding close date')
    args = parser.parse_args()
    if len(args.sessions) < 2 or sorted(set(args.sessions)) != args.sessions:
        parser.error('Expected the preceding close and distinct ordered evaluation sessions')
    symbols = load_membership_snapshot(args.membership)['tickers']
    if len(symbols) != 50 or not set(TRAINING_TICKERS) <= set(symbols):
        parser.error('Expected the full basket including the fixed ten')
    sessions = pd.DatetimeIndex(args.sessions)
    snapshot_paths = (args.membership, args.pairs, args.observations, args.references)
    pairs, observations, references = (json.loads(path.read_bytes()) for path in snapshot_paths[1:])
    bars, bar_sources = bar_receipts(args.bars, args.sessions)
    base = trial_grid(sessions, symbols, pairs, observations, references, bars)
    night = _night(args.night)
    us, us_sources = load_bars(args.us)
    japan, fx, japan_source, fx_source = market_snapshots(args.japan, args.fx)
    report = {
        'evidence_kind': 'retrospective_matched_replay',
        'timely_issued_sessions': 0,
        'input_cutoff': '08:58:59 Asia/Taipei',
        'rule': 'equal signs; net at least two; only a flat or missing individual trial',
        'training_tickers': TRAINING_TICKERS,
        'weights_fitted': False,
        'adr_issuers': ISSUERS,
        'sessions': [d.date().isoformat() for d in sessions[1:]],
        'runner_sha256': gap._sha(__file__),
        'inputs': {path.name: gap._sha(path) for path in snapshot_paths},
        'night_source': {
            'received_at': json.loads((args.night / 'TX.json').read_text())['received_at'],
            'sha256': gap._sha(args.night / 'TX.csv'),
        },
        'answer_bars': {str(d): data for d, data in bar_sources.items()},
        'us_sources': us_sources,
        'japan_source': japan_source,
        'fx_source': fx_source,
        'results': {},
    }
    for mode, strict in [('actual_receipts', True), ('historical_reconstruction', False)]:
        frame = market_rows(base, sessions, night, us, japan, fx, japan_source['received_at'],
                            fx_source['received_at'], strict=strict)
        core = frame.loc[frame.ticker.isin(TRAINING_TICKERS)]
        report['results'][mode] = {
            'weak_rows': int(frame.weak_trial.sum()),
            'missing_trial_rows': int(frame.missing_trial.sum()),
            'eligible_source_rows': {
                group: {str(day.date()): int(part[group].notna().sum()) for day, part in frame.groupby('date')}
                for group in GROUPS
            },
            'fixed_ten': score(core, TRAINING_TICKERS),
            'constituents': score(frame, symbols),
        }
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
