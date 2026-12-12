"""Score due, frozen 08:59 sessions from private inbox receipts and official raw daily prices."""
import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path
import time

import pandas as pd

if __package__:
    from . import opening_delivery as delivery, opening_membership as membership
    from .audit_opening_receipts import read_bars
else:
    import opening_delivery as delivery
    import opening_membership as membership
    from audit_opening_receipts import read_bars

from twquant.opening_gap import _metrics, _paired_hits


def _validate(batch, sha, day, due, symbols):
    if (batch['protocol'] != sha or batch['session'] != str(day) or batch['cutoff_ns'] != due
            or batch['evidence_kind'] != 'private_local_delivery'
            or not due - 60_000_000_000 <= batch['armed_ns'] < due <= batch['sent_ns'] <= batch['observed_ns']):
        raise ValueError('Invalid issuance identity or clocks')
    rows = batch['rows']
    if ([r['ticker'] for r in rows] != list(symbols) or any(type(r['up']) is not bool
            or type(r['fallback']) is not bool or (r['fallback'] and r['up']) for r in rows)):
        raise ValueError('Invalid frozen prediction grid')
    for row in rows:
        if not row['fallback']:
            ref, trial, received = (row[k] for k in ('reference_received_us', 'trial_exchange_us', 'trial_received_us'))
            if (not all(type(x) is int for x in (ref, trial, received))
                    or not (0 < ref < due // 1000 and due // 1000 - 30_000_000 <= trial <= received < due // 1000)):
                raise ValueError('Prediction includes an ineligible market observation')


def assess(protocol, sha, prior, prices, batches, as_of_ns, *, rosters=None):
    symbols = protocol['tickers']
    daily = protocol.get('universe_policy') == membership.DAILY
    dates = [date.fromisoformat(s) for s in protocol['sessions']]
    if prior >= dates[0] or (daily and str(prior) != protocol['previous_session']):
        raise ValueError('Expected the trading session preceding the frozen calendar')
    samples, basket_rows = [], []
    changes, unknown_rosters, basket_symbols = {}, [], set()
    rosters = rosters or {}
    holdings_differences = {}
    late, missing, future, delays = [], [], [], {}
    timely_sessions = 0
    invalid_batches = []
    for day in dates:
        iso = str(day)
        due = delivery.rule.clock_us(day, delivery.rule.DECISION) * 1000
        if as_of_ns < due:
            future.append(iso)
            continue
        batch = batches.get(iso)
        roster = rosters.get(iso)
        timely = False
        if batch is not None:
            grid = sorted(roster['tickers']) if daily and roster else symbols
            if daily:
                try:
                    if batch['basket_receipt_sha256'] != (roster['receipt_sha256'] if roster else None):
                        raise ValueError('Batch used a different daily basket')
                    _validate(batch,sha,day,due,grid)
                except (KeyError,TypeError,ValueError):
                    invalid_batches.append(iso)
                    batch = None
            else:
                _validate(batch,sha,day,due,grid)
        if batch is None or batch['observed_ns'] > as_of_ns:
            missing.append(iso)
        else:
            delay = batch['observed_ns'] - due
            delays[iso] = delay
            timely = delay <= 0
            if timely:
                timely_sessions += 1
            else:
                late.append(iso)
        predicted = {r['ticker']:float(r['up']) for r in batch['rows']} if timely else {}
        for ticker in symbols:
            opening = prices.get(day, {}).get(ticker, (None, None))[0]
            prev_close = prices.get(prior, {}).get(ticker, (None, None))[1]
            actual = opening / prev_close - 1 if opening and prev_close else None
            probability = predicted.get(ticker,float('nan'))
            samples.append(dict(ticker=ticker, actual_return=actual, probability_up=probability))
        if roster is None:
            unknown_rosters.append(iso)
            basket_rows.extend(dict(ticker=None,actual_return=None,probability_up=None) for _ in symbols)
        else:
            current = set(roster['tickers'])
            if len(current) != 50 or len(roster['tickers']) != 50:
                raise ValueError('Daily opening basket requires fifty distinct stocks')
            if 'holdings' in roster and set(roster['holdings']) != current:
                holdings_differences[iso] = dict(basket_only=sorted(current-set(roster['holdings'])),
                                                holdings_only=sorted(set(roster['holdings'])-current))
            basket_symbols.update(current)
            if current != set(symbols):
                changes[iso] = dict(added=sorted(current-set(symbols)), removed=sorted(set(symbols)-current))
            for ticker in sorted(current):
                opening = prices.get(day, {}).get(ticker, (None,None))[0]
                close = prices.get(prior, {}).get(ticker, (None,None))[1]
                basket_rows.append(dict(ticker=ticker,actual_return=opening/close-1 if opening and close else None,
                                        probability_up=predicted.get(ticker)))
        prior = day
    score = paired = None
    if samples:
        frame = pd.DataFrame(samples)
        score = _metrics(frame, symbols)
        paired = _paired_hits(frame, pd.Series(0., index=frame.index))
    basket_score = basket_paired = None
    by_ticker = {}
    if basket_rows:
        frame = pd.DataFrame(basket_rows).astype({'actual_return':float, 'probability_up':float})
        # Unknown stock identities still consume fifty slots. Per-stock metrics cover identified stock-days only.
        basket_score = _metrics(frame, basket_symbols or symbols)
        if not basket_symbols:
            basket_score.update(minimum_stock_accuracy=None, worst_five_accuracy=None, weakest_stocks=[])
        basket_paired = _paired_hits(frame, pd.Series(0., index=frame.index))
        answered, known = frame.probability_up.notna(), frame.actual_return.notna()
        correct = answered & known & frame.probability_up.ge(.5).eq(frame.actual_return.gt(0))
        counts = frame.assign(expected=1, answered=answered, known=known, correct=correct)
        by_ticker = counts.groupby('ticker')[['expected','answered','known','correct']].sum().to_dict('index')
    full_period = len(dates) >= 126 and timely_sessions == len(dates)
    fixed_pass = bool(full_period and score and score['answered'] == score['known'] == score['expected']
                      and score['minimum_stock_accuracy'] >= .75)
    current_pass = bool(full_period and not unknown_rosters and basket_score
                        and basket_score['answered'] == basket_score['known'] == basket_score['expected']
                        and basket_score['minimum_stock_accuracy'] >= .75)
    basket = dict(basis='yuanta_0050_in_kind_basket', expected=len(basket_rows), changes=changes,
                  prior_holdings_differences=holdings_differences, by_ticker=by_ticker,
                  unverified_slots=len(unknown_rosters)*len(symbols), missing_sessions=unknown_rosters,
                  score=basket_score, paired_to_not_up=basket_paired, accepted=current_pass)
    return dict(task=protocol['task'], protocol=sha, evidence_kind='private_local_delivery',
                as_of=datetime.fromtimestamp(as_of_ns / 1e9, timezone.utc).isoformat(), scheduled_sessions=len(dates),
                due_sessions=len(dates)-len(future), timely_sessions=timely_sessions, missing_sessions=missing,
                late_sessions=late, pending_sessions=future, receipt_delay_ns=delays, score=basket_score if daily else score,
                paired_to_not_up=basket_paired if daily else paired, frozen_grid_accepted=fixed_pass,
                daily_basket=basket, accepted=current_pass,
                **(dict(invalid_batch_sessions=invalid_batches, anchor_score=score) if daily else {}))


def audit_cached(protocol, sha, previous_session, bars, ledger, as_of_ns):
    due = [date.fromisoformat(d) for d in protocol['sessions']
           if delivery.rule.clock_us(date.fromisoformat(d), delivery.rule.DECISION)*1000 <= as_of_ns]
    prices = {d: read_bars(bars / f'{d:%Y%m%d}.json', d) for d in [previous_session, *due]}
    batches = {str(d): delivery.read_day(ledger, sha, str(d)) for d in due}
    rosters = {}
    invalid = []
    prior = previous_session
    for day in due:
        try:
            roster = membership.for_session(ledger.parent/'daily-membership',day,prior)
        except (ValueError, TypeError, KeyError, OSError):
            roster = None
            invalid.append(str(day))
        if roster is not None:
            rosters[str(day)] = roster
        prior = day
    report = assess(protocol, sha, previous_session, prices, batches, as_of_ns, rosters=rosters)
    report['daily_basket']['invalid_sessions'] = invalid
    report['daily_basket']['receipts'] = {d:{k:r[k] for k in ('receipt_sha256','page_sha256','posted_at','received_at','trade_date')}
                                         for d,r in rosters.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('bundle', 'ledger', 'bars'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--protocol-sha256', required=True)
    parser.add_argument('--previous-session', type=date.fromisoformat, required=True)
    parser.add_argument('--workbench', type=Path, help='Private opening capture directory for the latest score')
    args = parser.parse_args()
    protocol = membership.load_protocol(args.bundle,delivery.rule)
    sha = delivery.rule.digest((args.bundle / 'protocol.json').read_bytes())
    if sha != args.protocol_sha256:
        parser.error('Wrong pinned opening protocol')
    report = audit_cached(protocol, sha, args.previous_session, args.bars, args.ledger, time.time_ns())
    if args.workbench:
        from twquant.opening_compare import _save
        _save(membership.audit_path(args.workbench,protocol,sha), report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
