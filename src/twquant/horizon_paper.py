"""Calendar and settlement rules for the 20:00 prospective opening batch."""
from datetime import date, datetime, time
from collections import Counter, defaultdict
import math
import re
from zoneinfo import ZoneInfo

from .opening_horizons import HORIZONS


LOCAL = ZoneInfo('Asia/Taipei')
TARGETS = tuple(str(value) for value in HORIZONS)
DECISION = time(20)
SETTLEMENT = time(16)


def cutoff_ns(day):
    return int(datetime.combine(date.fromisoformat(day), DECISION, LOCAL).timestamp()) * 10**9


def schedules(sessions, anchors):
    if (not anchors or sorted(set(sessions)) != sessions or
            any(date.fromisoformat(day).isoformat() != day for day in sessions)):
        raise ValueError('Expected ordered exchange sessions and a declared anchor window')
    first = sessions.index(anchors[0])
    last = first + len(anchors)
    if anchors != sessions[first:last] or len(sessions) < last + max(HORIZONS):
        raise ValueError('Anchors must be consecutive and all target sessions declared')
    return {day:{str(h):sessions[i+h] for h in HORIZONS} for i, day in enumerate(anchors, start=first)}


def make_predictions(frame, symbols, models, choices):
    symbols = sorted(symbols)
    if len(set(symbols)) != 50 or not all(re.fullmatch(r'[1-9]\d{3}', s) for s in symbols):
        raise ValueError('Expected exactly 50 valid constituent codes')
    data = frame.set_index('ticker').reindex(symbols)
    rows = {symbol:{} for symbol in symbols}
    thresholds = {}
    for h in HORIZONS:
        choice = choices[str(h)]
        threshold = float(choice['threshold'])
        probabilities = models[h]['candidates'][choice['model']].predict(data)
        if not 0 < threshold < 1 or len(probabilities) != 50:
            raise ValueError('Unexpected frozen cutoff or prediction grid')
        for ticker, p in zip(symbols, probabilities, strict=True):
            value = float(p)
            if not 0 <= value <= 1:
                raise ValueError('Unexpected prediction probability')
            rows[ticker][str(h)] = value
        thresholds[str(h)] = threshold
    return rows, thresholds


def is_price(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def summaries(target_grid, batches, markets, as_of, *, rosters=None, details=None, expected_per_anchor=50):
    """Keep all due slots and distinguish unfinished horizons from misses."""
    if as_of.utcoffset() is None:
        raise ValueError('Report clock requires a timezone')
    local = as_of.astimezone(LOCAL)
    results = []
    for anchor, endpoints in target_grid.items():
        if local < datetime.combine(date.fromisoformat(anchor), DECISION, LOCAL):
            continue
        batch = batches.get(anchor)
        timely = bool(batch and batch.get('observed_ns', cutoff_ns(anchor)) < cutoff_ns(anchor))
        predictions_by_stock = batch['rows'] if batch else {}
        symbols = predictions_by_stock if len(predictions_by_stock) == expected_per_anchor else (rosters or {}).get(anchor, ())
        if (symbols and len(set(symbols)) != expected_per_anchor) or set(predictions_by_stock) - set(symbols):
            raise ValueError('Invalid delivered constituent grid')
        initial = markets.get(anchor, {})
        for horizon, target in endpoints.items():
            matured = local >= datetime.combine(date.fromisoformat(target), SETTLEMENT, LOCAL)
            final = markets.get(target, {}) if matured else {}
            correct, answered, known = 0, 0, 0
            for ticker in symbols:
                predictions = predictions_by_stock.get(ticker)
                if predictions is not None:
                    probability = predictions[horizon]
                    threshold = batch['thresholds'][horizon]
                    if not 0 <= probability <= 1 or not 0 < threshold < 1:
                        raise ValueError('Invalid delivered probability or threshold')
                opening = final.get(ticker, (None, None))[0]
                close = initial.get(ticker, (None, None))[1]
                price_known = is_price(opening) and is_price(close)
                actual = opening > close if price_known else None
                answered_on_time = timely and predictions is not None
                hit = answered_on_time and price_known and (probability >= threshold) == actual
                known += int(price_known)
                if answered_on_time:
                    answered += 1
                    correct += int(hit)
                if matured and details is not None:
                    details.setdefault(horizon,[]).append((ticker,actual,hit))
            if not batch:
                state = 'missing_report'
            elif not timely:
                state = 'late'
            elif not matured:
                state = 'pending'
            else:
                state = 'settled' if known == answered == expected_per_anchor else 'incomplete'
            results.append(dict(date=anchor, target=horizon, target_date=target, matured=matured,
                                state=state, expected=expected_per_anchor, correct=correct, answered=answered, known=known))
    return results


def audit(summary, details):
    """Audit matured anchors privately. Missing roster slots still count."""
    measures = {}
    for horizon in TARGETS:
        issued = [row for row in summary if row['target'] == horizon]
        settled = [row for row in issued if row['matured']]
        stocks = defaultdict(Counter)
        classes, hits = Counter(), Counter()
        for ticker, actual, hit in details.get(horizon, ()):
            stocks[ticker]['expected'] += 1
            stocks[ticker]['correct'] += int(hit)
            if actual is not None:
                kind = 'up' if actual else 'not_up'
                classes[kind] += 1
                hits[kind] += int(hit)
        accuracy = {ticker:counts['correct']/counts['expected'] for ticker, counts in stocks.items()}
        weakest = sorted(accuracy, key=lambda ticker:(accuracy[ticker],ticker))[:5]
        expected = sum(row['expected'] for row in settled)
        correct = sum(row['correct'] for row in settled)
        known = sum(row['known'] for row in settled)
        answered = sum(row['answered'] for row in settled)
        timely_days = sum(row['answered'] == row['expected'] for row in issued)
        recalls = {kind:hits[kind]/classes[kind] if classes[kind] else None for kind in ('up','not_up')}
        minimum = accuracy[weakest[0]] if weakest else None
        measures[horizon] = dict(matured_days=len(settled), timely_days=timely_days, expected=expected,
            correct=correct, answered=answered, known=known, accuracy=correct/expected if expected else None,
            coverage=answered/expected if expected else None, recall=recalls,
            minimum_stock_accuracy=minimum, weakest_stocks=weakest,
            weakest_mean=sum(accuracy[s] for s in weakest)/len(weakest) if weakest else None,
            unattributed=expected-sum(item['expected'] for item in stocks.values()),
            paired_to_always_up=dict(rescued=hits['not_up'],added_errors=classes['up']-hits['up']),
            empirical_target_met=(len(settled)>=126 and timely_days>=126 and expected==known==answered
                                  and minimum is not None and minimum>=.75 and all(x is not None for x in recalls.values())
                                  and sum(recalls.values())>1 and correct>max(classes.values(),default=0)),
            by_stock=dict(stocks))
    return measures
