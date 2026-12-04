"""Fixed-weight candidate and matched settlement for the private 20:00 paper batch."""
from collections import defaultdict
from datetime import date, datetime, time
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.observe_horizon_factors import source_metadata, urls

from .horizon_next.receipts import digest
from .horizon_next.validation import acceptance, grid, paired_scores
from .horizon_paper import DECISION, LOCAL, SETTLEMENT, audit, cutoff_ns, is_price, summaries


def snapshot(day):
    return datetime.combine(date.fromisoformat(day), time(19, 50), LOCAL)


def export_linear(model, temperature, offset, threshold):
    if model.classifier is None:
        raise ValueError('The published price candidate must be fitted')
    steps = model.classifier.named_steps
    fill, scale, logistic = (steps[k] for k in ('simpleimputer', 'standardscaler', 'logisticregression'))
    if not np.isfinite(fill.statistics_).all():
        raise ValueError('Every pinned price input requires a fitted median')
    return dict(columns=list(model.columns), prior=model.prior, median=fill.statistics_.tolist(),
                indicators=fill.indicator_.features_.tolist(), center=scale.mean_.tolist(),
                scale=scale.scale_.tolist(), weights=logistic.coef_[0].tolist(),
                intercept=float(logistic.intercept_[0]), temperature=temperature, offset=offset,
                threshold=threshold)


def _base_logit(probability):
    return logit(np.clip(probability, 1e-6, 1 - 1e-6))


def price_probability(rows, model):
    values = rows.reindex(columns=model['columns']).to_numpy(dtype=float)
    missing = ~np.isfinite(values)
    imputed = np.where(missing, model['median'], values)
    inputs = np.column_stack((imputed, missing[:, model['indicators']]))
    standardized = (inputs - model['center']) / model['scale']
    fitted = expit(standardized @ np.asarray(model['weights']) + model['intercept'])
    probability = np.where(missing.all(axis=1), model['prior'], fitted)
    return expit(_base_logit(probability) / model['temperature'] + model['offset'])


def preview(roots, day):
    """Only use the latest complete response actually received before 19:50."""
    eligible = []
    source = 'ex_rights'
    session = date.fromisoformat(day)
    for root in roots:
        for path in sorted((root / day).glob(source + '-*.json')):
            doc = json.loads(path.read_bytes())
            received = datetime.fromisoformat(doc['received_at'])
            if (received.utcoffset() is None or received.astimezone(LOCAL).date() != session
                    or doc['session'] != day or doc['source'] != source or doc['url'] != urls(session)[source]):
                raise ValueError('Unexpected company action receipt identity')
            if received >= snapshot(day):
                continue
            raw = doc['raw_json'].encode('utf-8')
            sha = digest(raw)
            rows = json.loads(raw)
            state, count, _ = source_metadata(source, session, rows, received)
            if sha != doc['raw_sha256'] or state != doc['state'] or count != doc['rows']:
                raise ValueError('Company action receipt does not match its archived response')
            if state == 'ready':
                eligible.append((received, sha, rows))
    if not eligible:
        return [], None
    latest = max(item[0] for item in eligible)
    versions = [item for item in eligible if item[0] == latest]
    if len({item[1] for item in versions}) != 1:
        raise ValueError('Conflicting company action previews at the same receipt time')
    _, sha, rows = versions[0]
    return rows, sha


def _number(value):
    try:
        return float(str(value).replace(',', '').strip())
    except ValueError:
        return float('nan')


def cash_yields(events, anchor, target, closes):
    """Use explicit positive cash-only listings. Silence supplies no cash estimate."""
    grouped = defaultdict(set)
    blocked = set()
    for row in events:
        ticker = str(row['Code']).strip()
        if ticker not in closes or not is_price(closes[ticker]):
            continue
        raw_day = str(row['Date']).strip()
        try:
            if len(raw_day) != 7 or not raw_day.isascii() or not raw_day.isdecimal():
                raise ValueError('Expected ROC date')
            effective = date(int(raw_day[:3]) + 1911, int(raw_day[3:5]), int(raw_day[5:])).isoformat()
        except ValueError:
            blocked.add(ticker)
            continue
        if not anchor < effective <= target:
            continue
        amount = _number(row['CashDividend'])
        optional = [str(row.get(field, '')).strip() for field in ('StockDividendRatio', 'SubscriptionRatio')]
        pure = str(row['Exdividend']).strip() in {'息', '除息'}
        if (not pure or not is_price(amount)
                or any(value not in {'', '-', '--'} and _number(value) != 0 for value in optional)):
            blocked.add(ticker)
        else:
            grouped[ticker, effective].add(amount)
    totals = defaultdict(float)
    for (ticker, _), amounts in grouped.items():
        if len(amounts) != 1:
            blocked.add(ticker)
        else:
            totals[ticker] += next(iter(amounts))
    return {ticker: value / closes[ticker] for ticker, value in sorted(totals.items()) if ticker not in blocked}


def cash_probability(base, tickers, yields, weight):
    p = _base_logit(base)
    cash = pd.Series(yields, dtype=float).reindex(tickers).to_numpy()
    untreated, treated = weight['untreated'], weight['treated']
    fallback = expit(untreated[0] + untreated[1] * p)
    treatment = expit(treated[0] + treated[1] * p + treated[2] * cash / .01)
    return np.where(np.isfinite(cash), treatment, fallback)


def matched_summary(targets, batches, markets, rosters, now):
    results, delivery = {}, {}
    for name, branch in batches.items():
        details = {}
        delivery[name] = summaries(targets, branch, markets, now, rosters=rosters, details=details)
        results[name] = audit(delivery[name], details)
    issued = {day: names for day, names in rosters.items()
              if now >= datetime.combine(date.fromisoformat(day), DECISION, LOCAL)}
    mature = []
    for row in grid(issued).itertuples(index=False):
        day = row.date.date().isoformat()
        horizon = str(row.horizon)
        target = targets[day].get(horizon)
        if target is None or now < datetime.combine(date.fromisoformat(target), SETTLEMENT, LOCAL):
            continue
        opening = markets.get(target, {}).get(row.ticker, (None, None))[0]
        close = markets.get(day, {}).get(row.ticker, (None, None))[1]
        record = dict(date=row.date, ticker=row.ticker, horizon=row.horizon,
                      actual_return=opening / close - 1 if is_price(opening) and is_price(close) else np.nan)
        for name, branch in batches.items():
            batch = branch.get(day)
            record[name] = batch['rows'][row.ticker][horizon] if batch else np.nan
            record[name + '_timely'] = bool(batch and batch['observed_ns'] < cutoff_ns(day))
            record[name + '_threshold'] = batch['thresholds'][horizon] if batch else .5
        mature.append(record)
    panel = pd.DataFrame(mature)
    paired = paired_scores(panel) if mature else {}
    if mature:
        shared = panel.loc[panel.actual_return.notna() & panel.candidate_timely & panel.reference_timely].copy()
        actual = shared.actual_return.gt(0)
        shared['candidate_hit'] = shared.candidate.ge(shared.candidate_threshold).eq(actual)
        shared['reference_hit'] = shared.reference.ge(shared.reference_threshold).eq(actual)
        for h, comparison in paired.items():
            sample = shared.loc[shared.horizon.eq(int(h))]
            comparison['paired_known'] = dict(
                slots=len(sample), candidate_correct=int(sample.candidate_hit.sum()),
                reference_correct=int(sample.reference_hit.sum()),
                rescued=int((sample.candidate_hit & ~sample.reference_hit).sum()),
                added_errors=int((~sample.candidate_hit & sample.reference_hit).sum()))
    counts = results['candidate']
    gates = acceptance(paired, {key: val['matured_days'] for key, val in counts.items()},
                       {key: val['timely_days'] for key, val in counts.items()})
    for h, gate in gates.items():
        gate['passed'] = gate['passed'] and paired[h]['probability_common'] == paired[h]['expected']
    return dict(**results, paired=paired, acceptance=gates, delivery=delivery)
