"""Source receipts and the optimized local 20:00 paper forecast policy."""

from datetime import date, timedelta
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .horizon_next.adapters import factor, night_candles
from .horizon_next.receipts import ReceiptStore, clock, cutoff, digest, encoded
from .horizon_paper import LOCAL, is_price
from .horizon_weight_paper import cash_yields, price_probability
from .taifex_history import parse_taifex_history


MONTH_CODES = 'FGHJKMNQUVXZ'
MONTHLY_TX = re.compile(r'TXF([FGHJKMNQUVXZ])([0-9])')
SOURCE_PREFIX = 'taifex_fugle_'
RECENT = pd.Timedelta(minutes=5)


def _bundle_file(folder, metadata):
    path = (folder / metadata['file']).resolve()
    if not path.is_relative_to(folder) or path.stat().st_size > 2_000_000:
        raise ValueError('Expected a bounded source file inside the private bundle')
    body = path.read_bytes()
    if digest(body) != metadata['sha256']:
        raise ValueError('TX source file fingerprint mismatch')
    return body, clock(metadata['received_at'])


def _expiry(day, symbol):
    match = MONTHLY_TX.fullmatch(symbol)
    next_month = (day.replace(day=28) + timedelta(days=4)).replace(day=1)
    if match is not None:
        for month in (day, next_month):
            if match.groups() == (MONTH_CODES[month.month-1], str(month.year % 10)):
                return month.strftime('%Y%m')
    raise ValueError('Expected an active concrete near-month or following-month TX contract')


def import_night(root, bundle):
    """Normalize two archived source files with their original receipt clocks."""
    bundle = Path(bundle).resolve()
    if bundle.stat().st_size > 32_768:
        raise ValueError('Unexpected TX bundle size')
    document = json.loads(bundle.read_bytes())
    day = date.fromisoformat(document['day'])
    regular, regular_received = _bundle_file(bundle.parent, document['regular'])
    night, received = _bundle_file(bundle.parent, document['night'])
    start = pd.Timestamp(day, tz=LOCAL)
    if not start + pd.Timedelta(hours=13, minutes=45) <= regular_received <= received < start + pd.Timedelta(days=1):
        raise ValueError('Expected same-session regular close before evening receipt')
    payload = json.loads(night)
    if payload['date'] != str(day) or payload.get('exchange') != 'TAIFEX':
        raise ValueError('Unexpected TX evening session or exchange')
    symbol = payload['symbol']
    month = _expiry(day, symbol)
    history = parse_taifex_history(regular)
    ref = history.loc[history.trade_date.eq(pd.Timestamp(day)) & history.contract.eq('TX') & history.session.eq('regular')
                      & history.expiry.eq(month) & history.volume.gt(0), 'close']
    if len(ref) != 1 or not is_price(float(ref.iloc[0])):
        raise ValueError('Missing same-contract regular close')
    close = float(ref.iloc[0])
    events = night_candles(payload, str(day), received, product='tx', contract=symbol, day_close=close)
    opening = start + pd.Timedelta(hours=15)
    for row in payload['data']:
        if (clock(row['date']) == opening and opening + pd.Timedelta(minutes=1) <= received
                and is_price(row['open']) and is_price(row['volume'])):
            events.append(factor('*', 'night_tx_open_return', row['open']/close-1, str(day),
                                 published_at=opening+pd.Timedelta(minutes=1)))
    archive = encoded(dict(regular_sha256=digest(regular), night_sha256=digest(night),
                           regular_received_at=regular_received.isoformat())) + b'\n' + regular + b'\n' + night
    return ReceiptStore(root/str(day)).capture(str(day), SOURCE_PREFIX+symbol, archive, received, events,
                                                    status='ready' if events else 'not_ready')


def night_signal(root, day):
    """Read same-day TX receipts on their own clocks, preferring a recent completed candle."""
    limit = cutoff(day, 50)
    contracts = {}
    for fingerprint, receipt in ReceiptStore(root/day).history(day, 'observed'):
        if (receipt['day'] != day or receipt['status'] != 'ready' or not receipt['source'].startswith(SOURCE_PREFIX)
                or clock(receipt['received_at']) >= limit):
            continue
        symbol = receipt['source'][len(SOURCE_PREFIX):]
        expiry = _expiry(date.fromisoformat(day), symbol)
        for event in receipt['events']:
            feature = event['feature']
            if (feature not in {'f_night_tx_return', 'f_night_tx_open_return'} or event['effective_date'] != day
                    or event['ticker'] != '*' or clock(event['available_at']) >= limit):
                continue
            published = clock(event['published_at'])
            state = 'beta' if feature == 'f_night_tx_return' else 'opening'
            if state == 'beta' and limit - published > RECENT:
                continue
            choices = contracts.setdefault(expiry, {})
            rank = (published, clock(receipt['received_at']))
            signal = dict(state=state, value=event['value'], contract=symbol, receipt_sha256=fingerprint,
                          market_at=published.isoformat(), received_at=receipt['received_at'])
            previous = choices.get(state)
            if previous is None or rank > previous[0]:
                choices[state] = (rank, signal)
            elif rank == previous[0] and event['value'] != previous[1]['value']:
                raise ValueError('Conflicting TX receipts with identical clocks')
    if not contracts:
        return dict(state='missing')
    selected = contracts[min(contracts)]
    return (selected.get('beta') or selected['opening'])[1]


def _probability_logit(probability):
    return logit(np.clip(probability, 1e-6, 1 - 1e-6))


def night_beta_probability(base, beta, night_return):
    """Use the historical fixed coefficient and preserve the price-only base for missing TX."""
    if night_return is None:
        return base
    exposure = beta.fillna(1.).clip(0., 2.).to_numpy()
    magnitude = np.clip(night_return / .005, -2., 2.)
    return expit(_probability_logit(base) + .2 * magnitude * exposure)


def cash_event_probability(base, tickers, yields, parameters):
    """Keep the untreated calibration and move only the advertised cash-event odds."""
    intercept, slope = parameters['untreated']
    calibrated_odds = intercept + slope * _probability_logit(base)
    cash = pd.Series(yields, dtype=float).reindex(tickers).fillna(0.).to_numpy()
    return expit(calibrated_odds + parameters['coefficient'] * cash / .01)


def forecasts(frame, baseline, thresholds, protocol, day, targets, closes, events, night):
    symbols = list(baseline)
    data = frame.set_index('ticker').reindex(symbols)
    chosen = {ticker: dict(values) for ticker, values in baseline.items()}
    cutoffs = dict(thresholds)
    state = night['state']
    if state == 'opening':
        model = protocol['night_open']
        probability = price_probability(data.assign(f_evening_open=night['value']), model)
    else:
        model = protocol['price']
        price = price_probability(data, model)
        probability = night_beta_probability(price, data.f_beta_60, night['value'] if state == 'beta' else None)
    cutoffs['1'] = model['threshold']
    for symbol, value in zip(symbols, probability, strict=True):
        chosen[symbol]['1'] = float(value)
    affected = {}
    for h, parameters in protocol['cash'].items():
        yields = cash_yields(events, day, targets[h], closes)
        base = [baseline[ticker][h] for ticker in symbols]
        adjusted = cash_event_probability(base, symbols, yields, parameters)
        for ticker, value in zip(symbols, adjusted, strict=True):
            chosen[ticker][h] = float(value)
        affected[h] = len(yields)
    return chosen, cutoffs, dict(night=night, cash_slots=affected)
