"""Convert preserved provider responses to the horizon receipt interface."""

from datetime import date, datetime, timezone
import json
import math
import re

import pandas as pd

from ..public_sources import normalize_tdcc
from ..horizon_paper import LOCAL
from .receipts import clock, digest


def factor(ticker, name, value, day, **clocks):
    return dict(ticker=ticker, feature='f_'+name, value=value, effective_date=day, **clocks)


def number(value):
    try:
        parsed = float(str(value).replace(',', '').strip())
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def rows_from_table(table):
    fields = [str(x).strip() for x in table['fields']]
    if len(set(fields)) != len(fields):
        raise ValueError('Ambiguous official report columns')
    return [dict(zip(fields, values, strict=True)) for values in table['data']]


def _flow(payload, day):
    factors = []
    for row in rows_from_table(payload):
        ticker = str(row['證券代號']).strip()
        for name, buy, sell in (
            ('foreign', '外陸資買進股數(不含外資自營商)', '外陸資賣出股數(不含外資自營商)'),
            ('trust', '投信買進股數', '投信賣出股數'),
        ):
            b, s = number(row[buy]), number(row[sell])
            if b is not None and s is not None and min(b,s) >= 0:
                factors.append(factor(ticker, f'flow_{name}_imbalance', (b-s)/(b+s) if b+s else 0., day))
                factors.append(factor(ticker, f'flow_{name}_net', b-s, day))
    return factors


def _twt48(payload):
    events = []
    for row in payload:
        ticker = str(row['Code']).strip()
        raw_day = str(row['Date']).strip()
        if len(raw_day) != 7 or not raw_day.isdecimal():
            continue
        effective = date(int(raw_day[:3])+1911, int(raw_day[3:5]), int(raw_day[5:])).isoformat()
        tag = row['Exdividend']
        cash = number(row.get('CashDividend'))
        bonus = number(row.get('StockDividendRatio'))
        ratio = number(row.get('SubscriptionRatio'))
        price = number(row.get('SubscriptionPricePerShare'))
        ready = ('息' not in tag or cash is not None) and ('權' not in tag or bonus is not None or ratio is not None)
        ready = ready and (not ratio or price is not None)
        terms = dict(kind='dividend', cash=cash or 0., bonus=(bonus or 0.)/1000,
                     subscription_ratio=(ratio or 0.)/1000, subscription_price=price or 0.)
        events.append(dict(kind='action', ticker=ticker, effective_date=effective,
                           event_id=f'twt48-{ticker}-{effective}', state='active' if ready else 'incomplete',
                           terms=terms if ready else {}))
    # This rolling preview does not prove that an unlisted instrument has no
    # upcoming action, and is not a substitute for an event revision journal.
    return events


def import_official(path, store):
    from scripts.observe_horizon_factors import notice_clock, source_metadata, urls

    doc = json.loads(path.read_bytes())
    raw = doc['raw_json'].encode()
    day = date.fromisoformat(doc['session'])
    name = doc['source']
    received = clock(doc['received_at'])
    if doc['url'] != urls(day).get(name) or digest(raw) != doc['raw_sha256']:
        raise ValueError('Official archive identity mismatch')
    payload = json.loads(raw)
    status, _, _ = source_metadata(name, day, payload, received)
    events = []
    if status == 'ready' and name == 'flow':
        events = _flow(payload, str(day))
    if status == 'ready' and name == 'ex_rights':
        events = _twt48(payload)
    if status == 'ready' and name == 'company_notices':
        by_ticker = {}
        for row in payload:
            try:
                published = notice_clock(row)
            except ValueError:
                continue
            if published <= received and published.date() == day:
                by_ticker.setdefault(str(row['公司代號']).strip(), []).append(published)
        for ticker, announcements in by_ticker.items():
            events.extend((factor(ticker, 'notice_any', 1, str(day), published_at=max(announcements)),
                           factor(ticker, 'notice_count', len(announcements), str(day), published_at=max(announcements))))
    return store.capture(str(day), 'twse_'+name, raw, received, events, status=status)


TWSE_DAILY_COLUMNS = {
    'margin': (('margin_balance', '今日融資餘額'), ('short_margin_balance', '今日融券餘額')),
    'borrow': (('short_borrow_balance', '本日借券賣出餘額股數'), ('short_margin_balance', '本日融券餘額股數')),
    'daytrade': (('daytrade_shares', '當日沖銷交易成交股數'),),
}


def twse_daily(payload, day, kind):
    """Normalize a versioned, dated individual-stock official table."""
    if payload.get('date') != day.replace('-', '') or payload.get('stat') != 'OK':
        raise ValueError('Unexpected dated TWSE report')
    tables = payload.get('tables', [payload])
    events = []
    if kind == 'margin':
        for table in tables:
            fields = table.get('fields', ())
            today = [i for i, field in enumerate(fields) if str(field).strip() == '今日餘額']
            if '證券代號' not in fields or len(today) != 2:
                continue
            ticker_index = fields.index('證券代號')
            for row in table['data']:
                ticker = str(row[ticker_index]).strip()
                for label, index in zip(('margin_balance','short_margin_balance'),today,strict=True):
                    value = number(row[index])
                    if value is not None:
                        # Official MI_MARGN reports the balance in trading units.
                        events.append(factor(ticker,label,value*1000,day))
        if events:
            return events
    for feature, field in TWSE_DAILY_COLUMNS[kind]:
        matches = [table for table in tables if {'證券代號',field} <= set(table.get('fields', ())) ]
        if len(matches) > 1:
            raise ValueError('Ambiguous TWSE report table')
        if not matches:
            continue
        table, = matches
        for row in rows_from_table(table):
            value = number(row[field])
            if value is not None:
                events.append(factor(str(row['證券代號']).strip(), feature, value*(1000 if kind == 'margin' else 1), day))
    if not events:
        raise ValueError('Official daily report has no recognized stock fields')
    return events


def tdcc(payload, received):
    parsed = normalize_tdcc(payload, clock(received).isoformat())
    grouped = {}
    for row in parsed.records:
        if row['band'] in range(12,16):
            grouped.setdefault((row['ticker'], row['date']), {})[row['band']] = row['ratio']
    events = []
    for (ticker, day), bands in grouped.items():
        if not set(range(12,16)) <= set(bands):
            continue
        expiry = (pd.Timestamp(day, tz='Asia/Taipei') + pd.Timedelta(days=14)).isoformat()
        if clock(expiry) >= clock(received):
            events.extend((factor(ticker, 'tdcc_gt400', sum(bands.values()), day, expires_at=expiry),
                           factor(ticker, 'tdcc_gt1000', bands[15], day, expires_at=expiry)))
    return events


def revenue(payload, day, received):
    """MOPS monthly revenue releases using their documented year/month and units."""
    events = []
    fields = ('營業收入-當月營收','營業收入-上月營收','營業收入-去年當月營收')
    for row in payload:
        period = str(row['資料年月']).replace('/','').replace('-','')
        if len(period) not in {5,6} or not period.isdecimal():
            raise ValueError('Expected monthly revenue period')
        effective = date(int(period[:-2])+(1911 if len(period)==5 else 0),int(period[-2:]),1).isoformat()
        ticker = str(row['公司代號']).strip()
        current, prior, year_ago = (number(row.get(name)) for name in fields)
        expiry = (pd.Timestamp(effective,tz=LOCAL)+pd.offsets.MonthBegin(3)).isoformat()
        if current is None or effective > day or clock(expiry) < clock(received):
            continue
        events.append(factor(ticker,'revenue_monthly',current,effective,expires_at=expiry))
        for label, ref in [('yoy',year_ago),('mom',prior)]:
            if ref is not None and ref > 0:
                events.append(factor(ticker,'revenue_'+label,current/ref-1,effective,expires_at=expiry))
    return events


def taifex_daily(payload, day):
    """Import dated report rows after official column and session validation."""
    events = []
    for row in payload:
        if row['date'] != day or row['session'] != 'regular':
            raise ValueError('Expected same-session TAIFEX regular report')
        series = row['series']
        allowed = {'put_call_volume_ratio', 'put_call_open_interest_ratio', 'tx_foreign_net_oi',
                   'tx_trust_net_oi', 'tx_dealer_net_oi'}
        value = number(row['value'])
        if series not in allowed or value is None:
            raise ValueError('Unknown TAIFEX metric or value')
        events.append(factor('*','taifex_'+series,value,day,published_at=row.get('published_at')))
    return events


def night_candles(payload, day, received, *, product, contract, day_close, spot_close=None, prior_volume=None):
    """Summarize only completed 1-minute candles of a preselected concrete contract."""
    from .receipts import cutoff

    if product not in {'tx', 'mtx', 'te', 'tf'} or payload.get('symbol') != contract or not day_close > 0:
        raise ValueError('Unexpected night contract or reference close')
    if payload.get('timeframe') not in {'1', 1}:
        raise ValueError('Expected one-minute night candles')
    limit = min(clock(received), cutoff(day, 55))
    begun = pd.Timestamp(day, tz='Asia/Taipei') + pd.Timedelta(hours=15)
    times = {}
    for row in payload['data']:
        timestamp = clock(row['date'])
        if begun <= timestamp and timestamp + pd.Timedelta(minutes=1) <= limit:
            values = [number(row[key]) for key in ('close', 'high', 'low', 'volume')]
            if any(x is None for x in values) or min(values[:3]) <= 0 or values[-1] < 0 or values[2] > values[1]:
                raise ValueError('Invalid night candle')
            if timestamp in times:
                raise ValueError('Duplicate night candle')
            times[timestamp] = values
    if not times:
        return []
    last = max(times)
    close = times[last][0]
    sizes = sum(x[3] for x in times.values())
    fields = dict(return_=close/day_close-1, range=(max(x[1] for x in times.values()) -
                  min(x[2] for x in times.values()))/day_close, volume=sizes,
                  age_minutes=(limit-last).total_seconds()/60)
    if spot_close is not None and spot_close > 0:
        fields['basis_change'] = (close-day_close)/spot_close
    if prior_volume is not None and prior_volume > 0:
        fields['volume_ratio'] = sizes/prior_volume
    return [factor('*', f'night_{product}_{key.rstrip("_")}', value, day,
                   published_at=last+pd.Timedelta(minutes=1)) for key, value in fields.items()]


def import_bundle(path, store):
    """Read a bounded local adapter bundle. The evidence class is part of the input."""
    document = json.loads(path.read_bytes())
    day, source, kind, received = (document[key] for key in ('day','source','evidence','received_at'))
    raw_path = (path.parent / document['payload']).resolve()
    if not raw_path.is_relative_to(path.parent.resolve()) or not raw_path.is_file():
        raise ValueError('Provider payload must be inside its private bundle directory')
    raw = raw_path.read_bytes()
    if digest(raw) != document['sha256']:
        raise ValueError('Provider bundle payload mismatch')
    adapter = document.get('adapter', 'normalized')
    payload = json.loads(raw)
    if adapter in TWSE_DAILY_COLUMNS:
        events = twse_daily(payload, day, adapter)
    elif adapter == 'tdcc':
        events = tdcc(payload, received)
    elif adapter == 'night':
        events = night_candles(payload, day, received, **document['contract'])
    elif adapter == 'mops_revenue':
        events = revenue(payload,day,received)
    elif adapter == 'taifex':
        events = taifex_daily(payload,day)
    elif adapter == 'normalized':
        # Normalized event values must be in the hashed payload itself.
        events = payload
    else:
        raise ValueError('Unknown receipt adapter')
    return store.capture(day, source, raw, received, events, kind=kind)


def poll_fugle(store, day, configuration):
    """Optional bounded read using an existing credential and concrete month contracts."""
    import requests
    from ..credentials import load_credentials

    definitions = json.loads(configuration.read_bytes())
    if not isinstance(definitions,dict) or not set(definitions) <= {'tx','mtx','te','tf'}:
        raise ValueError('Unexpected configured futures families')
    credential = load_credentials().get('FUGLE_API_KEY').get_secret_value()
    total = {'imported':0, 'invalid':0}
    for product, terms in definitions.items():
        symbol = terms['contract']
        if not re.fullmatch(r'[A-Z0-9]{3,14}',symbol):
            raise ValueError('Expected a concrete Fugle month symbol')
        url = 'https://api.fugle.tw/marketdata/v1.0/futopt/intraday/candles/'+symbol
        raw = b''
        received = datetime.now(timezone.utc)
        try:
            with requests.get(url, params={'date':day,'session':'afterhours','timeframe':'1'},
                              headers={'X-API-KEY':credential}, timeout=(3,8), allow_redirects=False,
                              stream=True) as response:
                if response.status_code != 200:
                    raise ValueError('Fugle read unavailable')
                buffer = bytearray()
                for chunk in response.iter_content(16384):
                    buffer.extend(chunk)
                    if len(buffer) > 500_000:
                        raise ValueError('Unexpected Fugle response size')
                raw = bytes(buffer)
                received = datetime.now(timezone.utc)
            events = night_candles(json.loads(raw),day,received,product=product,**terms)
            store.capture(day,'fugle_'+product,raw,received,events,status='ready' if events else 'not_ready')
        except (requests.RequestException, ValueError, KeyError, TypeError):
            store.capture(day,'fugle_'+product,b'',received,[],status='unavailable')
            total['invalid'] += 1
        else:
            total['imported'] += 1
    return total
