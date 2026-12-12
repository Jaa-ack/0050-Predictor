"""Append-only receipt storage and the two 20:00 shadow input windows."""

from dataclasses import dataclass
from datetime import date, datetime, time
import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import pandas as pd

from ..horizon_paper import LOCAL
from .actions import Action


KINDS = {'observed', 'historical_proxy', 'synthetic'}
FEATURE = re.compile(r'f_[a-zA-Z0-9_]{1,64}')
TICKER = re.compile(r'(?:\*|[A-Za-z0-9]{1,12})')
SOURCE = re.compile(r'[a-zA-Z0-9_-]{1,48}')
GLOBALS = ('f_night_', 'f_fx_', 'f_us_', 'f_vix_', 'f_taifex_', 'f_ext_fmp_', 'f_ext_fred_',
           'f_tx_completed_', 'f_prior_usdtwd_')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def clock(value):
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError('Receipt clock requires an explicit offset')
    return timestamp.tz_convert('UTC')


def cutoff(day, minute):
    return pd.Timestamp(datetime.combine(date.fromisoformat(day), time(19, minute), LOCAL)).tz_convert('UTC')


def immutable_write(path, body):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as staging:
        staging.write(body)
        staging.flush()
        os.fsync(staging.fileno())
        try:
            os.link(staging.name, path)
        except FileExistsError:
            if path.read_bytes() != body:
                raise ValueError('Conflicting immutable artifact') from None


def normalize(event, source, received, raw_sha):
    kind = event.get('kind', 'factor')
    ticker = event['ticker']
    effective = date.fromisoformat(event['effective_date']).isoformat()
    published = clock(event['published_at']) if event.get('published_at') is not None else None
    available = clock(event['available_at']) if event.get('available_at') is not None else received
    expires = clock(event['expires_at']) if event.get('expires_at') is not None else None
    if (published is not None and published > received or received > available
            or expires is not None and expires < available):
        raise ValueError('Receipt clocks are out of order')
    if not TICKER.fullmatch(ticker):
        raise ValueError('Invalid receipt ticker')
    base = dict(kind=kind, ticker=ticker, effective_date=effective, source=source,
                source_published_at=published.isoformat() if published is not None else None,
                clock_basis='source_clock' if published is not None else 'receipt_upper_bound',
                published_at=(published if published is not None else received).isoformat(),
                received_at=received.isoformat(), available_at=available.isoformat(),
                expires_at=expires.isoformat() if expires is not None else None, raw_sha256=raw_sha)
    if kind == 'factor':
        feature = event['feature']
        value = float(event['value'])
        if (not FEATURE.fullmatch(feature) or not math.isfinite(value)
                or ticker == '*' and not feature.startswith(GLOBALS)):
            raise ValueError('Invalid factor receipt')
        return dict(base, feature=feature, value=value)
    if kind == 'action':
        event_id = event['event_id']
        if ticker == '*' or not SOURCE.fullmatch(event_id):
            raise ValueError('Invalid corporate-action receipt identity')
        state = event.get('state', 'active')
        if state not in {'active', 'withdrawn', 'incomplete'}:
            raise ValueError('Invalid corporate-action state')
        terms = dict(event.get('terms', {}))
        if state == 'active':
            Action(ticker=ticker, effective_date=effective, event_id=event_id, **terms).coefficients()
        return dict(base, event_id=event_id, state=state, terms=terms)
    if kind == 'action_coverage':
        through = date.fromisoformat(event['through']).isoformat()
        if through < effective:
            raise ValueError('Invalid corporate-action coverage interval')
        return dict(base, through=through)
    raise ValueError('Unknown receipt type')


def event_key(event):
    if event['kind'] == 'factor':
        return ('factor', event['ticker'], event['feature'], event['effective_date'])
    if event['kind'] == 'action':
        return ('action', event['ticker'], event['event_id'])
    return ('action_coverage', event['ticker'], event['source'])


@dataclass(frozen=True)
class Snapshot:
    day: str
    minute: int
    kind: str
    events: tuple
    attempts: tuple

    @property
    def fingerprint(self):
        return digest(encoded(self.payload()))

    def payload(self):
        return dict(day=self.day, minute=self.minute, evidence=self.kind,
                    events=self.events, attempts=self.attempts)

    def features(self):
        columns = ['ticker', 'feature', 'effective_date', 'value', 'published_at', 'available_at', 'expires_at']
        return pd.DataFrame([event for event in self.events if event['kind'] == 'factor'], columns=columns)

    def actions(self):
        return tuple(Action(ticker=e['ticker'], effective_date=e['effective_date'], event_id=e['event_id'],
                            **e['terms']) for e in self.events if e['kind'] == 'action' and e['state'] == 'active')

    def action_known(self, ticker, target):
        window_covered = any(e['kind'] == 'action_coverage' and e['ticker'] in {ticker, '*'}
                             and e['effective_date'] <= self.day and e['through'] >= target for e in self.events)
        incomplete = any(e['kind'] == 'action' and e['ticker'] == ticker and e['state'] == 'incomplete'
                         and self.day < e['effective_date'] <= target for e in self.events)
        return window_covered and not incomplete


class ReceiptStore:
    def __init__(self, root):
        self.root = Path(root)

    def capture(self, day, source, raw, received, events, *, kind='observed', status='ready'):
        if kind not in KINDS or not SOURCE.fullmatch(source):
            raise ValueError('Invalid receipt source or evidence')
        if clock(received).tz_convert(LOCAL).date().isoformat() != day:
            raise ValueError('Receipt session disagrees with its clock')
        received = clock(received)
        if status not in {'ready', 'not_ready', 'unavailable', 'invalid'} or status != 'ready' and events:
            raise ValueError('Invalid receipt status')
        raw_sha = digest(raw)
        normalized = [normalize(event, source, received, raw_sha) for event in events]
        if len({event_key(e) for e in normalized}) != len(normalized):
            raise ValueError('Duplicate event in receipt')
        body = encoded(dict(day=day, source=source, received_at=received.isoformat(), kind=kind,
                            raw_sha256=raw_sha, events=normalized, status=status))
        immutable_write(self.root / kind / 'raw' / raw_sha, raw)
        immutable_write(self.root / kind / 'receipts' / day / (digest(body) + '.json'), body)
        return digest(body)

    def history(self, day, kind):
        date.fromisoformat(day)
        if kind not in KINDS:
            raise ValueError('Unknown evidence kind')
        receipts = []
        archive = self.root / kind
        verified = set()
        for path in sorted((archive / 'receipts').glob('*/*.json')):
            if path.parent.name > day:
                continue
            data = path.read_bytes()
            doc = json.loads(data)
            fingerprint = digest(data)
            if (path.stem != fingerprint or doc['day'] != path.parent.name or doc['kind'] != kind):
                raise ValueError('Receipt integrity check failed')
            raw_sha = doc['raw_sha256']
            if raw_sha not in verified:
                if not re.fullmatch(r'[0-9a-f]{64}', raw_sha) or digest((archive / 'raw' / raw_sha).read_bytes()) != raw_sha:
                    raise ValueError('Receipt raw payload mismatch')
                verified.add(raw_sha)
            receipts.append((fingerprint, doc))
        return receipts

    def pair(self, day, *, kind='observed', history=None):
        receipts = self.history(day, kind) if history is None else history
        return tuple(select_snapshot(receipts, day, minute, kind) for minute in (50, 55))


def select_snapshot(receipts, day, minute, kind):
    main_cutoff = cutoff(day, 50)
    late_cutoff = cutoff(day, minute)
    selected, attempts, previous_version = {}, [], {}
    ordered = sorted(receipts,key=lambda item:(item[1]['received_at'],item[0]))
    for fingerprint, doc in ordered:
        if doc['kind'] != kind or doc['day'] > day or clock(doc['received_at']) > late_cutoff:
            continue
        if doc['day'] == day:
            attempts.append(dict(receipt_sha256=fingerprint, source=doc['source'], status=doc['status'],
                                 received_at=doc['received_at'], event_count=len(doc['events'])))
        for event in doc['events']:
            night = event.get('feature', '').startswith('f_night_')
            limit = late_cutoff if night else main_cutoff
            availability = clock(event['available_at'])
            if availability > limit or event['kind'] == 'factor' and event['effective_date'] > day:
                continue
            event = dict(event, receipt_sha256=fingerprint)
            key = event_key(event)
            version_key = (event['source'], key)
            signature = (event['raw_sha256'],event.get('value'),event.get('state'),event.get('through'))
            if previous_version.get(version_key) == signature:
                continue
            previous_version[version_key] = signature
            # The original verified timestamp ranks variants before their content digest.
            rank = (availability, clock(event['published_at']), clock(event['received_at']))
            if key not in selected or rank > selected[key][0]:
                selected[key] = (rank, event)
            elif rank == selected[key][0]:
                previous = selected[key][1]
                if {k: v for k, v in event.items() if k != 'receipt_sha256'} != {
                    k: v for k, v in previous.items() if k != 'receipt_sha256'
                }:
                    raise ValueError('Conflicting receipts with identical clocks')
    events = tuple(event for _, event in (selected[k] for k in sorted(selected))
                   if event['expires_at'] is None or clock(event['expires_at']) >=
                   (late_cutoff if event.get('feature', '').startswith('f_night_') else main_cutoff))
    return Snapshot(day, minute, kind, events, tuple(sorted(attempts, key=lambda x: x['receipt_sha256'])))
