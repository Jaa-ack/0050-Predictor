"""Freeze, issue, and settle the optimized local 20:00 official paper batch."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from scripts import opening_delivery, operate_opening_horizons as baseline
from scripts.operate_horizon_weight_paper import collect as collect_actions
from scripts.research_opening_book import bar_receipts
from twquant import horizon_production as production
from twquant.horizon_next.operations import locked, source_sha
from twquant.horizon_next.receipts import digest, encoded
from twquant.horizon_paper import LOCAL, cutoff_ns, is_price, make_predictions
from twquant.horizon_weight_paper import export_linear, matched_summary, preview, snapshot
from twquant.opening_compare import _save
from twquant.opening_gap import _sha
from twquant.universe import TRAINING_TICKERS


TASK = '2000_future_open_above_anchor_close_v2'


def fingerprint():
    from scripts import operate_horizon_weight_paper
    from twquant import horizon_weight_paper, taifex_history

    return digest(encoded([source_sha(), *(_sha(module.__file__) for module in
        (production, horizon_weight_paper, operate_horizon_weight_paper, taifex_history)), _sha(__file__)]))


def _source_parameters(research, source_study):
    from scripts import research_horizon_source_replays

    path = source_study/'report.json'
    report = json.loads(path.read_bytes())
    models = source_study/'models.joblib'
    if (report['evidence'] != 'historical_proxy' or report['actual_issue_days'] != 0
            or tuple(report['training_tickers']) != TRAINING_TICKERS or not report['prefix_audit']['passed']
            or report['code_sha256'] != source_sha() or report['runner_sha256'] != _sha(research_horizon_source_replays.__file__)
            or report['inputs']['baseline_sha256'] != _sha(research/'predictions.parquet')
            or report['model_sha256'] != _sha(models)
            or report['forecasts_sha256'] != _sha(source_study/'predictions.parquet')):
        raise ValueError('Source replay integrity or evidence check failed')
    sealed = joblib.load(models)
    opening, offset, threshold = sealed['evening_open']['evening_open']
    if set(sealed['cash']) != {'5', '10'}:
        raise ValueError('Unexpected candidate cash calibration')
    cash = {}
    for h, parameters in sealed['cash'].items():
        intercept, slope, unused_cash_term = parameters['untreated']
        coefficient = parameters['treated'][2]
        if unused_cash_term != 0 or not np.isfinite([intercept, slope, coefficient]).all() or coefficient > 0:
            raise ValueError('Unexpected candidate cash calibration')
        cash[h] = dict(untreated=[intercept, slope], coefficient=coefficient)
    return dict(price=sealed['pure_price'], night_open=export_linear(opening, 1., offset, threshold),
                cash=cash, source_study_sha256=_sha(path))


def freeze(root, research, source_study, calendars, start, history, now):
    if root.exists():
        raise ValueError('Choose a new private directory for the optimized protocol')
    settings = _source_parameters(research, source_study)
    root.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as temporary:
        staging = Path(temporary)/'run'
        formal = baseline.freeze(staging/'baseline', research, calendars, start, now)
        if any(formal['choices'][h] != dict(model='price_linear', threshold=.5) for h in ('5', '10')):
            raise ValueError('The cash scenario requires its original price baseline')
        protocol = dict(task=TASK, trained_on=TRAINING_TICKERS, frozen_at=now.isoformat(),
                        base_sha256=_sha(staging/'baseline'/'protocol.json'), warmup_sha256=_sha(history),
                        code_sha256=fingerprint(), sklearn=version('scikit-learn'), **settings)
        (staging/'protocol.json').write_bytes(encoded(protocol))
        load(staging, _sha(staging/'protocol.json'))
        staging.rename(root)
    return protocol, formal


def load(root, pin):
    raw = (root/'protocol.json').read_bytes()
    if digest(raw) != pin:
        raise ValueError('Optimized protocol fingerprint mismatch')
    protocol = json.loads(raw)
    if (protocol['task'] != TASK or tuple(protocol['trained_on']) != TRAINING_TICKERS
            or protocol['code_sha256'] != fingerprint() or protocol['sklearn'] != version('scikit-learn')):
        raise ValueError('Optimized protocol, code or runtime version mismatch')
    formal = baseline.load_protocol(root/'baseline', protocol['base_sha256'])
    if (len(formal['anchors']) != 126 or formal['frozen_at'] != protocol['frozen_at']
            or _sha(root/'baseline'/'models.joblib') != formal['model_sha256']):
        raise ValueError('Frozen official comparator mismatch')
    return protocol, formal


def _snapshot(day):
    return snapshot(day) - timedelta(microseconds=1)


def roster(root, formal, day):
    sessions = formal['market_calendar']
    prior = sessions[sessions.index(day) - 1]
    return baseline.membership.for_session(root/'membership', date.fromisoformat(day), date.fromisoformat(prior),
                                          as_of=_snapshot(day))


def generate(root, protocol, formal, day, history, verified, feature_receipts):
    if _sha(history) != protocol['warmup_sha256']:
        raise ValueError('Private warmup inputs differ from the pinned version')
    session = date.fromisoformat(day)
    as_of = _snapshot(day)
    market, receipts = bar_receipts(root/'market', [session])
    receipt = receipts.get(session)
    if receipt is None or datetime.fromisoformat(receipt['received_at']) > as_of:
        raise ValueError('Official same-session close is unavailable at the 19:50 snapshot')
    tickers = verified['tickers']
    frame = baseline.forecast_frame(history, root/'market', tickers, day, as_of, feature_receipts,
                                    formal['market_calendar'])
    choices = formal['choices']
    reference, cutoffs = make_predictions(frame, tickers, joblib.load(root/'baseline'/'models.joblib'), choices)
    closes = {symbol: values[1] for symbol, values in market[session].items()
              if symbol in tickers and is_price(values[1])}
    try:
        night = production.night_signal(root/'night-receipts', day)
    except (ValueError, KeyError, TypeError, OSError):
        night = dict(state='invalid_receipt')
    try:
        events, action_sha = preview((root/'factors',), day)
        action_state = 'received' if action_sha is not None else 'missing'
    except (ValueError, KeyError, TypeError, OSError):
        events, action_sha, action_state = [], None, 'invalid_receipt'
    rows, thresholds, details = production.forecasts(frame, reference, cutoffs, protocol, day,
                                                     formal['targets'][day], closes, events, night)
    details.update(prices_sha256=receipt['sha256'], price_receipt_at=receipt['received_at'],
                   observed_price_rows=len(closes), action_sha256=action_sha, action_state=action_state)
    return rows, thresholds, reference, cutoffs, details


def issue(root, protocol, formal, pin, day, history, feature_receipts=None):
    armed = opening_delivery.now_ns()
    deadline = cutoff_ns(day)
    if day not in formal['targets'] or not deadline-600*10**9 <= armed < deadline:
        raise ValueError('Issue on a declared session between 19:50 and 20:00')
    ledger = root/'deliveries.sqlite'
    with locked(root), closing(opening_delivery._open(ledger)) as inbox:
        if opening_delivery._batch(inbox, pin, day) is None:
            verified = roster(root, formal, day)
            if verified is None:
                raise ValueError('No verified 50-stock issuer roster at 19:50')
            rows, thresholds, reference, cutoffs, details = generate(root, protocol, formal, day, history,
                                                                      verified, feature_receipts)
            sent = opening_delivery.now_ns()
            if sent < armed:
                raise ValueError('Publication clock moved backwards')
            payload = encoded(dict(protocol=pin, session=day, evidence_kind='private_local_delivery',
                cutoff_ns=deadline, input_cutoff_ns=deadline-600*10**9, sent_ns=sent, rows=rows,
                thresholds=thresholds, maturities=formal['targets'][day], roster_sha256=verified['receipt_sha256'],
                reference=dict(rows=reference, thresholds=cutoffs), details=details))
            with inbox:
                inbox.execute('INSERT OR IGNORE INTO batches VALUES (?,?,?,?)', (pin, day, payload, digest(payload)))
        return opening_delivery._acknowledge(ledger, pin, day)


def settle(root, formal, pin, now):
    if now.utcoffset() is None:
        raise ValueError('Settlement clock requires a timezone')
    today = now.astimezone(LOCAL).date().isoformat()
    now_ns = int(now.timestamp()) * 10**9 + now.microsecond * 1000
    targets = {day: ends for day, ends in formal['targets'].items() if day <= today}
    due = {date.fromisoformat(day) for day in {*targets, *(d for ends in targets.values() for d in ends.values())}
           if day <= today}
    bars, receipts = bar_receipts(root/'market', sorted(due))
    market = {str(day): prices for day, prices in bars.items()
              if datetime.fromisoformat(receipts[day]['received_at']) <= now}
    candidate, reference, rosters = {}, {}, {}
    night_days, action_slots = Counter(), Counter()
    for day, ends in targets.items():
        verified = roster(root, formal, day)
        names = verified['tickers'] if verified else []
        rosters[day] = names
        batch = opening_delivery.read_day(root/'deliveries.sqlite', pin, day)
        if (batch is None or not verified or batch['roster_sha256'] != verified['receipt_sha256']
                or batch['maturities'] != ends or set(batch['rows']) != set(names)
                or set(batch['reference']['rows']) != set(names) or batch['observed_ns'] > now_ns):
            continue
        candidate[day] = batch
        reference[day] = dict(batch['reference'], observed_ns=batch['observed_ns'])
        if batch['observed_ns'] < cutoff_ns(day):
            night_days.update([batch['details']['night']['state']])
            action_slots.update(batch['details']['cash_slots'])
    report = matched_summary(targets, dict(candidate=candidate, reference=reference), market, rosters, now)
    return dict(evidence='paper_delivery', protocol=pin, as_of=now.isoformat(),
                timely_night_days=dict(night_days), timely_cash_slots=dict(action_slots), **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    modes = parser.add_subparsers(dest='mode', required=True)
    setup = modes.add_parser('freeze')
    for key in ('research', 'source-study', 'history'):
        setup.add_argument('--'+key, type=Path, required=True)
    setup.add_argument('--calendars', type=Path, nargs='+', required=True)
    setup.add_argument('--start', required=True)
    for name in ('check', 'collect-roster', 'collect-market', 'collect-actions', 'import-night', 'forecast', 'settle'):
        mode = modes.add_parser(name)
        mode.add_argument('--pin', required=True)
        if name in ('check', 'forecast'):
            mode.add_argument('--history', type=Path, required=True)
        if name == 'forecast':
            mode.add_argument('--feature-receipts', type=Path)
        elif name == 'collect-market':
            mode.add_argument('--day', type=date.fromisoformat)
        elif name == 'import-night':
            mode.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    now = datetime.now(LOCAL)
    if args.mode == 'freeze':
        _, formal = freeze(args.root, args.research, args.source_study, args.calendars, args.start, args.history, now)
        status = dict(protocol_sha256=_sha(args.root/'protocol.json'), anchors=len(formal['anchors']),
                      first_anchor=formal['anchors'][0], slots_per_day=200)
    else:
        protocol, formal = load(args.root, args.pin)
        day = now.date().isoformat()
        if args.mode == 'check':
            if _sha(args.history) != protocol['warmup_sha256']:
                raise ValueError('Private warmup inputs differ from the pinned version')
            status = dict(state='verified', mode='local_paper', anchors=len(formal['anchors']), slots_per_day=200)
        elif args.mode == 'collect-roster':
            if day not in formal['targets']:
                parser.error('Today is outside the declared forecasting calendar')
            info = baseline.membership.fetch(args.root/'membership', formal['market_calendar'])
            status = dict(effective_date=info['effective_date'], received_at=info['received_at'])
        elif args.mode == 'collect-market':
            session = args.day or now.date()
            if str(session) not in formal['market_calendar'] or session > now.date():
                parser.error('Expected a declared non-future market session')
            status = dict(collected=baseline.fetch_bars(args.root/'market', session))
        elif args.mode == 'collect-actions':
            status = collect_actions(args.root, formal, now)
        elif args.mode == 'import-night':
            status = dict(receipt_sha256=production.import_night(args.root/'night-receipts', args.bundle))
        elif args.mode == 'forecast':
            batch = issue(args.root, protocol, formal, args.pin, day, args.history, args.feature_receipts)
            timely = batch['observed_ns'] < batch['cutoff_ns']
            status = dict(session=day, slots=sum(map(len, batch['rows'].values())), timely=timely,
                          night=batch['details']['night']['state'], cash_slots=batch['details']['cash_slots'])
            print(json.dumps(status), flush=True)
            return int(not timely)
        else:
            with locked(args.root):
                report = settle(args.root, formal, args.pin, now)
                _save(args.root/'results.json', dict(evidence=report['evidence'], results=report['delivery']['candidate']))
                _save(args.root/'evaluation.json', report)
            status = dict(evidence=report['evidence'], horizons={h: {k: v[k] for k in (
                'matured_days', 'expected', 'answered', 'known', 'accuracy')} for h, v in report['candidate'].items()})
    print(json.dumps(status), flush=True)
    return int(status.get('collected') is False)


if __name__ == '__main__':
    raise SystemExit(main())
