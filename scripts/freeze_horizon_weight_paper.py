"""Reproduce the selected historical fits and pin the private VM candidate."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.operate_opening_horizons import load_protocol
from scripts.research_horizon_factor_pair import historical_cash, horizon_cash
from scripts.research_opening_horizons import build_inputs, load_input
from twquant.horizon_next.operations import source_sha
from twquant.horizon_next.receipts import immutable_write
from twquant.horizon_next.validation import KEYS, split
from twquant.horizon_paper import LOCAL
from twquant.horizon_weight_paper import export_linear, price_probability, snapshot
from twquant.horizon_weight_study import Fold, _cash_trial, cash_parameters
from twquant.opening_gap import _sha
from twquant.opening_horizons import PRICE
from twquant.universe import TRAINING_TICKERS


def verified_input(manifest, marker, section):
    path, = [Path(name) for name in manifest[section] if marker in name]
    if _sha(path) != manifest[section][str(path)]:
        raise ValueError(f'Archived input fingerprint mismatch for {marker}')
    return path


def reproduce(study, official_bars):
    report = json.loads((study / 'report.json').read_bytes())
    forecasts = study / 'predictions.parquet'
    if (report['evidence'] != 'historical_reconstruction'
            or tuple(report['training_tickers']) != TRAINING_TICKERS
            or report['code_sha256'] != source_sha()
            or not report['prefix_audit'] or any(item['compared_cells'] <= 0 for item in report['prefix_audit'])
            or _sha(forecasts) != report['output_sha256']):
        raise ValueError('Expected the unmodified fixed-ten historical study')
    sealed = pd.read_parquet(forecasts)
    first = pd.Timestamp(report['historical_dates'][0])
    archive = 'archived_input_sha256'
    inputs = SimpleNamespace(history=verified_input(report, 'response_lag2.parquet', archive),
                             transfer_bars=verified_input(report, '/roster-transfer-', archive),
                             calendar=verified_input(report, 'retrospective_sessions.csv', archive),
                             official_bars=official_bars, events=None, flows=None, night=None, fx=None, adr=None)
    prices, labels, calendar, receipts, _ = load_input(inputs)
    if {str(day): info['sha256'] for day, info in receipts.items()} != report['official_receipt_sha256']:
        raise ValueError('Historical official outcome receipts changed')
    held = sealed.loc[sealed.horizon.eq(1) & sealed.trial.eq('price_offset')]
    rows = build_inputs(prices, labels, calendar, sorted(set(held.ticker) | set(TRAINING_TICKERS)), inputs)
    rows = rows.rename(columns={column + '_1': column for column in ('return', 'target_date', 'label_available_at')})
    rows = rows.rename(columns={'return': 'actual_return'})
    train, calibration, selection = split(rows, calendar, first, 1)
    held = held.merge(rows[['date', 'ticker', *PRICE]], on=['date', 'ticker'], how='left', validate='one_to_one')
    fold = Fold(train, calibration, selection, held, PRICE, {})
    fit = fold.evaluate('price_offset', PRICE)
    price = export_linear(fold.models[PRICE][0], fit['temperature'], fit['offset'], fit['threshold'])
    if (len(held) != 6300 or not np.allclose(fit['threshold'], held.threshold, rtol=0, atol=1e-9)
            or not np.allclose(price_probability(held, price), held.probability_up, rtol=0, atol=1e-9)):
        raise ValueError('T+1 fit did not reproduce sealed historical probabilities and cutoff')

    baseline = verified_input(report, 'v3/predictions.parquet', 'input_sha256')
    original = pd.read_parquet(baseline)
    inputs = report['input_sha256']
    actions = sorted(Path(path) for path in inputs if '/ex-rights/' in path and not path.endswith('.meta.json'))
    for path in [*actions, *(p.with_suffix('.meta.json') for p in actions)]:
        if _sha(path) != inputs[str(path)]:
            raise ValueError('Retrospective cash archive changed')
    cash, coverage = historical_cash(actions)
    fits = {}
    for horizon in (5, 10):
        old = original.loc[original.horizon.eq(horizon)].copy()
        old['f_cash_yield'] = horizon_cash(old, cash, coverage)
        old['reference'] = old.probability_up
        old['reference_threshold'] = .5
        development = old.loc[old.phase.eq('development')]
        final = old.loc[old.phase.eq('final') & old.in_basket]
        historical = sealed.loc[sealed.horizon.eq(horizon) & sealed.trial.eq('cash_proxy')]
        untreated, treated, days = cash_parameters(development, first)
        _, calculated = _cash_trial(development, final, horizon)
        joined = historical.merge(calculated, on=KEYS, validate='one_to_one', suffixes=('_sealed', '_fitted'))
        if len(joined) != 6300 or any(not np.allclose(joined[name + '_sealed'], joined[name + '_fitted'],
                                                    atol=1e-9, rtol=0)
                                      for name in ('cash_adjusted', 'cash_control')):
            raise ValueError('Cash fit did not reproduce sealed historical probabilities')
        fits[str(horizon)] = dict(untreated=untreated.tolist(), treated=treated.tolist(), covered_days=days)
    return price, fits


def main():
    from scripts.operate_horizon_weight_paper import TASK, code_fingerprint

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('study', 'official-bars', 'reference', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--history-sha', required=True)
    parser.add_argument('--python-sklearn', required=True)
    args = parser.parse_args()
    if not re.fullmatch('[a-f0-9]{64}', args.history_sha):
        parser.error('Expected the SHA-256 of the private VM warmup history')
    reference = _sha(args.reference / 'protocol.json')
    formal = load_protocol(args.reference, reference)
    if len(formal['anchors']) < 126 or formal['choices']['5']['model'] != 'price_linear' or formal['choices']['10']['model'] != 'price_linear':
        raise ValueError('Unexpected formal comparator or calendar')
    with threadpool_limits(limits=1):
        price, cash = reproduce(args.study, args.official_bars)
    now = datetime.now(LOCAL)
    if now >= snapshot(formal['anchors'][0]):
        raise ValueError('Freeze before the first input snapshot')
    bundle = dict(task=TASK, frozen_at=now.isoformat(), control=reference, code=code_fingerprint(),
                  study=_sha(args.study / 'report.json'), warmup=args.history_sha,
                  trained_on=TRAINING_TICKERS, sklearn=args.python_sklearn, price=price, cash=cash,
                  anchors=formal['anchors'])
    body = json.dumps(bundle, sort_keys=True, allow_nan=False).encode()
    immutable_write(args.out, body)
    print(json.dumps(dict(pin=_sha(args.out), anchors=len(formal['anchors']),
                          reproduced_price_slots=6300, reproduced_cash_slots=12600)))


if __name__ == '__main__':
    main()
