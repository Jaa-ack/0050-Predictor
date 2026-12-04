"""Compare the TX evening-open proxy, exchange ticks and cash-action vintages."""

import argparse
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from scripts.freeze_horizon_weight_paper import reproduce, verified_input
from scripts.research_horizon_candidates import _scored, night_overlays
from scripts.research_horizon_factor_pair import historical_cash, horizon_cash
from scripts.research_horizon_weights import tx_windows
from scripts.research_opening_horizons import build_inputs, load_input
from scripts.research_opening_roster_replay import grids, review
from twquant.direction_audit import load_membership_snapshot
from twquant.horizon_next.operations import RUNTIME, source_sha
from twquant.horizon_next.research import _reference
from twquant.horizon_next.validation import KEYS, grid, split, trial
from twquant.horizon_weight_paper import price_probability, snapshot
from twquant.horizon_weight_study import Fold
from twquant.opening_gap import _sha, _write_json
from twquant.opening_horizons import HORIZONS, PRICE
from twquant.taifex_history import parse_taifex_history
from twquant.universe import TRAINING_TICKERS


def evening_open(history, calendar):
    """The attributed night starts on the previous cash session, using that day's TX close."""
    history = history.loc[history.contract.eq('TX')]
    night = history.loc[history.session.eq('night') & history.open.gt(0) & history.trade_date.isin(calendar),
                        ['trade_date', 'expiry', 'open']].copy()
    night['date'] = night.trade_date.map(pd.Series(calendar[:-1], index=calendar[1:]))
    night = night.loc[night.date.notna() & night.expiry.ge(night.date.dt.strftime('%Y%m'))]
    night = night.sort_values(['date', 'expiry']).drop_duplicates('date')
    regular = history.loc[history.session.eq('regular') & history.close.gt(0), ['trade_date', 'expiry', 'close']]
    pair = night.merge(regular.rename(columns={'trade_date': 'date'}),
                       on=['date', 'expiry'], how='left', validate='one_to_one')
    return pair.assign(f_evening_open=pair.open / pair.close - 1).set_index('date')


def _evening_prefix_audit(history, calendar, opens, cutoffs):
    checks = []
    for day in cutoffs:
        attribution = calendar[calendar.get_loc(day) + 1]
        visible = history.trade_date.le(day) | (history.trade_date.eq(attribution) & history.session.eq('night'))
        prefix = evening_open(history.loc[visible], calendar[calendar <= attribution])
        pd.testing.assert_frame_equal(prefix.sort_index(), opens.loc[opens.index <= day].sort_index())
        checks.append(dict(date=str(day.date()), compared_sessions=len(prefix)))
    return checks


def _tilts(rows):
    rows = rows.copy()
    rows['f_evening_beta'] = rows.f_evening_open * rows.f_beta_60
    return rows


def _namespaced_prices(args, manifest):
    return SimpleNamespace(history=verified_input(manifest, 'response_lag2.parquet', 'inputs'),
                           transfer_bars=verified_input(manifest, '/roster-transfer-', 'inputs'),
                           calendar=verified_input(manifest, 'retrospective_sessions.csv', 'inputs'),
                           official_bars=args.official_bars, events=None, flows=None,
                           night=verified_input(manifest, 'futures_selected_', 'inputs'), fx=None, adr=None)


def _night_open_study(panel, held, later, calendar):
    variables = {'price': PRICE, 'prior_completed': (*PRICE, 'f_tx_completed_night_return'),
                 'evening_open': (*PRICE, 'f_evening_open'),
                 'evening_open_beta': (*PRICE, 'f_evening_open', 'f_evening_beta')}
    horizon_panel = panel.rename(columns={'return_1': 'actual_return', 'target_date_1': 'target_date',
                                         'label_available_at_1': 'label_available_at'}).assign(horizon=1)
    first = held.date.min()
    end = calendar.get_loc(first) - max(HORIZONS)
    past = [calendar[end-126*k:end-126*(k-1)] for k in range(4, 0, -1)]
    dev_records, final_records, final_models = [], [], {}
    for dates in [*past, pd.DatetimeIndex(sorted(held.date.unique()))]:
        train, calibration, selection = split(horizon_panel, calendar, dates[0], 1)
        development = dates[0] != first
        rows = (horizon_panel.loc[horizon_panel.date.isin(dates) & horizon_panel.ticker.isin(TRAINING_TICKERS)]
                if development else held[KEYS].merge(horizon_panel, on=KEYS, validate='one_to_one'))
        fold = Fold(train, calibration, selection, rows, PRICE, {})
        records = rows[[*KEYS, 'actual_return', 'f_evening_open']].copy()
        for key, columns in variables.items():
            forecast = fold.evaluate(key, columns)
            records[key] = forecast['p']
            records[key+'_threshold'] = forecast['threshold']
        if development:
            dev_records.append(records)
        else:
            final_records.append(records)
            if not np.allclose(records.actual_return, held.actual_return, atol=1e-10, rtol=0, equal_nan=True):
                raise ValueError('Evening-open replay changed a sealed label')
            newer = later.merge(horizon_panel, on=KEYS, validate='one_to_one')
            extension = newer[[*KEYS, 'actual_return', 'f_evening_open', 'target_date']].copy()
            for key in variables:
                extension[key] = fold.predict_selected(key, newer)
                extension[key+'_threshold'] = fold.results[key]['threshold']
                final_models[key] = (fold.models[variables[key]][0], fold.results[key]['offset'],
                                     fold.results[key]['threshold'])
    final, = final_records

    def score(rows, candidate, reference):
        return _scored(rows.assign(candidate=rows[candidate], reference=rows[reference],
                                   candidate_threshold=rows[candidate+'_threshold'],
                                   reference_threshold=rows[reference+'_threshold']))['1']

    results = {}
    for name in variables:
        control = 'evening_open' if name == 'evening_open_beta' else 'price'
        results[name] = dict(control=control, development=[score(rows, name, control) for rows in dev_records],
            historical=score(final, name, control), extension=score(extension.loc[extension.target_date.notna()], name, control))
    return results, final, extension, final_models


def _first_tick(raw, day, expiry):
    fields = ['成交日期', '商品代號', '到期月份(週別)', '成交時間', '成交價格']
    with zipfile.ZipFile(io.BytesIO(raw)) as archive, archive.open(archive.infolist()[0]) as source:
        tick = pd.read_csv(source, encoding='cp950', usecols=fields, dtype=str)
    date, symbol, month, time, price = (tick[c].str.strip() for c in fields)
    eligible = date.eq(day.strftime('%Y%m%d')) & symbol.eq('TX') & month.eq(expiry) & time.between('150000', '194959')
    indices = time.loc[eligible].sort_values(kind='stable').index
    return float(price.loc[indices[0]])


def _tick_study(panel, later, calendar, ticks, opens, prices, price_model):
    tx_close = prices.loc[prices.contract.eq('TX') & prices.session.eq('regular')].set_index(['trade_date', 'expiry']).close
    records, hashes = [], {}
    for path in sorted(ticks.glob('Daily_????_??_??.zip')):
        attribution = pd.to_datetime(path.stem.removeprefix('Daily_'), format='%Y_%m_%d')
        if attribution not in calendar or calendar.get_loc(attribution) == 0:
            continue
        anchor = calendar[calendar.get_loc(attribution)-1]
        if anchor not in set(later.date):
            continue
        raw = path.read_bytes()
        hashes[str(attribution.date())] = _sha(path)
        observation = tx_windows(raw, anchor)
        if observation is None:
            records.append((anchor, np.nan, np.nan, False, False))
            continue
        expiry, early, late = observation
        close = tx_close.get((anchor, expiry), np.nan)
        first = _first_tick(raw, anchor, expiry)
        archive_open = opens.loc[anchor] if anchor in opens.index else None
        matches = archive_open is not None and archive_open.expiry == expiry
        records.append((anchor, early/close-1, late/close-1, matches, bool(matches and np.isclose(first, archive_open.open))))
    windows = pd.DataFrame(records, columns=['date', 'early', 'late', 'same_contract', 'same_open']).set_index('date')
    rows = later.loc[later.date.isin(windows.index)].merge(panel, on=['date', 'ticker'], validate='one_to_one')
    rows = rows.join(windows[['early', 'late']], on='date').rename(columns={'return_1': 'actual_return'})
    rows['base'] = price_probability(rows, price_model)
    expanded = pd.concat([rows[[*KEYS, 'actual_return', 'base', 'early', 'late']], night_overlays(rows)], axis=1)
    expanded['threshold'] = price_model['threshold']
    pairs = {}
    for name in ('early_sign', 'late_sign', 'early_continuous', 'late_continuous', 'early_beta', 'late_beta'):
        for control in ('base', name.replace('late_', 'early_')) if name.startswith('late_') else ('base',):
            match = expanded.assign(candidate=expanded[name], reference=expanded[control],
                                    candidate_threshold=expanded.threshold, reference_threshold=expanded.threshold)
            pairs[f'{name}_vs_{control}'] = _scored(match)['1']
    covered = windows.dropna(subset=['early', 'late'])
    details = dict(evidence='historical_exchange_time_replay', observed_receipt_days=0,
                   sessions=len(windows), covered_sessions=len(covered), archive_sha256=hashes,
                   same_contract=int(windows.same_contract.sum()), first_print_matches=int(windows.same_open.sum()),
                   direction_changed_between_cutoffs=int(np.sign(covered.early).ne(np.sign(covered.late)).sum()),
                   comparisons=pairs)
    return details, expanded


def _cash_study(weights, original, held, later, panel, cash_model):
    archived = weights['input_sha256']
    paths = sorted(Path(path) for path in archived if '/ex-rights/' in path and not path.endswith('.meta.json'))
    vintages = []
    for path in paths:
        meta = path.with_suffix('.meta.json')
        if any(_sha(p) != archived[str(p)] for p in (path, meta)):
            raise ValueError('The cash-action archive differs from the weight seal')
        vintages.append(pd.Timestamp(json.loads(meta.read_bytes())['received_at']))
    events, coverage = historical_cash(paths)
    summaries, outputs = {}, []
    for h in (5, 10):
        base = original[h]['candidates']['price_linear']
        study = held.loc[held.horizon.eq(h), [*KEYS, 'actual_return', 'reference_close', 'target_date', 'control_price_linear']]
        extension = later.loc[later.horizon.eq(h)].merge(panel, on=['date', 'ticker'], validate='one_to_one')
        extension = extension.rename(columns={f'return_{h}': 'actual_return', f'target_date_{h}': 'target_date'})
        extension['control_price_linear'] = base.predict(extension)
        extension = extension.loc[extension.target_date.notna(), study.columns]
        summaries[str(h)] = {}
        for label, rows in [('historical', study), ('extension', extension)]:
            cash = horizon_cash(rows, events, coverage)
            parameters = cash_model[str(h)]
            no_cash, with_cash = parameters['untreated'], parameters['treated']
            pred = logit(rows.control_price_linear.clip(1e-6, 1-1e-6))
            untreated = expit(no_cash[0] + no_cash[1]*pred)
            effect = with_cash[2] * cash.fillna(0) / .01
            full = expit(logit(untreated.clip(1e-6, 1-1e-6)) + effect)
            half = expit(logit(untreated.clip(1e-6, 1-1e-6)) + effect/2)
            fit = expit(with_cash[0] + with_cash[1]*pred + effect).where(cash.notna(), untreated)
            qualified = rows.date.map(lambda day: min(vintages) < snapshot(day.date().isoformat()))
            if qualified.any():
                raise ValueError('This historical replay expects all official result snapshots to arrive later')
            output = rows[[*KEYS, 'actual_return']].assign(cash_yield=cash, control=untreated,
                       event_only=full, half_impact=half, joint_refit=fit, strict_received=untreated)
            affected = output.cash_yield.gt(0)
            summary = dict(event_slots=int(affected.sum()), event_days=int(output.loc[affected, 'date'].nunique()),
                           source_covered_slots=int(cash.notna().sum()), decision_time_receipt_slots=0,
                           matched={}, affected_slots={})
            for variant in ('event_only', 'half_impact', 'joint_refit', 'strict_received'):
                matched = output.assign(candidate=output[variant], reference=output.control)
                summary['matched'][variant] = _scored(matched)[str(h)]
                if affected.any():
                    summary['affected_slots'][variant] = _scored(matched.loc[affected])[str(h)]
            summaries[str(h)][label] = summary
            outputs.append(output.assign(window=label))
    return summaries, pd.concat(outputs, ignore_index=True)


def run(args):
    out = args.out.resolve()
    if out.exists() or not out.is_relative_to(RUNTIME) or out == RUNTIME:
        raise ValueError('Choose a new private source replay directory')
    held, manifest = _reference(args.baseline)
    inputs = _namespaced_prices(args, manifest)
    weights = json.loads((args.weight_study/'report.json').read_bytes())
    original_file = args.baseline/'models.joblib'
    if _sha(original_file) != manifest['artifacts']['models.joblib']:
        raise ValueError('The baseline model collection differs from its seal')
    original = joblib.load(original_file)
    code = source_sha(), _sha(__file__)
    prices, labels, calendar, receipts, official = load_input(inputs)
    if {str(day): item['sha256'] for day, item in receipts.items()} != weights['official_receipt_sha256']:
        raise ValueError('The official opening archive differs from the weight study')
    roster = load_membership_snapshot(verified_input(manifest, '/membership.json', 'inputs'))
    changes = [review(verified_input(manifest, f'/{number}.json', 'inputs')) for number in ('424', '450')]
    days = calendar[(calendar > held.date.max()) & (calendar <= pd.Timestamp(roster['as_of']))]
    later = grid({str(day.date()): names for day, names in grids(days, roster['tickers'], changes).items()})
    keys = held.loc[held.horizon.eq(1)].reset_index(drop=True)
    symbols = sorted(set(held.ticker) | set(later.ticker) | set(TRAINING_TICKERS))
    history = parse_taifex_history(inputs.night.read_bytes())
    opens = evening_open(history, calendar)
    prefix_checks = _evening_prefix_audit(history, calendar, opens, (held.date.min(), held.date.max()))
    data = build_inputs(prices, labels, calendar, symbols, inputs).join(opens[['f_evening_open']], on='date')
    data = _tilts(data)
    out.mkdir(mode=0o700, parents=True)
    identity = dict(archive_sha256=_sha(inputs.night), weights_sha256=_sha(args.weight_study/'report.json'),
                    baseline_sha256=_sha(args.baseline/'predictions.parquet'), runner_sha256=code[1])
    with trial(out.parent, 'T+1 same-contract evening opening print and stock beta versus matched price', identity) as (ident, record):
        opening, raw, extension, models = _night_open_study(data, keys, later.loc[later.horizon.eq(1)], calendar)
        record.update(trial_id=ident, comparisons=opening)
        open_trial = ident
    price_model, cash_model = reproduce(args.weight_study, args.official_bars)
    with trial(out.parent, 'T+1 19:50 and 19:55 replay on the same sealed pure-price forecast', identity) as (ident, record):
        ticks, tick_rows = _tick_study(data, later.loc[later.horizon.eq(1)], calendar, args.ticks, opens, history, price_model)
        record.update(ticks, trial_id=ident)
        tick_trial = ident
    with trial(out.parent, 'T+5/T+10 pure cash effect versus unchanged prefit price and by actual receipt time', identity) as (ident, record):
        cash, cash_rows = _cash_study(weights, original, held, later, data, cash_model)
        record.update(cash, trial_id=ident)
        cash_trial = ident
    if code != (source_sha(), _sha(__file__)):
        raise ValueError('Source replay code changed during the run')
    pd.concat([raw.assign(window='evening_historical'), extension.assign(window='evening_extension'),
               tick_rows.assign(window='ticks'), cash_rows], ignore_index=True).to_parquet(out/'predictions.parquet', index=False)
    joblib.dump({'evening_open': models, 'pure_price': price_model, 'cash': cash_model}, out/'models.joblib')
    report = dict(evidence='historical_proxy', actual_issue_days=0, training_tickers=TRAINING_TICKERS,
                  code_sha256=code[0], runner_sha256=code[1], official_price_check=official, inputs=identity,
                  model_sha256=_sha(out/'models.joblib'), forecasts_sha256=_sha(out/'predictions.parquet'),
                  prefix_audit=dict(passed=True, checks=prefix_checks,
                                    verified_tick_open_days=ticks['first_print_matches']),
                  variants={'evening_open': dict(trial_id=open_trial, comparisons=opening),
                            'ticks': dict(trial_id=tick_trial, comparisons=ticks),
                            'cash': dict(trial_id=cash_trial, comparisons=cash)})
    _write_json(out/'report.json', report)
    print(json.dumps(dict(trials=[open_trial, tick_trial, cash_trial], tick_days=ticks['sessions'],
                          original_receipt_days=0), ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('baseline', 'official-bars', 'weight-study', 'ticks', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(args)


if __name__ == '__main__':
    main()
