"""Evaluate the four deployed model bundles on a common historical transfer grid."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.operate_top3_paper import historical_overnight
from twquant.horizon_paper import LOCAL
from twquant.horizon_v3 import V3_TASK, predict_portable_v3
from twquant.horizon_v7_portable import V7_TASK_0830, V7_TASK_2000, load_portable_v7, predict_portable_v7
from twquant.opening_gap import _sha, _write_json
from twquant.opening_horizons import HORIZONS
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS

KEYS = ['date', 'ticker', 'horizon']
SYMBOLS = DEFAULT_EVALUATION_TICKERS
START = pd.Timestamp('2026-03-23')
SHORT_END = pd.Timestamp('2026-09-21')
END = pd.Timestamp('2026-12-04')
BUNDLES = {
    'v1_2000_portable.json': V3_TASK,
    'v2_v7_2000_portable.json.gz': V7_TASK_2000,
    'v3_t1_0830_portable.json': V3_TASK,
    'v3_v7_0830_portable.json.gz': V7_TASK_0830,
}


def score_window(slots: pd.DataFrame) -> dict:
    known = slots['actual_return'].notna()
    answered = slots['probability_up'].between(0, 1) & slots['threshold'].between(0, 1, inclusive='neither')
    actual_up = slots['actual_return'].gt(0)
    predicted_up = slots['probability_up'].ge(slots['threshold'])
    hit = known & answered & predicted_up.eq(actual_up)
    pos = known & actual_up
    neg = known & ~actual_up
    return dict(
        expected=len(slots), known=int(known.sum()), answered=int(answered.sum()), correct=int(hit.sum()),
        accuracy=float(hit[known].mean()) if known.any() else None,
        up_recall=float(hit[pos].mean()) if pos.any() else None,
        not_up_recall=float(hit[neg].mean()) if neg.any() else None,
    )


def load_bundles(release: Path, *, names=tuple(BUNDLES)):
    manifest = json.loads((release / 'release_manifest.json').read_bytes())
    if manifest['trained_prior_to'] != START.date().isoformat():
        raise ValueError('Unexpected historical freeze date')
    models, digests = {}, {}
    for name in names:
        task = BUNDLES[name]
        path = release / name
        digest = _sha(path)
        if digest != manifest['files'][name]['sha256']:
            raise ValueError(f'Frozen model fingerprint mismatch: {name}')
        model = load_portable_v7(path) if name.endswith('.gz') else json.loads(path.read_bytes())
        if model['task'] != task or tuple(model['trained_on']) != TRAINING_TICKERS:
            raise ValueError(f'Unexpected task or fitting universe: {name}')
        models[name] = model
        digests[name] = digest
    return models, digests


def historical_v1_cash(rows: pd.DataFrame) -> dict:
    """Cash-only historical proxy, using a bounded pre-announcement window."""
    from scripts.run_v4_backtest_and_monday import _verified_raw
    from twquant.horizon_v4_lab import historical_statutory_actions

    source = Path('artifacts/horizon-next/history-acquisition-20261207/actions')
    files = sorted(source.glob('??????.json'))
    for path in files:
        _verified_raw(path)
    events, _ = historical_statutory_actions(files)
    events = events.loc[events['kind'].eq('息') & events['ticker'].isin(SYMBOLS) & events['cash_or_val'].gt(0)]
    joined = rows[['date', 'ticker', 'reference_close', 'target_date_5', 'target_date_10']].merge(
        events[['ticker', 'ex_date', 'cash_or_val']], on='ticker', how='inner',
    )
    eligible = joined['ex_date'].gt(joined['date']) & joined['ex_date'].le(joined['date'] + pd.Timedelta(days=16))
    result = {}
    for horizon in (5, 10):
        cash = joined.loc[eligible & joined['ex_date'].le(joined[f'target_date_{horizon}'])]
        yields = (cash['cash_or_val'] / cash['reference_close']).groupby([cash['date'], cash['ticker']]).sum()
        result.update({(d, ticker, horizon): float(value) for (d, ticker), value in yields.items() if value > 0})
    return result


def evaluate(release: Path, research: Path, out: Path):
    from scripts.run_v7_optimization import _attach_v7_joint, _build_full_panels, _paired_block_bootstrap

    models, digests = load_bundles(release)
    models_v1, models_v2, models_v3_short, models_v3_long = models.values()
    history, extended, calendar, cal_ext, _, _, macro, valuation, ownership, actions = _build_full_panels(research)
    dates = cal_ext[(cal_ext >= START) & (cal_ext <= END)]
    if len(dates) != 175 or sum(dates <= SHORT_END) != 126:
        raise ValueError('The shared calendar must contain exactly 126 and 175 declared anchors')
    grid = pd.MultiIndex.from_product([dates, SYMBOLS], names=['date', 'ticker'])
    rows = extended.set_index(['date', 'ticker']).reindex(grid).reset_index()
    price_available = rows['reference_close'].gt(0)
    eligible_rows = rows.loc[price_available]
    print(f'Common grid ready: {len(dates)} anchors, {int(price_available.sum())}/{len(rows)} anchor prices', flush=True)

    raw_v1 = predict_portable_v3(models_v1, eligible_rows, cash_yields=historical_v1_cash(eligible_rows))
    _, apply_overnight = historical_overnight(calendar, cal_ext, macro)
    v3_short = predict_portable_v3(models_v3_short, apply_overnight(eligible_rows))
    print('Frozen V1 and V3 T+1 scored on reconstructed inputs', flush=True)

    _, evening = _attach_v7_joint(history, extended, macro, valuation, ownership, actions)
    evening_rows = evening.set_index(['date', 'ticker']).reindex(grid).reset_index().loc[price_available]
    raw_v2 = predict_portable_v7(models_v2, evening_rows)
    del evening, evening_rows
    print('Frozen V2 scored on reconstructed evening inputs', flush=True)

    preopen_macro = macro.assign(available_utc=pd.to_datetime(macro['available_utc'], utc=True)
                                 - pd.Timedelta(hours=12, minutes=30))
    _, preopen = _attach_v7_joint(history, extended, preopen_macro, valuation, ownership, actions)
    preopen_rows = preopen.set_index(['date', 'ticker']).reindex(grid).reset_index().loc[price_available]
    v3_long = predict_portable_v7(models_v3_long, preopen_rows, horizons=(5, 10, 30))
    print('Frozen V3 long horizons scored on reconstructed pre-open inputs', flush=True)

    targets = pd.concat([
        rows[['date', 'ticker', f'target_date_{h}', f'return_{h}']].rename(columns={
            f'target_date_{h}': 'target_date', f'return_{h}': 'actual_return',
        }).assign(horizon=h) for h in HORIZONS
    ], ignore_index=True)
    forecasts = {
        'V1': raw_v1, 'V2': raw_v2,
        'V3': pd.concat([v3_short.loc[v3_short['horizon'].eq(1)], v3_long], ignore_index=True),
    }
    expected_calls = len(eligible_rows) * len(HORIZONS)
    for name, data in forecasts.items():
        if len(data) != expected_calls or not data['probability_up'].between(0, 1).all():
            raise ValueError(f'Invalid forecast coverage or probabilities: {name}')
    scored = pd.concat([
        targets.merge(data, on=KEYS, how='left', validate='one_to_one').assign(strategy=name)
        for name, data in forecasts.items()
    ], ignore_index=True)

    windows = {126: scored.loc[scored['date'].le(SHORT_END)], 175: scored}
    summary = []
    for horizon in HORIZONS:
        for ticker in SYMBOLS:
            for name in forecasts:
                result = {
                    str(count): score_window(window.loc[window['ticker'].eq(ticker) & window['strategy'].eq(name)
                                                       & window['horizon'].eq(horizon)])
                    for count, window in windows.items()
                }
                summary.append(dict(ticker=ticker, horizon=horizon, strategy=name, windows=result))

    # Cross-check the widest V2 window against the previously sealed research report.
    reference = json.loads((research / 'run-01/report.json').read_bytes())['single_freeze_horizons']
    for row in summary:
        if row['strategy'] != 'V2':
            continue
        previous = reference[f'T+{row["horizon"]}']['transfer_175d'][row['ticker']]
        result = row['windows']['175']
        if (result['known'], result['correct']) != (previous['n_valid'], previous['hits']):
            raise ValueError(f'Archived V2 counts differ for {row["ticker"]} T+{row["horizon"]}')

    paired = {}
    for horizon in HORIZONS:
        known = scored.loc[scored['horizon'].eq(horizon) & scored['actual_return'].notna()].copy()
        known['hit'] = (known['probability_up'].notna()
                        & known['probability_up'].ge(known['threshold']).eq(known['actual_return'].gt(0)))
        aligned = known.pivot(index=['date', 'ticker'], columns='strategy', values='hit')
        paired[str(horizon)] = {
            name: _paired_block_bootstrap(aligned.index.get_level_values('date'), aligned[name].to_numpy(),
                                         aligned['V1'].to_numpy(), block_len=horizon)
            for name in ('V2', 'V3')
        }

    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    scored.to_parquet(out / 'predictions.parquet', index=False)
    report = dict(
        evidence_kind='historical_reconstruction', actual_issue_days=0, generated_at=datetime.now(LOCAL).isoformat(),
        start=str(START.date()), short_end=str(SHORT_END.date()), end=str(END.date()),
        model_sha256=digests, training_universe=TRAINING_TICKERS, targets=SYMBOLS,
        predictions_sha256=_sha(out / 'predictions.parquet'), source_runner_sha256=_sha(Path(__file__)),
        rows=summary, paired_175d_vs_v1=paired, v2_archived_175_counts_matched=20,
    )
    _write_json(out / 'report.json', report)
    return len(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, default=Path('artifacts/horizon-next/top3-release-20261209'))
    parser.add_argument('--research', type=Path, default=Path('artifacts/horizon-next/v7-pyramid-20261209'))
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    print(f'Completed {evaluate(args.release, args.research, args.out)} strategy/target/horizon rows', flush=True)


if __name__ == '__main__':
    main()
