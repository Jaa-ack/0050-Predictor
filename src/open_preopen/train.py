"""Prepare training features and refit the two pre-open components on user-owned data."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from open_preopen.app import WEIGHTS, load_models
from open_preopen.inputs import day_values, feature_prices, features, read_inputs, read_optional
from twquant.horizon_structural_combo import ComboConfig, fit_combo_suite, predict_combo_suite
from twquant.horizon_v3 import export_portable_v3, predict_portable_v3
from twquant.horizon_v7_portable import V7_TASK_0830, export_portable_v7, predict_portable_v7, save_portable_v7
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.universe import TRAINING_TICKERS

PANELS = ('short', 'long')


def prepare(prices, calendar, feeds, freeze):
    fixed = prices.loc[prices['ticker'].isin(TRAINING_TICKERS) & prices['date'].lt(freeze)]
    hist = feature_prices(fixed)
    if set(hist['ticker']) != set(TRAINING_TICKERS):
        raise ValueError('Training requires data for all ten fixed stocks')
    return features(hist, calendar[calendar <= freeze], feeds)


def read_panels(folder, freeze):
    panels = []
    for name in PANELS:
        frame = pd.read_csv(folder / f'{name}.csv', dtype={'ticker': str})
        frame['date'] = day_values(frame['date'])
        columns = ['date', 'ticker', *(column for column in frame if column.startswith('f_'))]
        panels.append(frame.loc[
            frame['date'].lt(freeze) & frame['ticker'].isin(TRAINING_TICKERS), columns
        ])
    return panels


def write_panels(panels, out):
    out.mkdir(parents=True, exist_ok=False)
    for name, frame in zip(PANELS, panels, strict=True):
        columns = ['date', 'ticker', *(column for column in frame if column.startswith('f_'))]
        frame[columns].to_csv(out / f'{name}.csv', index=False)


def training_frames(panels, prices, calendar, freeze):
    fixed = prices.loc[prices['ticker'].isin(TRAINING_TICKERS) & prices['date'].lt(freeze)]
    labels = build_targets(fixed, calendar[calendar <= freeze], TRAINING_TICKERS)
    return [frame.merge(labels, on=['date', 'ticker'], how='inner', validate='one_to_one') for frame in panels]


def train(frames, calendar, freeze, out):
    from twquant.horizon_v7 import V7PyramidEnsemble
    from twquant.horizon_v7 import default_v7_member_configs

    short, long = frames
    long = long.assign(**{f'f_stat_hurdle_{h}': long.get(f'f_stat_hurdle_{h}', 0.0) for h in HORIZONS})
    for horizon in (5, 10, 30):
        for config in default_v7_member_configs(horizon):
            macro_columns = long.columns.intersection(config.macro_cols)
            if not long[macro_columns].nunique().gt(1).any():
                raise ValueError('Refitting the long-horizon model requires varying point-in-time macro features')
    config = ComboConfig(use_futures_struct=True, formulation='student_t_hurdle', use_evening=True)
    metadata = {'trained_prior_to': freeze.date().isoformat(), 'cutoff_label': '08:30'}
    with threadpool_limits(limits=1):
        suite = fit_combo_suite(short, calendar, freeze, config)
        ensembles = {h: V7PyramidEnsemble.fit(long, calendar, freeze, horizon=h) for h in (5, 10, 30)}
    short_doc = export_portable_v3({h: [('ST__B_0830', suite, 1.0)] for h in HORIZONS}, metadata=metadata)
    long_doc = export_portable_v7(ensembles, task=V7_TASK_0830, cutoff_label='08:30', metadata=metadata)
    out.mkdir(parents=True, exist_ok=False)
    (out / WEIGHTS[0]).write_text(json.dumps(short_doc, allow_nan=False), encoding='utf-8')
    save_portable_v7(long_doc, out / WEIGHTS[1])
    manifest = dict(trained_prior_to=metadata['trained_prior_to'], files={
        name: {'sha256': sha256((out / name).read_bytes()).hexdigest()} for name in WEIGHTS
    })
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    loaded_short, loaded_long = load_models(out)

    short_sample = short.tail(100)
    long_sample = long.tail(100)
    actual = predict_portable_v3(loaded_short, short_sample)
    native = predict_combo_suite(suite, short_sample, horizons=(1,))
    joined = native.merge(actual.loc[actual['horizon'].eq(1)], on=['date', 'ticker', 'horizon'], suffixes=('_native', '_portable'))
    np.testing.assert_allclose(joined['probability_up_native'], joined['probability_up_portable'], atol=1e-10, rtol=0)
    outputs = predict_portable_v7(loaded_long, long_sample, horizons=(5, 10, 30))
    for horizon, fitted in ensembles.items():
        probabilities = outputs.loc[outputs['horizon'].eq(horizon), 'probability_up']
        np.testing.assert_allclose(fitted.predict_proba(long_sample), probabilities, atol=1e-10, rtol=0)
    print('Exported and verified T+1, T+5, T+10, T+30 weights')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'train'))
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--freeze', type=pd.Timestamp, required=True)
    parser.add_argument('--panels', type=Path, help='Use your own point-in-time short.csv and long.csv')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prices, calendar = read_inputs(args.input)
    calendar.get_loc(args.freeze)
    if args.panels:
        panels = read_panels(args.panels, args.freeze)
    else:
        as_of = args.freeze.tz_localize('Asia/Taipei').tz_convert('UTC')
        feeds = read_optional(args.input, calendar, as_of)
        panels = prepare(prices, calendar, feeds, args.freeze)
    if args.action == 'prepare':
        write_panels(panels, args.out)
    else:
        train(training_frames(panels, prices, calendar, args.freeze), calendar, args.freeze, args.out)


if __name__ == '__main__':
    main()
