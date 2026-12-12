import numpy as np
import pandas as pd

from importlib.util import find_spec

from twquant.opening_horizons import HORIZONS, decision_time
from twquant.universe import TRAINING_TICKERS


def cohort(calendar, columns):
    rows = []
    for index, day in enumerate(calendar[:-max(HORIZONS)]):
        for horizon in HORIZONS:
            target = calendar[index + horizon]
            for stock, ticker in enumerate((*TRAINING_TICKERS, '1216')):
                value = (index % 13 - 6) / 100 + stock / 1000
                rows.append(dict(date=day, ticker=ticker, horizon=horizon, target_date=target,
                                 actual_return=value, label_available_at=decision_time(target),
                                 **{column: value for column in columns}))
    return pd.DataFrame(rows)


def test_shared_split_purges_every_horizon_and_ignores_late_labels():
    assert find_spec('scripts.research_horizon_candidates'), 'The candidate study entry point is missing'
    from scripts.research_horizon_candidates import RECIPES, chronological_split

    calendar = pd.bdate_range('2022-01-03', periods=230)
    data = cohort(calendar, RECIPES['relative_shared'].columns)
    boundary = calendar[225]
    label = data.date.eq(calendar[194]) & data.horizon.eq(30)
    data.loc[label, 'label_available_at'] = decision_time(boundary)
    blocks = chronological_split(data, calendar, boundary, counts=(50, 20, 20))
    for block, next_day in zip(blocks, [blocks[1].date.min(), blocks[2].date.min(), boundary], strict=True):
        assert set(block.ticker) == set(TRAINING_TICKERS)
        assert set(block.horizon) == set(HORIZONS)
        assert block.target_date.lt(next_day).all()
        assert block.label_available_at.lt(decision_time(next_day)).all()
    assert not (blocks[2].date.eq(calendar[194]) & blocks[2].horizon.eq(30)).any()


def test_shared_model_is_unchanged_by_external_fit_and_calibration_rows():
    from scripts.research_horizon_candidates import RECIPES, fit_recipe

    calendar = pd.bdate_range('2022-01-03', periods=100)
    data = cohort(calendar, RECIPES['relative_shared'].columns)
    train, calibration = data.loc[data.date.lt(calendar[45])], data.loc[data.date.ge(calendar[45])]
    core = lambda rows: rows.loc[rows.ticker.isin(TRAINING_TICKERS)]
    recipe = RECIPES['relative_shared']
    model = fit_recipe(train, calibration, recipe)
    control = fit_recipe(core(train), core(calibration), recipe)
    assert np.allclose(model.predict(calibration), control.predict(calibration))
    assert model.predict(calibration).shape == (len(calibration),)


def test_night_candidate_falls_back_to_same_base_if_its_snapshot_is_missing():
    from scripts.research_horizon_candidates import night_overlays

    rows = pd.DataFrame({'base': [.49, .49, .49], 'early': [.005, np.nan, -.002],
                         'late': [.006, .008, np.nan], 'f_beta_60': [1., 1., 1.]})
    predictions = night_overlays(rows)
    assert predictions.loc[0, 'early_sign'] > .49
    assert predictions.loc[1, 'early_sign'] == .49
    assert predictions.loc[1, 'late_continuous'] > .49
    assert predictions.loc[2, 'late_continuous'] == .49
    assert predictions.loc[2, 'early_beta'] < .49


def test_night_open_uses_earlier_same_contract_close_and_only_opening_print():
    assert find_spec('scripts.research_horizon_source_replays'), 'The source replay entry point is missing'
    from scripts.research_horizon_source_replays import evening_open

    days = pd.bdate_range('2026-10-05', periods=3)
    history = pd.DataFrame([
        (days[0], 'regular', '202610', 90., 100.),
        (days[0], 'regular', '202611', 190., 200.),
        (days[1], 'night', '202610', 101., 999.),
        (days[1], 'night', '202611', 199., 1000.),
        (days[1], 'regular', '202611', 200., 210.),
        (days[2], 'night', '202610', 105., 106.),
        (days[2], 'night', '202611', 211., 212.),
    ], columns=['trade_date', 'session', 'expiry', 'open', 'close']).assign(contract='TX')
    result = evening_open(history, days)
    assert np.isclose(result.loc[days[0], 'f_evening_open'], .01)
    assert pd.isna(result.loc[days[1], 'f_evening_open'])
    changed = history.assign(close=history.close.where(history.session.eq('regular'), 5000.))
    pd.testing.assert_frame_equal(result, evening_open(changed, days))
