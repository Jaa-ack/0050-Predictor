import numpy as np
import pandas as pd
import pytest


def test_targets_follow_market_calendar_and_keep_suspensions_and_late_anchors():
    from twquant.opening_horizons import build_targets

    days = pd.DatetimeIndex(['2026-01-02', '2026-01-05', '2026-01-06', '2026-01-08'])
    df = pd.DataFrame({
        'date': days[[0, 2, 3]], 'ticker': ['2330'] * 3,
        'open': [99., 102., 101.], 'close': [100., 110., 105.], 'adj_close': [50., 110., 105.],
        'volume': [20, 20, 20],
        'available_at': pd.to_datetime(['2026-01-02T20:00:00+08:00',
                                        '2026-01-06T20:00:01+08:00',
                                        '2026-01-08T20:00:00+08:00'], utc=True),
    })
    grid = build_targets(df, days, ['2330', '2454'], horizons=(1, 2))
    test = grid.set_index(['date', 'ticker'])
    assert test.at[(days[0], '2330'), 'target_date_2'] == days[2]
    assert test.at[(days[0], '2330'), 'return_2'] == pytest.approx(.02)
    assert test.at[(days[0], '2330'), 'adjusted_return_2'] == pytest.approx(1.04)
    assert pd.isna(test.at[(days[0], '2330'), 'return_1'])
    assert pd.isna(test.at[(days[2], '2330'), 'return_1'])
    assert test.at[(days[0], '2454'), 'target_date_2'] == days[2]
    assert pd.isna(test.at[(days[0], '2454'), 'return_2'])


def test_training_and_calibration_purge_by_maturity_and_exclude_external_stocks():
    from twquant.opening_horizons import build_targets, fold_samples
    from twquant.universe import TRAINING_TICKERS

    days = pd.bdate_range('2025-01-01', periods=80)
    tickers = [*TRAINING_TICKERS, '1216']
    source = pd.MultiIndex.from_product([days, tickers], names=['date', 'ticker']).to_frame(index=False)
    source['available_at'] = source.date.dt.tz_localize('Asia/Taipei').dt.tz_convert('UTC') + pd.Timedelta(hours=20)
    source = source.assign(open=100., close=100., adj_close=100., volume=1)
    frame = build_targets(source, days, tickers, horizons=(10,))
    train, calibrate, select = fold_samples(frame, days, days[65:69], 10,
                                           training_days=20, calibration_days=12)
    assert len(train.date.unique()) == 20
    assert len(calibrate.date.unique()) == len(select.date.unique()) == 6
    assert train.label_available_at.max() < calibrate.decision_ts.min()
    assert calibrate.label_available_at.max() < select.decision_ts.min()
    assert select.label_available_at.max() < frame.loc[frame.date.eq(days[65]), 'decision_ts'].iloc[0]
    for sample in (train, calibrate, select):
        assert set(sample.ticker) == set(TRAINING_TICKERS)
        assert np.all(sample.actual_return == 0)


def test_adr_enters_only_after_the_us_session_and_only_for_its_issuer(monkeypatch):
    from scripts import research_opening_horizons as study
    dates = pd.DatetimeIndex(['2026-05-05', '2026-05-06']).astype('datetime64[us]')
    shares = {'SPY': (pd.Series([.01, -.01], index=dates), None),
              'TSM': (pd.Series([.03, .01], index=dates), None)}
    monkeypatch.setattr(study, 'load_bars', lambda _: (shares, {}))
    panel = pd.DataFrame({'ticker':['2330','2330','2454'], 'decision_ts':pd.to_datetime(
        ['2026-05-05T12:00Z','2026-05-06T12:00Z','2026-05-06T12:00Z'], utc=True).astype('datetime64[ns, UTC]')})
    values = study.align_market_events(panel, None, None, 'private-bars').f_issuer_adr_excess
    assert pd.isna(values.iloc[0])
    assert values.iloc[1] == pytest.approx(1.03 / 1.01 - 1.)
    assert pd.isna(values.iloc[2])


def test_dual_recall_threshold_uses_direction_cutoff_and_keeps_probability_brier():
    from twquant.opening_horizons import choose_dual_recall, score_forecast

    sample = pd.DataFrame({'ticker':['2330']*4, 'actual_return':[-.02,0.,.01,.03],
                           'signal':[.61,.62,.73,.85]})
    model, threshold, score = choose_dual_recall(sample, {'price_linear':sample.signal})
    assert model == 'price_linear'
    assert .62 < threshold <= .73
    assert score['recall'] == {'up':1., 'not_up':1.}
    assert score['brier'] == pytest.approx((.61**2+.62**2+.27**2+.15**2)/4)
    assert score_forecast(sample, 'signal')['recall']['not_up'] == 0.
