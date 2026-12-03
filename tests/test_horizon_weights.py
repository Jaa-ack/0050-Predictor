import numpy as np
import pandas as pd
import pytest

from twquant.universe import TRAINING_TICKERS


def test_probability_weights_learn_only_on_fixed_ten_and_missing_source_falls_back():
    from twquant.horizon_weight_study import blend, learn_weights

    symbols = [*TRAINING_TICKERS, '2412'] * 4
    known = np.arange(len(symbols)) % 2 == 0
    p = np.where(known, .8, .2)
    data = pd.DataFrame(dict(ticker=symbols, actual_return=np.where(known, .05, -.05),
                             anchor=.5, signal=p, reversed=1-p))
    input_columns = ['anchor', 'signal', 'reversed']
    original = learn_weights(data, input_columns)
    modified = data.copy()
    modified.loc[modified.ticker.eq('2412'), 'actual_return'] *= -1
    np.testing.assert_allclose(original, learn_weights(modified, input_columns))
    assert original[1] > original[0] > original[2]
    assert np.sum(original) == pytest.approx(1.)
    base = np.array([.65, .35])
    predictions = np.column_stack((base, [np.nan, np.nan], [np.nan, np.nan]))
    np.testing.assert_allclose(blend(predictions, original), base)


def test_calibration_preserves_rank_and_balanced_rule_uses_only_fixed_ten():
    from twquant.horizon_weight_study import direction_cutoff, recalibrate

    prices = np.tile([.54, .58, .62, .66], 11)
    settlement = np.tile([-.01, -.02, .02, .01], 11)
    frame = pd.DataFrame(dict(ticker=np.repeat([*TRAINING_TICKERS,'2412'],4),actual_return=settlement,
                              probability=prices))
    y = frame.actual_return.gt(0).to_numpy()
    p = recalibrate(prices, y, 'offset')
    assert list(np.argsort(prices)) == list(np.argsort(p))
    cutoff = direction_cutoff(frame, prices, 'balanced')
    assert .58 < cutoff <= .62
    frame.loc[frame.ticker.eq('2412'),'actual_return'] *= -1
    assert cutoff == direction_cutoff(frame,prices,'balanced')


def test_pair_report_counts_decision_changes_at_identical_probability():
    from twquant.horizon_weight_study import _report_variant

    day = pd.to_datetime(['2026-10-01','2026-10-02'])
    panel = pd.DataFrame(dict(date=day,ticker=['2330']*2,horizon=[1]*2,
        actual_return=[.05,-.04],reference=[.55,.55],reference_threshold=[.5,.5]))
    candidate = dict(p=np.array([.55,.55]),threshold=.6,weights={},fitted_columns=())
    comparison = _report_variant(panel,candidate,'candidate',1,{'half':dict(p=np.array([.55,.55]),threshold=.5)})
    assert comparison['against']['half']['rescued'] == 1
    assert comparison['against']['half']['added_errors'] == 1
    assert comparison['against']['half']['brier_delta'] == 0


def test_tx_windows_use_physical_anchor_date_and_same_contract():
    from io import BytesIO
    from zipfile import ZipFile
    from scripts.research_horizon_weights import tx_windows

    ticks = pd.DataFrame({
        '成交日期':['20261006']*6+['20261007'],
        '商品代號':['TX']*7,
        '到期月份(週別)':['202610','202610','202610','202610','202611','202610','202610'],
        '成交時間':['150000','194959','195000','195450','195459','195500','003000'],
        '成交價格':[98.,99.,101.,102.,900.,200.,300.],
    })
    body = BytesIO()
    with ZipFile(body,'w') as out:
        out.writestr('sample.csv',ticks.to_csv(index=False).encode('cp950'))
    anchor = pd.Timestamp('2026-10-06')
    month, early, late = tx_windows(body.getvalue(),anchor)
    assert (month,early,late) == ('202610',99.,102.)
