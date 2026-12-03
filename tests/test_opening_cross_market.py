import numpy as np
import pandas as pd
import pytest


def test_confirmed_market_sources_only_change_weak_trial_and_preserve_missing_batches():
    from scripts.research_opening_cross_market import policies

    rows = pd.DataFrame({
        'direct_trial': [0., 0., 0., 1., np.nan, 0.],
        'weak_trial': [True, False, True, True, True, True],
        'missing_trial': [False, False, True, True, True, False],
        'night': [.01, .01, .01, -.01, .01, .01],
        'us': [.02, .02, np.nan, -.02, .02, .02],
        'adr': [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        'japan': [np.nan, np.nan, np.nan, np.nan, np.nan, -.03],
        'fx': [np.nan, np.nan, np.nan, np.nan, np.nan, 0.],
    })
    result = policies(rows)
    pd.testing.assert_series_equal(result['weak_trial_consensus'],
        pd.Series([1., 0., 0., 0., np.nan, 0.], name='weak_trial_consensus'))
    assert result.loc[1, 'all_trial_consensus'] == 1.
    assert result.loc[0, 'without_us'] == 0.
    assert result.loc[2, 'only_night'] == 1.
    assert result.loc[0, 'missing_trial_consensus'] == 0.
    assert result.loc[3, 'missing_trial_consensus'] == 0.


def test_receipts_at_or_after_the_publication_reserve_are_excluded():
    from scripts.research_opening_cross_market import as_observed, cutoffs

    day = pd.DatetimeIndex(['2026-11-23'])
    cutoff = cutoffs(day)
    source = pd.Series([.02], index=day)
    dt = cutoff.iloc[0]
    assert as_observed(source, dt - pd.Timedelta(microseconds=1), cutoff, strict=True).notna().all()
    assert as_observed(source, dt, cutoff, strict=True).isna().all()
    assert as_observed(source, dt + pd.Timedelta(days=1), cutoff, strict=True).isna().all()
    with pytest.raises(ValueError):
        as_observed(source, '2026-11-23 08:00:00', cutoff, strict=True)


def test_flat_trial_requires_both_clocks_and_official_answers_remain_separate():
    from scripts.audit_opening_lead import RECIPE
    from scripts.research_opening_cross_market import cutoffs, trial_grid

    sessions = pd.DatetimeIndex(['2026-11-20', '2026-11-23'])
    day = sessions[-1].date()
    stop = cutoffs(sessions).iloc[-1].value // 1000
    pairs = dict(recipe=RECIPE, observed={str(day): [
        dict(ticker=s, one_second_early=False, early_fallback=False) for s in ('2330', '2454')
    ]})
    observations = {str(day): [
        dict(ticker='2330', trial_price=100., trial_exchange_us=stop-2, trial_received_us=stop-1, actual_up=False),
        dict(ticker='2454', trial_price=100., trial_exchange_us=stop-2, trial_received_us=stop, actual_up=False),
    ]}
    references = {str(day): {s:dict(close=100., received_us=stop-100) for s in ('2330', '2454')}}
    bars = {sessions[0].date(): {'2330': (99.,100.), '2454': (99.,100.)},
            day: {'2330': (101.,101.), '2454': (101.,101.)}}
    grid = trial_grid(sessions, ['2330', '2454', '2317'], pairs, observations, references, bars)
    assert grid.weak_trial.to_list() == [True, False, False]
    assert grid.actual_return.iloc[0] == pytest.approx(.01)
    assert pd.isna(grid.direct_trial.iloc[2])
