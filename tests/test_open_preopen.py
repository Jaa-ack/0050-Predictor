from pathlib import Path
import json

import pandas as pd
import pytest

from open_preopen import app, inputs


def test_demo_uses_frozen_weights_and_preserves_all_horizons():
    release = Path('artifacts/horizon-next/top3-release-20261209')
    if not (release / 'release_manifest.json').is_file():
        pytest.skip('Local frozen model files are needed for this parity test')
    models = app.load_models(release, release / 'release_manifest.json')
    prices, calendar, anchor = inputs.demo_data()
    result = app.forecast(models, prices, calendar, anchor, ('0050', '1216'))
    assert [(row['ticker'], row['horizon']) for row in result['rows']] == [
        (ticker, horizon) for horizon in (1, 5, 10, 30) for ticker in ('0050', '1216')
    ]
    assert all(0 <= row['probability_up'] <= 1 for row in result['rows'])
    assert result['rows'][0]['target_date'] == calendar[calendar.get_loc(anchor) + 1].date().isoformat()


def test_prediction_excludes_unavailable_price_and_missing_ticker_keeps_four_slots():
    prices, calendar, anchor = inputs.demo_data()
    prices.loc[prices['date'].eq(anchor), 'available_at'] = pd.Timestamp('2099-01-01T00:00:00Z')
    with pytest.raises(ValueError, match='anchor prices'):
        app.forecast(None, prices, calendar, anchor, ('0050',))
    assert len(app.forecast(None, inputs.demo_data()[0], calendar, anchor, ('9999',))['rows']) == 4


def test_dashboard_escapes_inputs_and_labels_evidence():
    result = dict(anchor='2026-12-10', evidence='synthetic_demo', rows=[
        dict(ticker='<img>', horizon=1, direction='up', target_date='2026-12-11',
             probability_up=0.7, actual_up=None),
    ])
    html = app.dashboard(result, ())
    assert '合成示範' in html and '&lt;img&gt;' in html
    assert '<img>' not in html
    assert json.loads(json.dumps(result)) == result


def test_settlement_compares_the_open_with_the_frozen_reference_close():
    calendar = pd.DatetimeIndex(['2026-12-10', '2026-12-11']).astype('datetime64[ns]')
    prices = pd.DataFrame({
        'date': calendar, 'ticker': '0050', 'open': [100, 103], 'close': [110, 105], 'adj_close': [110, 105],
        'volume': [3000, 2000],
        'available_at': pd.to_datetime(['2026-12-10T09:00Z', '2026-12-11T09:00Z']),
    })
    result = dict(anchor='2026-12-10', evidence='local_forecast', rows=[
        dict(ticker='0050', horizon=1, target_date='2026-12-11', reference_close=100, actual_up=None),
    ])
    scored = app.settle(result, prices, calendar, pd.Timestamp('2026-12-11T10:00Z'))
    assert scored['rows'][0]['actual_up'] is True
