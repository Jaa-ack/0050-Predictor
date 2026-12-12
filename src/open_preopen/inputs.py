"""CSV contracts and point-in-time features for the portable pre-open model."""

from pathlib import Path

import numpy as np
import pandas as pd

from twquant.horizon_v3 import build_live_v3_frame
from twquant.horizon_v7_portable import build_live_v7_frame
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS

LOCAL = 'Asia/Taipei'
PRICE_COLS = ['date', 'ticker', 'open', 'high', 'low', 'close', 'adj_close', 'volume', 'available_at']
OVERNIGHT_MACRO = {
    '^SOX': ('f_macro_smh_1d', 'f_macro_tsm_1d'),
    'XLF': ('f_macro_spy_1d', 'f_macro_xlf_1d'),
    '^VIX': ('f_macro_vix_1d',),
    'TWD=X': ('f_macro_usdtwd_1d',),
}
TABLES = {
    'macro': ('symbol', 'available_utc', 'close'),
    'futures': ('trade_date', 'contract', 'expiry', 'session', 'open', 'high', 'low', 'close', 'volume', 'available_at'),
    'institutional': ('date', 'ticker', 'foreign_net', 'trust_net', 'dealer_net', 'available_at'),
    'sbl': ('date', 'ticker', 'SBLShortSalesCurrentDayBalance', 'SBLShortSalesShortSales',
            'SBLShortSalesReturns', 'SBLShortSalesShortCovering', 'SBLShortSalesQuota', 'available_at'),
    'valuation': ('date', 'ticker', 'dividend_yield', 'PBR', 'available_at'),
    'ownership': ('date', 'ticker', 'foreign_ratio', 'available_at'),
    'actions': ('date', 'ticker', 'drop_ratio', 'available_at'),
    'm2': ('date', 'f_macro_m2_yoy', 'available_at'),
    'options': ('date', 'f_txo_skew_10d', 'available_at'),
    'cash_yields': ('date', 'ticker', 'horizon', 'yield', 'available_at'),
}


def day_values(values):
    return pd.to_datetime(values, format='%Y-%m-%d').astype('datetime64[ns]')


def utc_values(values):
    stamps = values.astype(str)
    if not stamps.str.contains(r'(?:Z|[+-]\d{2}:?\d{2})$', regex=True).all():
        raise ValueError('All timestamps must include UTC offsets')
    return pd.to_datetime(stamps, utc=True, format='mixed').astype('datetime64[ns, UTC]')


def read_inputs(folder: Path):
    calendar = pd.DatetimeIndex(day_values(pd.read_csv(folder / 'calendar.csv')['date']))
    if calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError('Calendar sessions must be unique and sorted')
    prices = pd.read_csv(folder / 'prices.csv', dtype={'ticker': str})[PRICE_COLS]
    prices['date'] = day_values(prices['date'])
    prices['available_at'] = utc_values(prices['available_at'])
    if prices.duplicated(['date', 'ticker']).any() or not prices['date'].isin(calendar).all():
        raise ValueError('Prices must be unique and belong to an exchange session')
    for column in PRICE_COLS[2:-1]:
        prices[column] = pd.to_numeric(prices[column], errors='raise')
    return prices, calendar


def cutoff_for(calendar, anchor):
    pos = calendar.get_loc(anchor)
    if pos + 1 == len(calendar):
        raise ValueError('Calendar must include the next exchange session')
    return (calendar[pos + 1].tz_localize(LOCAL) + pd.Timedelta(hours=8, minutes=30)).tz_convert('UTC')


def feature_prices(prices):
    cutoff = prices['date'].dt.tz_localize(LOCAL).dt.tz_convert('UTC') + pd.Timedelta(hours=20)
    return prices.loc[prices['available_at'].le(cutoff)].copy()


def read_optional(folder: Path, calendar, as_of):
    feeds = {}
    for name, columns in TABLES.items():
        path = folder / (name + '.csv')
        if not path.is_file():
            continue
        frame = pd.read_csv(path, dtype={'ticker': str, 'expiry': str})
        if not set(columns).issubset(frame):
            raise ValueError(f'Missing columns in {name}.csv')
        time_column = 'available_utc' if name == 'macro' else 'available_at'
        frame[time_column] = utc_values(frame[time_column])
        frame = frame.loc[frame[time_column].le(as_of)].copy()
        if 'date' in frame:
            frame['date'] = day_values(frame['date'])
            # A late daily reading joins on its first eligible anchor, never an earlier one.
            local_day = frame[time_column].dt.tz_convert(LOCAL).dt.tz_localize(None).dt.normalize()
            if name == 'actions':
                frame = frame.loc[local_day.le(frame['date'])].copy()
                frame['ex_date'] = frame['date']
            elif name == 'cash_yields':
                deadlines = pd.Series(
                    (calendar[1:].tz_localize(LOCAL) + pd.Timedelta(hours=8, minutes=30)).tz_convert('UTC'),
                    index=calendar[:-1],
                )
                frame = frame.loc[frame[time_column].le(frame['date'].map(deadlines))]
            elif name in ('m2', 'options'):
                frame['date'] = frame['date'].where(frame['date'].ge(local_day), local_day)
            else:
                frame = frame.loc[local_day.le(frame['date'])].copy()
        if name == 'sbl':
            frame['stock_id'] = frame['ticker']
        if name == 'futures':
            frame['trade_date'] = day_values(frame['trade_date'])
            deadline = frame['trade_date'].dt.tz_localize(LOCAL).dt.tz_convert('UTC') + pd.Timedelta(hours=8, minutes=30)
            frame = frame.loc[frame['session'].ne('night') | frame[time_column].le(deadline)]
            regular_deadline = deadline + pd.Timedelta(hours=11, minutes=30)
            frame = frame.loc[frame['session'].ne('regular') | frame[time_column].le(regular_deadline)]
        if not frame.empty:
            feeds[name] = frame
    return feeds


def features(prices, calendar, feeds):
    macro = feeds.get('macro')
    futures = feeds.get('futures')
    evening = None
    if futures is not None:
        reg = futures.loc[futures['session'].eq('regular'), ['trade_date', 'contract', 'expiry', 'close']]
        night = futures.loc[futures['session'].eq('night') & futures['contract'].isin(['TX', 'TE'])].copy()
        night['date'] = night['trade_date'].map(dict(zip(calendar[1:], calendar[:-1])))
        night = night.merge(reg, left_on=['date', 'contract', 'expiry'],
                            right_on=['trade_date', 'contract', 'expiry'], suffixes=('', '_regular'))
        night = night.loc[night['expiry'].ge(night['date'].dt.strftime('%Y%m'))
                          & night['close'].gt(0) & night['close_regular'].gt(0) & night['volume'].gt(0)]
        night = night.sort_values('expiry').drop_duplicates(['date', 'contract'])
        if not night.empty:
            night['ret'] = (night['close'] / night['close_regular'] - 1).clip(-0.10, 0.10)
            evening = night.pivot(index='date', columns='contract', values='ret').reindex(columns=['TX', 'TE'])
            evening.columns = ['f_evening_tx_open', 'f_evening_te_open']
            evening['f_evening_te_minus_tx'] = evening.iloc[:, 1] - evening.iloc[:, 0]
            drift = night.assign(drift=(night['close'] / night['open'] - 1).clip(-0.10, 0.10))
            drift = drift.pivot(index='date', columns='contract', values='drift').reindex(columns=['TX', 'TE'])
            drift.columns = ['f_prev_tx_night_ret', 'f_prev_te_night_ret']
            evening = evening.join(drift).reset_index()
    short = build_live_v3_frame(prices, calendar, taifex_history=futures, live_evening=evening)
    if macro is not None:
        deadlines = pd.DataFrame({
            'date': calendar[:-1],
            'cutoff': (calendar[1:].tz_localize(LOCAL) + pd.Timedelta(hours=8, minutes=30)).tz_convert('UTC'),
        })
        for symbol, columns in OVERNIGHT_MACRO.items():
            series = macro.loc[macro['symbol'].eq(symbol)].sort_values('available_utc')
            if series.empty:
                continue
            series = series.assign(change=series['close'].pct_change(fill_method=None).clip(-0.2, 0.2))
            aligned = pd.merge_asof(deadlines, series[['available_utc', 'change']], left_on='cutoff',
                                    right_on='available_utc', tolerance=pd.Timedelta(days=5))
            for column in columns:
                short[column] = short['date'].map(aligned.set_index('date')['change'])
    long = build_live_v7_frame(
        prices, calendar, global_macro_df=macro, taifex_df=futures, inst_df=feeds.get('institutional'),
        sbl_df=feeds.get('sbl'), valuation_df=feeds.get('valuation'), shareholding_df=feeds.get('ownership'),
        actions_df=feeds.get('actions'), m2_yoy_df=feeds.get('m2'), txo_skew_df=feeds.get('options'),
        cutoff_minutes_before_2000=-750,
    )
    return short, long


def demo_data():
    calendar = pd.bdate_range('2025-01-02', periods=640).astype('datetime64[ns]')
    anchor = calendar[-31]
    dates = calendar[calendar <= anchor]
    rows = []
    rng = np.random.default_rng(50)
    common = rng.normal(0.0002, 0.009, len(dates))
    for ticker in dict.fromkeys((*TRAINING_TICKERS, *DEFAULT_EVALUATION_TICKERS)):
        close = 100 * np.exp((common + rng.normal(0, 0.008, len(dates))).cumsum())
        opening = close * np.exp(rng.normal(0, 0.003, len(dates)))
        rows.append(pd.DataFrame({
            'date': dates, 'ticker': ticker, 'open': opening, 'high': np.maximum(close, opening) * 1.01,
            'low': np.minimum(close, opening) * 0.99, 'close': close, 'adj_close': close,
            'volume': rng.integers(100_000, 1_000_000, len(dates)),
            'available_at': (dates.tz_localize(LOCAL) + pd.Timedelta(hours=17)).tz_convert('UTC'),
        }))
    return pd.concat(rows, ignore_index=True), calendar, anchor
