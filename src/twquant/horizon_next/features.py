"""Build the same price and behavior factors for replay and shadow issuance."""

import math

import numpy as np
import pandas as pd

from ..features import _timestamps
from ..open_source_factors import causal_feature_audit
from ..universe import TRAINING_TICKERS
from .actions import hurdle


OHLC = ['open', 'high', 'low', 'close']
RETURNS = (1, 5, 10, 20, 30, 60)
PILLARS = {
    'price': ('f_return_', 'f_volatility_', 'f_gap', 'f_intraday', 'f_range', 'f_close_location',
              'f_rvol_', 'f_rsi_', 'f_beta_', 'f_market_', 'f_price_', 'f_normalized_', 'f_residual_'),
    'flow': ('f_flow_', 'f_margin_', 'f_short_', 'f_daytrade_', 'f_tdcc_'),
    'cross_market': ('f_night_', 'f_fx_', 'f_us_', 'f_adr_', 'f_vix_', 'f_taifex_'),
    'events': ('f_revenue_', 'f_notice_'),
}
CONTEXT = ('f_market_volatility_rank', 'f_market_breadth', 'f_market_return_20',
           'f_market_event_breadth', 'f_market_margin_heat', 'f_market_daytrade_heat',
           'f_vix_level', 'f_night_tx_return')
SCALE_SENSITIVE_SOURCE_FIELDS = {
    'f_flow_foreign_net','f_flow_trust_net','f_margin_balance','f_short_margin_balance',
    'f_short_borrow_balance','f_daytrade_shares','f_revenue_monthly',
}


def _divide(numerator, denominator):
    return numerator / denominator.replace(0, np.nan)


def _price_factors(frame, action_terms, ticker):
    prices = frame[OHLC].copy()
    previous = '0001-01-01'
    a, b = 1., 0.
    for day in sorted({event.effective_date for event in action_terms if event.ticker == ticker}):
        scale, shift = hurdle(action_terms, ticker, previous, day)
        a, b = scale * a, scale * b + shift
        mask = prices.index >= pd.Timestamp(day)
        prices.loc[mask] = (frame.loc[mask, OHLC] - b) / a
        previous = day
    prices = prices.where(prices.gt(0))
    opened, high, low, close = (prices[name] for name in OHLC)
    volume = frame.volume.where(close.notna())
    returns = close.pct_change(fill_method=None)
    fields = {f'f_return_{h}': close.pct_change(h, fill_method=None) for h in RETURNS}
    fields['f_volatility_20'] = returns.rolling(20, min_periods=15).std()
    fields['f_volatility_60'] = returns.rolling(60, min_periods=40).std()
    fields['f_gap'] = opened / close.shift() - 1
    fields['f_intraday'] = close / opened - 1
    fields['f_range'] = (high - low) / close
    fields['f_close_location'] = _divide(close - low, high - low)
    fields['f_rvol_20'] = _divide(volume, volume.shift().rolling(20, min_periods=15).mean())
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    fields['f_rsi_14'] = _divide(gain, gain + loss)
    for h in (20, 60, 120):
        fields[f'f_price_high_distance_{h}'] = close / high.rolling(h).max() - 1
        fields[f'f_price_low_distance_{h}'] = close / low.rolling(h).min() - 1
        for side in ('high', 'low'):
            column = f'f_price_{side}_distance_{h}'
            fields[f'f_normalized_{side}_distance_{h}'] = _divide(fields[column], fields['f_volatility_20'] * math.sqrt(h))
    for h in (20, 60):
        # Daily VWAP on the same as-of price scale when turnover is present.
        price_basis = _divide(frame.turnover, volume) if 'turnover' in frame else close * np.nan
        # A split/cash transform also applies to the per-share traded price.
        for day in sorted({event.effective_date for event in action_terms if event.ticker == ticker}):
            scale, shift = hurdle(action_terms, ticker, '0001-01-01', day)
            mask = prices.index >= pd.Timestamp(day)
            price_basis.loc[mask] = (_divide(frame.turnover, volume).loc[mask] - shift) / scale if 'turnover' in frame else np.nan
        vwap = _divide((price_basis * volume).rolling(h).sum(), volume.rolling(h).sum())
        typical = (opened + high + low + close) / 4
        proxy = _divide((typical * volume).rolling(h).sum(), volume.rolling(h).sum())
        fields[f'f_price_vwap_distance_{h}'] = close / vwap - 1
        fields[f'f_price_weighted_typical_distance_{h}'] = close / proxy - 1
        for name in ('vwap', 'weighted_typical'):
            fields[f'f_normalized_{name}_{h}'] = _divide(fields[f'f_price_{name}_distance_{h}'],
                                                        fields['f_volatility_20'] * math.sqrt(h))
    downside = returns.clip(upper=0).pow(2).rolling(20).mean()
    upside = returns.clip(lower=0).pow(2).rolling(20).mean()
    fields['f_price_semivariance_ratio'] = _divide(downside, upside)
    gk = .5 * np.log(high / low).pow(2) - (2 * np.log(2) - 1) * np.log(close / opened).pow(2)
    fields['f_price_garman_klass_20'] = gk.rolling(20).mean().clip(lower=0).pow(.5)
    fields['f_price_upper_wick'] = _divide(high - pd.concat([opened, close], axis=1).max(axis=1), high - low)
    fields['f_price_lower_wick'] = _divide(pd.concat([opened, close], axis=1).min(axis=1) - low, high - low)
    sign = np.sign(returns).fillna(0)
    fields['f_price_signed_streak'] = sign.groupby(sign.ne(sign.shift()).cumsum()).cumcount().add(1) * sign
    extreme_gap = _divide(fields['f_gap'], fields['f_volatility_20'].shift())
    fields['f_price_gap_exhaustion'] = extreme_gap.where(extreme_gap.abs().ge(2), 0).where(extreme_gap.notna()) * fields['f_intraday']
    for h in RETURNS:
        fields[f'f_normalized_return_{h}'] = _divide(fields[f'f_return_{h}'], fields['f_volatility_20'] * math.sqrt(h))
    return pd.DataFrame(fields, index=frame.index)


def _market_context(frame, calendar):
    core = (frame.loc[frame.ticker.isin(TRAINING_TICKERS)].pivot(index='date', columns='ticker', values='f_return_1')
            .reindex(index=calendar, columns=TRAINING_TICKERS))
    market = core.mean(axis=1).where(core.notna().all(axis=1))
    breadth = core.gt(0).mean(axis=1).where(core.notna().all(axis=1))
    frame['f_market_breadth'] = frame.date.map(breadth)
    frame['f_market_volatility_rank'] = frame.date.map(market.rolling(20).std().rolling(126, min_periods=63).rank(pct=True))
    for h in RETURNS:
        cumulative = np.expm1(np.log1p(market).rolling(h).sum())
        frame[f'f_market_return_{h}'] = frame.date.map(cumulative)
    frame['f_beta_60'] = np.nan
    for _, rows in frame.groupby('ticker', sort=False):
        own = rows.set_index('date').f_return_1.reindex(calendar)
        beta = _divide(own.rolling(60, min_periods=30).cov(market), market.rolling(60, min_periods=30).var())
        frame.loc[rows.index, 'f_beta_60'] = rows.date.map(beta).to_numpy()
    for h in RETURNS:
        frame[f'f_residual_return_{h}'] = frame[f'f_return_{h}'] - frame.f_beta_60 * frame[f'f_market_return_{h}']


def _attach_receipts(frame, snapshots):
    records = []
    for day, snapshot in snapshots.items():
        visible = snapshot.features()
        # Daily observations carry only on their declared day unless the adapter
        # explicitly provides an expiry for a weekly/monthly or prior-session series.
        visible = visible.loc[visible.effective_date.eq(day) | visible.expires_at.notna()]
        if visible.empty:
            continue
        slow = visible.loc[visible.feature.str.startswith(('f_tdcc_', 'f_revenue_'))]
        for (ticker, name), values in slow.groupby(['ticker','feature']):
            values = values.sort_values('effective_date')
            if name.startswith('f_tdcc_') and len(values) >= 2:
                records.append(dict(date=pd.Timestamp(day),ticker=ticker,feature=name+'_week_delta',
                                    value=values.value.iloc[-1]-values.value.iloc[-2]))
            if name == 'f_revenue_yoy' and len(values) >= 3:
                records.append(dict(date=pd.Timestamp(day),ticker=ticker,feature='f_revenue_seasonal_delta',
                                    value=values.value.iloc[-1]-values.value.iloc[:-1].median()))
        visible = visible.sort_values(['effective_date', 'available_at']).drop_duplicates(['ticker', 'feature'], keep='last')
        for row in visible.itertuples():
            if any(row.feature.startswith(prefix) for pillar, prefixes in PILLARS.items() if pillar != 'price'
                   for prefix in prefixes):
                records.append(dict(date=pd.Timestamp(day), ticker=row.ticker, feature=row.feature, value=row.value))
    if records:
        fields = pd.DataFrame(records)
        for symbol_group, values in fields.groupby(fields.ticker.eq('*')):
            keys = ['date'] if symbol_group else ['date', 'ticker']
            matrix = values.pivot(index=keys, columns='feature', values='value').reset_index()
            frame = frame.merge(matrix, on=keys, how='left', validate='many_to_one', suffixes=('', '_global'))
            for column in matrix.columns.difference(keys):
                if column+'_global' in frame:
                    frame[column] = frame[column].fillna(frame.pop(column+'_global'))
    frame = _flow_transforms(frame)
    for market, source in [('f_market_event_breadth', 'f_notice_any'), ('f_market_margin_heat', 'f_margin_change_1'),
                           ('f_market_daytrade_heat', 'f_daytrade_ratio')]:
        if source in frame:
            values = frame.loc[frame.ticker.isin(TRAINING_TICKERS)].groupby('date')[source]
            frame[market] = frame.date.map(values.mean().where(values.count().eq(len(TRAINING_TICKERS))))
    if 'f_night_tx_return' in frame:
        frame['f_night_tx_beta'] = frame.f_night_tx_return * frame.f_beta_60
    return frame.drop(columns=list(SCALE_SENSITIVE_SOURCE_FIELDS & set(frame.columns)))


def _flow_transforms(frame):
    ticker = frame.ticker

    def rolling(values, window, statistic):
        groups = values.groupby(ticker,sort=False)
        return groups.transform(lambda x:getattr(x.rolling(window),statistic)())

    for family in ('foreign','trust'):
        imbalance = f'f_flow_{family}_imbalance'
        net = f'f_flow_{family}_net'
        if imbalance not in frame:
            continue
        frame[f'f_flow_{family}_mean5'] = rolling(frame[imbalance],5,'mean')
        if net in frame:
            frame[f'f_flow_{family}_volume_ratio_5'] = _divide(rolling(frame[net],5,'sum'),rolling(frame.volume,5,'sum'))
            side = np.sign(frame[net])
            changes = side.ne(side.groupby(ticker).shift()).groupby(ticker).cumsum()
            frame[f'f_flow_{family}_streak'] = (side.groupby([ticker,changes]).cumcount()+1)*side
    if 'f_margin_balance' in frame:
        margin = frame.f_margin_balance.groupby(ticker)
        for lag in (1,5,20):
            frame[f'f_margin_change_{lag}'] = _divide(frame.f_margin_balance,margin.shift(lag))-1
        frame['f_margin_volume_ratio'] = _divide(frame.f_margin_balance,rolling(frame.volume,20,'mean'))
        frame['f_margin_selloff'] = frame.f_margin_change_1.clip(upper=0)*frame.f_normalized_return_1.clip(upper=0)
        if 'f_flow_foreign_imbalance' in frame:
            frame['f_margin_foreign_divergence'] = frame.f_margin_change_5*frame.f_flow_foreign_imbalance
    if 'f_daytrade_shares' in frame:
        ratio = _divide(frame.f_daytrade_shares,frame.volume)
        average = ratio.groupby(ticker).shift()
        frame['f_daytrade_ratio'] = ratio
        frame['f_daytrade_anomaly'] = _divide(ratio-rolling(average,20,'mean'),rolling(average,20,'std'))
    for name in ('borrow','margin'):
        balance = f'f_short_{name}_balance'
        if balance in frame:
            change = frame[balance]-frame[balance].groupby(ticker).shift()
            frame[f'f_short_{name}_squeeze'] = -_divide(change,rolling(frame.volume,20,'mean')).clip(upper=0)*frame.f_normalized_return_1.clip(lower=0)
    for column in ('f_vix_level','f_taifex_put_call_volume_ratio','f_taifex_put_call_open_interest_ratio'):
        if column in frame:
            frame[column+'_rank126'] = frame[column].groupby(ticker).transform(
                lambda series:series.rolling(126,min_periods=63).rank(pct=True))
    return frame


def build_panel(bars, calendar, snapshots=None, *, adjusted=True):
    """Read prices at each main cutoff; never use other tickers as peers."""
    calendar = pd.DatetimeIndex(calendar).sort_values()
    snapshots = snapshots or {}
    data = bars.copy()
    data['date'] = pd.to_datetime(data.date).astype('datetime64[ns]')
    if (not calendar.is_unique or data.duplicated(['date', 'ticker']).any()
            or not data.date.isin(calendar).all()):
        raise ValueError('Price observations must have unique declared market keys')
    data['available_at'] = _timestamps(data.available_at, 'available_at', allow_missing=True)
    visible = pd.Series(
        pd.DatetimeIndex(data.date).tz_localize('Asia/Taipei').tz_convert('UTC')+pd.Timedelta(hours=19, minutes=50),
        index=data.index)
    # The old historical archive defines reconstructed end-of-day visibility at
    # 20:00. The operator can use it for already acquired warmup sessions only.
    warm = data.get('warmup', pd.Series(False,index=data.index)).eq(True)
    data = data.loc[data.available_at.le(visible + pd.to_timedelta(warm.astype(int)*10,unit='min'))]
    data.loc[~(data.volume.gt(0) | data.ticker.eq('IX0001')), OHLC] = np.nan
    groups = []
    for ticker, rows in data.groupby('ticker', sort=True):
        raw = rows.set_index('date').reindex(calendar)
        values = _price_factors(raw, (), ticker)
        if adjusted:
            versions = {}
            for day, snapshot in sorted(snapshots.items()):
                if pd.Timestamp(day) not in raw.index:
                    continue
                actions = tuple(a for a in snapshot.actions() if a.ticker == ticker and a.effective_date <= day)
                if actions:
                    if actions not in versions:
                        versions[actions] = _price_factors(raw, actions, ticker)
                    values.loc[pd.Timestamp(day)] = versions[actions].loc[pd.Timestamp(day)]
        groups.append(values.assign(ticker=ticker,date=calendar,reference_close=raw.close.to_numpy(),
                                    volume=raw.volume.to_numpy()))
    if not groups:
        raise ValueError('No visible price history')
    frame = pd.concat(groups, ignore_index=True)
    _market_context(frame, calendar)
    frame = _attach_receipts(frame, snapshots)
    frame = frame.drop(columns='volume')
    return frame.replace([np.inf, -np.inf], np.nan)


def prefix_audit(prices, builder, cutoffs):
    # The prefix builder must also truncate the calendar and all receipt inputs.
    full = builder(prices)
    columns = full.columns

    def build(values):
        result = full if values is prices else builder(values)
        if not set(result) <= set(columns):
            raise ValueError('Feature prefix has unexpected columns')
        # A genuinely new source has a column of unknowns in older prefixes.
        return result.loc[result.date.le(values.date.max())].reindex(columns=columns)
    return causal_feature_audit(prices, build, cutoffs)
