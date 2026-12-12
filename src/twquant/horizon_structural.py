"""Standalone structural multi-horizon opening forecast strategy.

This module implements an independent research strategy that reuses existing
twquant calendar, universe, and scoring utilities without modifying any frozen
protocol or existing strategy. All training, scaling, factor construction,
Group DRO reweighting, hurdle estimation, calibration, and prior tracking are
strictly restricted to the immutable Fixed-10 training universe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, ndtr, stdtr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

from .features import _timestamps
from .horizon_next.validation import SEED, fixed_rows, mature_before, uniqueness
from .opening_horizons import DECISION, HORIZONS, build_targets, decision_time
from .universe import TRAINING_TICKERS


FIXED_TECH = ('2330', '2454', '2317', '2308', '3711', '2383', '3037')
FIXED_FIN = ('2881', '2891')
FIXED_OTHER = ('1303',)
TICK_RULE_CHANGE = pd.Timestamp('2027-07-05')

MARKET_BASE_COLS = (
    'f_market_return_1',
    'f_market_return_5',
    'f_market_return_20',
    'f_market_return_60',
    'f_market_gap_1',
    'f_market_breadth',
    'f_market_vol_20',
    'f_market_vol_rank',
    'f_sector_tf_return_1',
    'f_sector_tf_return_5',
    'f_sector_tf_return_20',
)
EVENING_MARKET_COLS = (
    'f_evening_tx_open',
    'f_evening_te_open',
    'f_evening_te_minus_tx',
)
STOCK_CROSS_SECTIONAL_COLS = (
    'f_close_pressure',
    'f_close_vwap_proxy',
    'f_close_rev_intraday',
    'f_gap',
    'f_intraday',
    'f_range',
    'f_price_upper_wick',
    'f_price_lower_wick',
    'f_rvol_20',
    'f_rsi_14',
    'f_vol_ratio_20_60',
    'f_overnight_vol_ratio',
    'f_overnight_up_rate_60',
    'f_normalized_return_1',
    'f_normalized_return_5',
    'f_normalized_return_20',
    'f_normalized_return_60',
    'f_residual_return_1',
    'f_residual_return_5',
    'f_residual_return_20',
    'f_price_high_distance_20',
    'f_price_low_distance_20',
    'f_price_high_distance_60',
    'f_price_low_distance_60',
)
POOLED_COLS = (*MARKET_BASE_COLS, *STOCK_CROSS_SECTIONAL_COLS, 'f_beta_shrunk', 'f_volatility_20', 'f_volatility_60')


def twse_tick_size(prices, dates=None) -> np.ndarray:
    """Return statutory TWSE tick size in TWD, respecting the 2027-07-05 rule."""
    p = np.asarray(prices, dtype=float)
    tick = np.where(
        p < 10.0,
        0.01,
        np.where(
            p < 50.0,
            0.05,
            np.where(
                p < 100.0,
                0.1,
                np.where(
                    p < 500.0,
                    0.5,
                    np.where(p < 1000.0, 1.0, 5.0),
                ),
            ),
        ),
    )
    if dates is not None:
        dt = pd.DatetimeIndex(dates)
        after = np.asarray(dt >= TICK_RULE_CHANGE, dtype=bool)
        tick = np.where(after & (p >= 1000.0), 1.0, tick)
    return np.where(np.isfinite(p) & (p > 0.0), tick, np.nan)


def _safe_div(num, den):
    return num / den.replace(0.0, np.nan)


def _winsor_rms(series: pd.Series, window: int, min_periods: int, clip: float = 0.12) -> pd.Series:
    clipped = series.clip(-clip, clip)
    return np.sqrt((clipped * clipped).rolling(window, min_periods=min_periods).mean())


def _rolling_beta(own: pd.Series, factor: pd.Series, window: int = 60, min_periods: int = 25) -> pd.Series:
    cov = own.rolling(window, min_periods=min_periods).cov(factor)
    var = factor.rolling(window, min_periods=min_periods).var()
    return cov / var.replace(0.0, np.nan)


def add_structural_features(
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    evening: pd.DataFrame | None = None,
    extra_market: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly causal microstructure, tick-hurdle, and Fixed-10 factor features."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    data = prices.copy()
    data['date'] = pd.to_datetime(data['date']).astype('datetime64[ns]')
    data['available_at'] = _timestamps(data['available_at'], 'available_at', allow_missing=True)
    cutoff = pd.Series(
        pd.DatetimeIndex(data['date']).tz_localize('Asia/Taipei').tz_convert('UTC') + DECISION,
        index=data.index,
    )
    data = data.loc[data['available_at'].le(cutoff)].copy()
    valid = data['volume'].gt(0) | data['ticker'].eq('IX0001')
    data.loc[~valid, ['open', 'high', 'low', 'close']] = np.nan

    groups = []
    for ticker, rows in data.groupby('ticker', sort=True):
        raw = rows.drop_duplicates('date', keep='last').set_index('date').reindex(cal)
        opened = raw['open'].where(raw['open'].gt(0))
        high = raw['high'].where(raw['high'].gt(0))
        low = raw['low'].where(raw['low'].gt(0))
        close = raw['close'].where(raw['close'].gt(0))
        vol = raw['volume'].where(close.notna())

        ret1 = close.pct_change(1, fill_method=None)
        gap = opened / close.shift(1) - 1.0
        intraday = close / opened - 1.0
        tick = pd.Series(twse_tick_size(close.to_numpy(), cal), index=cal)
        tick_pct = tick / close
        hl = (high - low).where(high >= low)
        hl_floor = np.maximum(hl, tick)

        vol20 = ret1.rolling(20, min_periods=12).std()
        vol60 = ret1.rolling(60, min_periods=30).std()
        on_vol20 = _winsor_rms(gap, 20, 10)
        on_vol60 = _winsor_rms(gap, 60, 20)
        intra_vol20 = _winsor_rms(intraday, 20, 10)
        on_scale = np.maximum(on_vol20.fillna(on_vol60).fillna(0.6 * vol20), np.maximum(0.5 * tick_pct, 0.0015))

        delta = close.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

        close_loc = _safe_div(close - low, hl).fillna(0.5).where(close.notna())
        close_pressure = close_loc - 0.5
        typical = (opened + high + low + close) / 4.0
        close_vwap_proxy = _safe_div(close - typical, hl_floor)

        gap_known = gap.notna().astype(float)
        tie_flag = (gap.abs().le(1e-12) & gap.notna()).astype(float)
        up_gap_flag = (gap.gt(0.0) & gap.notna()).astype(float)
        tie_rate_60 = (tie_flag.rolling(60, min_periods=10).sum() + 1.0) / (
            gap_known.rolling(60, min_periods=10).sum() + 10.0
        )
        on_up_60 = (up_gap_flag.rolling(60, min_periods=10).sum() + 5.0) / (
            gap_known.rolling(60, min_periods=10).sum() + 10.0
        ) - 0.5

        fields = dict(
            date=cal,
            ticker=ticker,
            reference_close=close.to_numpy(),
            f_tick_pct=tick_pct.to_numpy(),
            f_gap=gap.to_numpy(),
            f_intraday=intraday.to_numpy(),
            f_range=_safe_div(hl, close).to_numpy(),
            f_close_location=close_loc.to_numpy(),
            f_close_pressure=close_pressure.to_numpy(),
            f_close_vwap_proxy=close_vwap_proxy.to_numpy(),
            f_close_rev_intraday=(close_pressure * intraday).to_numpy(),
            f_rvol_20=_safe_div(vol, vol.shift(1).rolling(20, min_periods=12).mean()).to_numpy(),
            f_volatility_20=vol20.to_numpy(),
            f_volatility_60=vol60.to_numpy(),
            f_overnight_vol_20=on_vol20.to_numpy(),
            f_overnight_vol_60=on_vol60.to_numpy(),
            f_intraday_vol_20=intra_vol20.to_numpy(),
            f_overnight_vol_ratio=_safe_div(on_scale, vol20.clip(lower=1e-4)).to_numpy(),
            f_tick_to_overnight_vol=(tick_pct / on_scale).to_numpy(),
            f_tie_rate_60=tie_rate_60.to_numpy(),
            f_overnight_up_rate_60=on_up_60.to_numpy(),
            f_vol_ratio_20_60=np.log(vol20.clip(lower=1e-4) / vol60.clip(lower=1e-4)).to_numpy(),
            f_rsi_14=_safe_div(gain, gain + loss).to_numpy(),
            f_price_upper_wick=_safe_div(high - pd.concat([opened, close], axis=1).max(axis=1), hl_floor).to_numpy(),
            f_price_lower_wick=_safe_div(pd.concat([opened, close], axis=1).min(axis=1) - low, hl_floor).to_numpy(),
        )
        for h in (1, 5, 10, 20, 30, 60):
            r = close.pct_change(h, fill_method=None)
            fields[f'f_return_{h}'] = r.to_numpy()
            if h in (1, 5, 20, 60):
                fields[f'f_normalized_return_{h}'] = _safe_div(r, vol20.clip(lower=1e-4) * math.sqrt(h)).to_numpy()
        for h in (20, 60):
            fields[f'f_price_high_distance_{h}'] = (close / high.rolling(h, min_periods=10).max() - 1.0).to_numpy()
            fields[f'f_price_low_distance_{h}'] = (close / low.rolling(h, min_periods=10).min() - 1.0).to_numpy()
        groups.append(pd.DataFrame(fields))

    frame = pd.concat(groups, ignore_index=True)

    # Strictly Fixed-10 market and sector context (external tickers never enter).
    core = frame.loc[frame['ticker'].isin(TRAINING_TICKERS)]
    ret_mat = core.pivot(index='date', columns='ticker', values='f_return_1').reindex(index=cal, columns=TRAINING_TICKERS)
    gap_mat = core.pivot(index='date', columns='ticker', values='f_gap').reindex(index=cal, columns=TRAINING_TICKERS)
    mkt_ret1 = ret_mat.mean(axis=1).where(ret_mat.notna().all(axis=1))
    mkt_gap1 = gap_mat.mean(axis=1).where(gap_mat.notna().all(axis=1))
    mkt_breadth = ret_mat.gt(0.0).mean(axis=1).where(ret_mat.notna().all(axis=1))
    mkt_vol20 = mkt_ret1.rolling(20, min_periods=12).std()
    mkt_vol_rank = mkt_vol20.rolling(126, min_periods=40).rank(pct=True)

    tech_ret1 = ret_mat[list(FIXED_TECH)].mean(axis=1).where(ret_mat[list(FIXED_TECH)].notna().all(axis=1))
    fin_ret1 = ret_mat[list(FIXED_FIN)].mean(axis=1).where(ret_mat[list(FIXED_FIN)].notna().all(axis=1))
    sec_tf1 = tech_ret1 - fin_ret1
    sec_tf_gap1 = (
        gap_mat[list(FIXED_TECH)].mean(axis=1).where(gap_mat[list(FIXED_TECH)].notna().all(axis=1))
        - gap_mat[list(FIXED_FIN)].mean(axis=1).where(gap_mat[list(FIXED_FIN)].notna().all(axis=1))
    )

    frame['f_market_return_1'] = frame['date'].map(mkt_ret1)
    frame['f_market_gap_1'] = frame['date'].map(mkt_gap1)
    frame['f_market_breadth'] = frame['date'].map(mkt_breadth)
    frame['f_market_vol_20'] = frame['date'].map(mkt_vol20)
    frame['f_market_vol_rank'] = frame['date'].map(mkt_vol_rank)
    for h in (5, 20, 60):
        cum_m = np.expm1(np.log1p(mkt_ret1.clip(lower=-0.5)).rolling(h, min_periods=max(3, h // 2)).sum())
        frame[f'f_market_return_{h}'] = frame['date'].map(cum_m)
    frame['f_sector_tf_return_1'] = frame['date'].map(sec_tf1)
    frame['f_sector_tf_gap_1'] = frame['date'].map(sec_tf_gap1)
    for h in (5, 20):
        frame[f'f_sector_tf_return_{h}'] = frame['date'].map(sec_tf1.rolling(h, min_periods=max(3, h // 2)).sum())

    # Per-stock Vasicek-shrunk betas against Fixed-10 factors (only own history).
    beta_raw = np.full(len(frame), np.nan)
    beta_shrunk = np.full(len(frame), np.nan)
    beta_on = np.full(len(frame), np.nan)
    beta_sec = np.full(len(frame), np.nan)
    for _, sub in frame.groupby('ticker', sort=False):
        idx = sub.index.to_numpy()
        own_r = sub.set_index('date')['f_return_1'].reindex(cal)
        own_g = sub.set_index('date')['f_gap'].reindex(cal)
        b_r = _rolling_beta(own_r, mkt_ret1, 60, 25)
        b_s = (0.70 * b_r + 0.30 * 1.0).clip(0.0, 2.2)
        b_g_raw = _rolling_beta(own_g, mkt_gap1, 60, 25)
        b_g = (0.65 * b_g_raw + 0.35 * b_s.fillna(1.0)).clip(0.0, 2.2)
        own_resid = own_r - b_s.fillna(1.0) * mkt_ret1
        b_sec = (0.50 * _rolling_beta(own_resid, sec_tf1, 60, 25)).clip(-1.5, 1.5)
        d = sub['date']
        beta_raw[idx] = d.map(b_r).to_numpy()
        beta_shrunk[idx] = d.map(b_s).to_numpy()
        beta_on[idx] = d.map(b_g).to_numpy()
        beta_sec[idx] = d.map(b_sec).to_numpy()

    frame['f_beta_60'] = beta_raw
    frame['f_beta_shrunk'] = beta_shrunk
    frame['f_beta_overnight'] = beta_on
    frame['f_beta_sector'] = beta_sec
    for h in (1, 5, 20):
        frame[f'f_residual_return_{h}'] = frame[f'f_return_{h}'] - frame['f_beta_shrunk'].fillna(1.0) * frame[f'f_market_return_{h}']

    if evening is not None and not evening.empty:
        ev = evening.copy()
        ev['date'] = pd.to_datetime(ev['date']).astype('datetime64[ns]')
        ev_cols = [c for c in ev.columns if c.startswith('f_')]
        frame = frame.merge(ev[['date', *ev_cols]].drop_duplicates('date'), on='date', how='left', validate='many_to_one')

    if extra_market is not None and not extra_market.empty:
        ex = extra_market.copy()
        ex['date'] = pd.to_datetime(ex['date']).astype('datetime64[ns]')
        keys = ['date', 'ticker'] if 'ticker' in ex.columns else ['date']
        ex_cols = [c for c in ex.columns if c.startswith('f_') and c not in frame.columns]
        if ex_cols:
            frame = frame.merge(
                ex[[*keys, *ex_cols]].drop_duplicates(keys),
                on=keys,
                how='left',
                validate='one_to_one' if len(keys) == 2 else 'many_to_one',
            )

    return frame.replace([np.inf, -np.inf], np.nan)


def prefix_audit_structural(prices, calendar, *, evening=None, cutoffs=(), builder=None):
    """Verify causal prefix invariance: truncating future data leaves past features identical."""
    build = builder or (lambda p, c, e: add_structural_features(p, c, evening=e))
    cal = pd.DatetimeIndex(calendar).sort_values()
    full = build(prices, cal, evening).set_index(['date', 'ticker']).sort_index()
    fcols = [c for c in full.columns if c.startswith('f_')]
    total_cells = 0
    for stop in cutoffs:
        stop_ts = pd.Timestamp(stop)
        sub_p = prices.loc[pd.to_datetime(prices['date']) <= stop_ts].copy()
        sub_c = cal[cal <= stop_ts]
        sub_e = evening.loc[pd.to_datetime(evening['date']) <= stop_ts].copy() if evening is not None else None
        pref = build(sub_p, sub_c, sub_e).set_index(['date', 'ticker']).sort_index()
        ref = full.loc[full.index.get_level_values('date') <= stop_ts]
        if not ref.index.equals(pref.index):
            return dict(passed=False, reason='index_mismatch', cutoff=str(stop_ts.date()), compared_cells=total_cells)
        a = ref[fcols].to_numpy(dtype=float)
        b = pref[fcols].to_numpy(dtype=float)
        ok = np.isclose(a, b, atol=1e-12, rtol=1e-10, equal_nan=True)
        total_cells += int(ok.size)
        if not bool(ok.all()):
            return dict(passed=False, reason='value_mismatch', cutoff=str(stop_ts.date()), compared_cells=total_cells)
    return dict(passed=True, compared_cells=total_cells, cutoffs=[str(pd.Timestamp(c).date()) for c in cutoffs])


def horizon_vol_scale(rows: pd.DataFrame, horizon: int) -> np.ndarray:
    """Per-stock causal volatility scale matched to the exact opening horizon."""
    tick = rows.get('f_tick_pct', pd.Series(0.002, index=rows.index)).fillna(0.002).clip(lower=0.0005).to_numpy(dtype=float)
    vol20 = rows.get('f_volatility_20', pd.Series(np.nan, index=rows.index)).to_numpy(dtype=float)
    vol60 = rows.get('f_volatility_60', pd.Series(np.nan, index=rows.index)).to_numpy(dtype=float)
    daily = np.where(np.isfinite(vol20) & (vol20 > 1e-4), vol20, np.where(np.isfinite(vol60) & (vol60 > 1e-4), vol60, 0.018))
    on20 = rows.get('f_overnight_vol_20', pd.Series(np.nan, index=rows.index)).to_numpy(dtype=float)
    on60 = rows.get('f_overnight_vol_60', pd.Series(np.nan, index=rows.index)).to_numpy(dtype=float)
    overnight = np.where(
        np.isfinite(on20) & (on20 > 1e-4),
        on20,
        np.where(np.isfinite(on60) & (on60 > 1e-4), on60, 0.60 * daily),
    )
    if horizon == 1:
        return np.maximum(overnight, np.maximum(0.5 * tick, 0.0015))
    return np.maximum(np.sqrt(overnight * overnight + (horizon - 1.0) * daily * daily), 0.003 * math.sqrt(horizon))


@dataclass
class _Scaler:
    columns: tuple
    low: np.ndarray
    high: np.ndarray
    median: np.ndarray
    robust: RobustScaler

    @classmethod
    def fit(cls, frame: pd.DataFrame, columns: tuple):
        arr = frame.reindex(columns=columns).to_numpy(dtype=float)
        low = np.nanquantile(arr, 0.01, axis=0)
        high = np.nanquantile(arr, 0.99, axis=0)
        low = np.where(np.isfinite(low), low, -1.0)
        high = np.where(np.isfinite(high), high, 1.0)
        clipped = np.clip(arr, low, high)
        med = np.nanmedian(clipped, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        filled = np.where(np.isfinite(clipped), clipped, med)
        robust = RobustScaler().fit(filled)
        return cls(tuple(columns), low, high, med, robust)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        arr = frame.reindex(columns=self.columns).to_numpy(dtype=float)
        clipped = np.clip(arr, self.low, self.high)
        filled = np.where(np.isfinite(clipped), clipped, self.median)
        scaled = np.clip(self.robust.transform(filled), -8.0, 8.0)
        return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class _RFFRidge:
    """Kelly-Malamud-Zhou random Fourier features with heavy Ridge shrinkage."""

    weights: np.ndarray
    bias: np.ndarray
    ridge: Ridge

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, alpha: float, n_features: int = 192, gamma: float = 0.25):
        rng = np.random.default_rng(SEED + x.shape[1])
        w = rng.normal(0.0, math.sqrt(2.0 * gamma / max(1, x.shape[1])), size=(x.shape[1], n_features))
        b = rng.uniform(0.0, 2.0 * math.pi, size=(n_features,))
        z = math.sqrt(2.0 / n_features) * np.cos(x @ w + b)
        design = np.column_stack([x, z])
        model = Ridge(alpha=alpha).fit(design, y, sample_weight=sample_weight)
        return cls(w, b, model)

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = math.sqrt(2.0 / self.weights.shape[1]) * np.cos(x @ self.weights + self.bias)
        return self.ridge.predict(np.column_stack([x, z]))


@dataclass
class _MLPEnsemble:
    """TabM-inspired lightweight multi-seed heavily regularized MLP ensemble."""

    members: tuple

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, alpha: float):
        # Resample deterministically by sample_weight for weighted training
        rng = np.random.default_rng(SEED)
        prob = np.maximum(sample_weight, 1e-12)
        prob = prob / prob.sum()
        members = []
        for s in range(4):
            idx = rng.choice(len(y), size=len(y), replace=True, p=prob)
            net = MLPRegressor(
                hidden_layer_sizes=(24, 12),
                activation='tanh',
                alpha=max(1.0, alpha * 0.15),
                learning_rate_init=0.005,
                max_iter=180,
                early_stopping=False,
                random_state=SEED + s * 17,
            )
            net.fit(x[idx], y[idx])
            members.append(net)
        return cls(tuple(members))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.mean([m.predict(x) for m in self.members], axis=0)


def _fit_regressor(x: np.ndarray, y: np.ndarray, sw: np.ndarray, learner: str, alpha: float):
    if learner == 'rff_ridge':
        return _RFFRidge.fit(x, y, sw, alpha=max(alpha * 2.5, 10.0))
    if learner == 'mlp_ensemble':
        return _MLPEnsemble.fit(x, y, sw, alpha=alpha)
    if learner == 'hgb_shallow':
        return HistGradientBoostingRegressor(
            max_iter=60,
            max_leaf_nodes=7,
            min_samples_leaf=max(40, len(y) // 40),
            l2_regularization=max(6.0, alpha * 0.2),
            early_stopping=False,
            random_state=SEED,
        ).fit(x, y, sample_weight=sw)
    if learner == 'ridge_huber':
        try:
            return HuberRegressor(alpha=alpha, max_iter=300, epsilon=1.5).fit(x, y, sample_weight=sw)
        except Exception:
            return Ridge(alpha=alpha).fit(x, y, sample_weight=sw)
    return Ridge(alpha=alpha).fit(x, y, sample_weight=sw)


def _time_decay_weights(dates: pd.Series, half_life_days: float = 378.0) -> np.ndarray:
    ordered = pd.DatetimeIndex(sorted(dates.unique()))
    pos = pd.Series(np.arange(len(ordered), dtype=float), index=ordered)
    age = (len(ordered) - 1.0) - dates.map(pos).to_numpy(dtype=float)
    w = np.power(0.5, age / max(half_life_days, 1.0))
    return w / np.mean(w)


def _fixed_ten_groups(rows: pd.DataFrame) -> np.ndarray:
    """Assign each Fixed-10 observation to one of 3 structural risk groups."""
    tickers = rows['ticker'].to_numpy()
    grp = np.zeros(len(rows), dtype=int)
    grp[np.isin(tickers, FIXED_FIN)] = 1
    grp[np.isin(tickers, FIXED_OTHER)] = 2
    return grp


def _group_dro_fit(x: np.ndarray, y: np.ndarray, base_w: np.ndarray, groups: np.ndarray, learner: str, alpha: float):
    """Iterative mirror-ascent Group DRO on Fixed-10 risk clusters."""
    uniq = np.unique(groups)
    if len(uniq) <= 1:
        return _fit_regressor(x, y, base_w, learner, alpha), {0: 1.0}
    q = np.full(len(uniq), 1.0 / len(uniq))
    model = None
    eta = 0.6
    for _ in range(5):
        sw = base_w.copy()
        for idx, g in enumerate(uniq):
            mask = groups == g
            if mask.any():
                sw[mask] *= q[idx] / max(base_w[mask].sum() / base_w.sum(), 1e-6)
        sw = sw / np.mean(sw)
        model = _fit_regressor(x, y, sw, learner, alpha)
        pred = model.predict(x)
        losses = np.array([
            float(np.average((pred[groups == g] - y[groups == g]) ** 2, weights=base_w[groups == g]))
            for g in uniq
        ])
        losses = losses / max(float(np.mean(losses)), 1e-6)
        q = q * np.exp(eta * (losses - np.mean(losses)))
        q = np.clip(q, 0.15, 0.60)
        q = q / q.sum()
    return model, {int(g): float(w) for g, w in zip(uniq, q, strict=True)}


def bin_log_odds_pool(probabilities: np.ndarray, y: np.ndarray, *, corr_penalty: float = 0.25, l2_penalty: float = 0.05) -> np.ndarray:
    """Redundancy-penalized (BIN-aware) convex aggregation in log-odds space."""
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(y, dtype=float)
    k = p.shape[1]
    if k == 1:
        return np.array([1.0])
    logits = logit(np.clip(np.where(np.isfinite(p), p, 0.5), 1e-5, 1.0 - 1e-5))
    # Empirical correlation matrix across experts penalizes duplicated/redundant experts
    centered = logits - np.mean(logits, axis=0, keepdims=True)
    norms = np.sqrt(np.mean(centered * centered, axis=0)) + 1e-8
    corr = (centered.T @ centered) / (len(y) * np.outer(norms, norms))
    corr = np.clip(corr, 0.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    def objective(w):
        z = logits @ w
        bce = float(np.mean(np.logaddexp(0.0, z) - y * z))
        # Quadratic form w^T corr w equals sum w_i^2 + sum_{i!=j} corr_ij w_i w_j
        # Minimizing this naturally shrinks redundant experts to share weight!
        redundancy = corr_penalty * float(w @ corr @ w) + l2_penalty * float(np.sum((w - 1.0 / k) ** 2))
        return bce + redundancy

    res = minimize(
        objective,
        np.full(k, 1.0 / k),
        method='SLSQP',
        bounds=[(0.0, 1.0)] * k,
        constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
        options={'ftol': 1e-10, 'maxiter': 300},
    )
    w = np.maximum(res.x if res.success else np.full(k, 1.0 / k), 0.0)
    return w / np.sum(w)


def apply_log_odds_pool(probabilities: np.ndarray, weights: np.ndarray, prior: float = 0.5) -> np.ndarray:
    """Combine expert probabilities in log-odds space with automatic missing-expert renormalization."""
    p = np.asarray(probabilities, dtype=float)
    w = np.asarray(weights, dtype=float)
    avail = np.isfinite(p)
    logits = logit(np.clip(np.where(avail, p, 0.5), 1e-6, 1.0 - 1e-6))
    eff_w = np.where(avail, w[None, :], 0.0)
    denom = eff_w.sum(axis=1, keepdims=True)
    active = denom[:, 0] > 0.0
    combined = np.full(len(p), float(prior), dtype=float)
    combined[active] = expit((logits[active] * eff_w[active]).sum(axis=1) / denom[active, 0])
    return combined


@dataclass(frozen=True)
class StructuralConfig:
    formulation: str = 'student_t_hurdle'  # binary_logistic | student_t_hurdle | ordered_three_class | skew_student_t_hurdle | quantile_crps
    structure: str = 'decoupled'           # pooled | decoupled
    learner: str = 'ridge_huber'           # ridge_huber | rff_ridge | mlp_ensemble | hgb_shallow
    weighting: str = 'neff_decay'          # uniform | neff_decay | group_dro
    reconciliation: str = 'independent'    # independent | path_reconciled
    calibration: str = 'temp_climatology'  # raw_half | temp_climatology | causal_prior_shift | bounded_adaptive
    use_evening: bool = False
    use_extra_market: bool = False
    use_tick_hurdle: bool = True
    fit_mu_shift: bool = True
    training_days: int = 756
    calibration_days: int = 126
    min_feature_days: int = 63
    extra_cols: tuple = ()


def best_structural_configs(*, include_evening: bool = True) -> dict[int, StructuralConfig]:
    """Return the dev-validated standalone structural champion configuration per horizon.

    - T+1: Three-class ordered Student-t (Down / Exact-Tie / Up) with market/residual
      decoupling, statutory TWSE tick-size hurdle, path reconciliation, and zero
      126-day calibration drift shift (`fit_mu_shift=False`) for bull/bear invariance.
    - T+5 / T+10 / T+30: Non-parametric quantile distribution (pinball/CRPS) with
      market/residual decoupling, `neff_decay` weighting, and undiluted physical
      tick + corporate-action hurdles.
    """
    t1_cfg = StructuralConfig(
        formulation='ordered_three_class',
        structure='decoupled',
        learner='ridge_huber',
        weighting='neff_decay',
        reconciliation='path_reconciled',
        calibration='temp_climatology',
        use_evening=include_evening,
        use_tick_hurdle=True,
        fit_mu_shift=False,
    )
    long_cfg = StructuralConfig(
        formulation='quantile_crps',
        structure='decoupled',
        learner='ridge_huber',
        weighting='neff_decay',
        reconciliation='independent',
        calibration='temp_climatology',
        use_evening=include_evening,
        use_tick_hurdle=True,
        fit_mu_shift=False,
    )
    return {1: t1_cfg, 5: long_cfg, 10: long_cfg, 30: long_cfg}


@dataclass
class _HorizonFit:
    horizon: int
    config: StructuralConfig
    prior: float
    # Layer 1 (market/sector)
    mkt_scaler: _Scaler | None = None
    mkt_model: object = None
    sec_model: object = None
    mkt_target_scale: float = 1.0
    sec_target_scale: float = 1.0
    mkt_sigma: float = 0.01
    sec_sigma: float = 0.005
    mkt_vol_med: float = 0.01
    # Layer 2 (stock residual or pooled)
    stock_scaler: _Scaler | None = None
    stock_model: object = None
    stock_scale_model: object = None
    stock_sigma: float = 1.0
    # Quantile models (if quantile_crps)
    quantiles: np.ndarray | None = None
    quantile_models: list = field(default_factory=list)
    # Physical hurdle & Student-t parameters (fitted strictly on Fixed-10)
    gamma_up: float = 0.5
    gamma_dn: float = 0.5
    scale_mult: float = 1.0
    nu: float = 7.0
    skew_xi: float = 1.0
    mu_shift: float = 0.0
    # Calibration & prior shift
    temperature: float = 1.0
    climatology_w: float = 0.0
    climatology_mu: float = 0.0
    prior_shift_kappa: float = 0.0
    threshold: float = 0.5
    # Incremental leg (for path_reconciled)
    leg_mu_weight: float = 0.0
    # Diagnostics
    dro_weights: dict = field(default_factory=dict)
    cal_brier: float = np.nan
    cal_log_loss: float = np.nan


@dataclass
class StructuralSuite:
    config: StructuralConfig
    horizons: dict
    leg_models: dict
    fixed_ten_history: pd.DataFrame
    calendar: pd.DatetimeIndex


def _eligible_cols(df: pd.DataFrame, candidates: tuple, min_days: int) -> tuple:
    return tuple(
        c for c in candidates
        if c in df.columns and df.loc[df[c].notna(), 'date'].nunique() >= min_days
    )


def _split_fixed_ten(frame: pd.DataFrame, calendar: pd.DatetimeIndex, test_start: pd.Timestamp, horizon: int, cfg: StructuralConfig):
    cal = pd.DatetimeIndex(calendar)
    pos = cal.get_loc(pd.Timestamp(test_start))
    core = fixed_rows(frame).copy()
    core['actual_return'] = core[f'return_{horizon}']
    core['target_date'] = core[f'target_date_{horizon}']
    core['label_available_at'] = core[f'label_available_at_{horizon}']

    def window_before(boundary_idx: int, count: int):
        stop = boundary_idx - horizon
        start = stop - count
        if start < 0:
            raise ValueError('Insufficient history for purged structural split')
        days = cal[start:stop]
        ok = core['date'].isin(days) & mature_before(core, cal[boundary_idx])
        part = core.loc[ok].copy()
        if set(part['ticker']) != set(TRAINING_TICKERS):
            raise ValueError('Missing mature fixed-ten stocks in structural split')
        return start, part

    cal_start, calibration = window_before(pos, cfg.calibration_days)
    _, train = window_before(cal_start, cfg.training_days)
    return train, calibration


def _sample_weights(rows: pd.DataFrame, calendar: pd.DatetimeIndex, cfg: StructuralConfig) -> np.ndarray:
    if cfg.weighting == 'uniform':
        return np.ones(len(rows), dtype=float)
    uniq = uniqueness(rows[['date', 'target_date']].copy(), calendar)
    decay = _time_decay_weights(rows['date'], half_life_days=378.0)
    w = uniq * decay
    return w / np.mean(w)


def _raw_moments(fit: _HorizonFit, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return predicted (mean_return, std_return) for each row."""
    h = fit.horizon
    sigma0 = horizon_vol_scale(rows, h)
    if fit.config.structure == 'decoupled':
        beta_col = 'f_beta_overnight' if h == 1 else 'f_beta_shrunk'
        beta_m = rows.get(beta_col, pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
        beta_s = rows.get('f_beta_sector', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)

        if fit.mkt_scaler is not None and fit.mkt_model is not None:
            xm = fit.mkt_scaler.transform(rows)
            mu_m = fit.mkt_model.predict(xm) * fit.mkt_target_scale
            mu_s = (fit.sec_model.predict(xm) * fit.sec_target_scale) if fit.sec_model is not None else np.zeros(len(rows))
        else:
            mu_m = np.zeros(len(rows))
            mu_s = np.zeros(len(rows))

        mkt_vol_now = rows.get('f_market_vol_20', pd.Series(fit.mkt_vol_med, index=rows.index)).fillna(fit.mkt_vol_med).to_numpy(dtype=float)
        vol_ratio = np.clip(mkt_vol_now / max(fit.mkt_vol_med, 1e-4), 0.55, 2.2)
        sig_m = fit.mkt_sigma * vol_ratio
        sig_s = fit.sec_sigma * vol_ratio

        if fit.stock_scaler is not None and fit.stock_model is not None:
            xs = fit.stock_scaler.transform(rows)
            mu_z = fit.stock_model.predict(xs)
            if fit.stock_scale_model is not None:
                log_v = np.clip(fit.stock_scale_model.predict(xs), -1.4, 1.4)
                sig_z = fit.stock_sigma * np.exp(0.5 * log_v)
            else:
                sig_z = np.full(len(rows), fit.stock_sigma)
        else:
            mu_z = np.zeros(len(rows))
            sig_z = np.full(len(rows), fit.stock_sigma)

        mu = beta_m * mu_m + beta_s * mu_s + sigma0 * mu_z + fit.mu_shift * sigma0
        sig_e = sigma0 * sig_z
        sig = np.sqrt((beta_m * sig_m) ** 2 + (beta_s * sig_s) ** 2 + sig_e ** 2)
        return mu, np.maximum(sig, 1e-4)

    # Pooled structure
    if fit.stock_scaler is None or fit.stock_model is None:
        return np.zeros(len(rows)), sigma0
    xs = fit.stock_scaler.transform(rows)
    mu_z = fit.stock_model.predict(xs)
    if fit.stock_scale_model is not None:
        sig_z = fit.stock_sigma * np.exp(0.5 * np.clip(fit.stock_scale_model.predict(xs), -1.4, 1.4))
    else:
        sig_z = np.full(len(rows), fit.stock_sigma)
    return sigma0 * (mu_z + fit.mu_shift), np.maximum(sigma0 * sig_z, 1e-4)


def _student_t_up_prob(
    mu: np.ndarray,
    sig: np.ndarray,
    hurdle: np.ndarray,
    scale_mult: float,
    nu: float,
    skew_xi: float = 1.0,
) -> np.ndarray:
    """Upper-tail exceedance probability under symmetric or Fernández-Steel skewed Student-t."""
    s = np.maximum(sig * scale_mult, 1e-5)
    diff = hurdle - mu
    if abs(skew_xi - 1.0) < 1e-6:
        z = diff / s
        cdf = ndtr(z) if nu >= 80.0 else stdtr(nu, z)
    else:
        xi2 = skew_xi * skew_xi
        z_neg = (skew_xi * diff) / s
        z_pos = diff / (skew_xi * s)
        f_neg = ndtr(z_neg) if nu >= 80.0 else stdtr(nu, z_neg)
        f_pos = ndtr(z_pos) if nu >= 80.0 else stdtr(nu, z_pos)
        cdf = np.where(
            diff < 0.0,
            (2.0 / (1.0 + xi2)) * f_neg,
            (1.0 / (1.0 + xi2)) + (2.0 * xi2 / (1.0 + xi2)) * (f_pos - 0.5),
        )
    return np.clip(1.0 - cdf, 1e-6, 1.0 - 1e-6)


def _fit_one_horizon(
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    horizon: int,
    cfg: StructuralConfig,
    cash_map: dict | None = None,
) -> _HorizonFit:
    cash_map = cash_map or {}
    y_train = train['actual_return'].gt(0.0).to_numpy(dtype=float)
    sw = _sample_weights(train, calendar, cfg)
    prior = float((np.dot(sw, y_train) + 1.0) / (sw.sum() + 2.0))
    fit = _HorizonFit(horizon=horizon, config=cfg, prior=prior)

    # Economic return adds any known cash dividend back to raw return
    def econ_ret(df):
        if not cash_map:
            return df['actual_return'].to_numpy(dtype=float), np.zeros(len(df), dtype=float)
        c = np.array([cash_map.get((d, t, horizon), 0.0) for d, t in zip(df['date'], df['ticker'], strict=True)], dtype=float)
        return df['actual_return'].to_numpy(dtype=float) + c, c

    r_tr, c_tr = econ_ret(train)
    r_cal, c_cal = econ_ret(calibration)
    y_cal = calibration['actual_return'].gt(0.0).to_numpy(dtype=float)
    tick_cal = calibration['f_tick_pct'].fillna(0.002).to_numpy(dtype=float)

    # Binary logistic control arm
    if cfg.formulation == 'binary_logistic':
        cols = POOLED_COLS + (EVENING_MARKET_COLS if cfg.use_evening else ()) + (cfg.extra_cols if cfg.use_extra_market else ())
        elig = _eligible_cols(train, cols, cfg.min_feature_days)
        if elig and len(np.unique(y_train)) == 2:
            scaler = _Scaler.fit(train, elig)
            c_reg = 0.1 / math.sqrt(horizon)
            clf = LogisticRegression(C=c_reg, max_iter=400, random_state=SEED).fit(scaler.transform(train), y_train, sample_weight=sw)
            fit.stock_scaler = scaler
            fit.stock_model = clf
        p_cal = _raw_probability(fit, calibration, c_cal)
        _calibrate_fit(fit, p_cal, y_cal)
        return fit

    # Layer 1 + Layer 2 distributional regression
    neff_scale = float(horizon)
    if cfg.structure == 'decoupled':
        mkt_candidates = MARKET_BASE_COLS + (EVENING_MARKET_COLS if cfg.use_evening else ()) + (cfg.extra_cols if cfg.use_extra_market else ())
        mkt_cols = _eligible_cols(train, mkt_candidates, cfg.min_feature_days)
        # Aggregate strictly to ONE ROW PER TRADING DAY on Fixed-10!
        day_df = train.drop_duplicates('date').sort_values('date').copy()
        mkt_targets = train.assign(_r=r_tr).groupby('date')['_r'].mean().reindex(day_df['date']).to_numpy(dtype=float)
        tech_t = train.loc[train['ticker'].isin(FIXED_TECH)].assign(_r=r_tr[train['ticker'].isin(FIXED_TECH)]).groupby('date')['_r'].mean()
        fin_t = train.loc[train['ticker'].isin(FIXED_FIN)].assign(_r=r_tr[train['ticker'].isin(FIXED_FIN)]).groupby('date')['_r'].mean()
        sec_targets = (tech_t - fin_t).reindex(day_df['date']).fillna(0.0).to_numpy(dtype=float)
        day_w = _sample_weights(day_df, calendar, cfg)

        mkt_vol_med = float(np.nanmedian(day_df['f_market_vol_20'].to_numpy(dtype=float)))
        fit.mkt_vol_med = mkt_vol_med if np.isfinite(mkt_vol_med) and mkt_vol_med > 1e-4 else 0.01

        if mkt_cols:
            m_scaler = _Scaler.fit(day_df, mkt_cols)
            xm = m_scaler.transform(day_df)
            # Heavy shrinkage proportional to horizon (Boudoukh-Israel-Richardson / Kelly-Malamud-Zhou)
            alpha_m = max(15.0, 25.0 * neff_scale * max(1.0, len(mkt_cols) / 6.0))
            m_scale = max(float(np.sqrt(np.average(mkt_targets ** 2, weights=day_w))), 0.002)
            s_scale = max(float(np.sqrt(np.average(sec_targets ** 2, weights=day_w))), 0.001)
            fit.mkt_target_scale = m_scale
            fit.sec_target_scale = s_scale
            m_learner = 'ridge' if cfg.learner in {'mlp_ensemble', 'hgb_shallow'} else cfg.learner
            mkt_model = _fit_regressor(xm, np.clip(mkt_targets / m_scale, -5.0, 5.0), day_w, m_learner, alpha_m)
            sec_model = Ridge(alpha=alpha_m * 1.5).fit(xm, np.clip(sec_targets / s_scale, -5.0, 5.0), sample_weight=day_w)
            fit.mkt_scaler = m_scaler
            fit.mkt_model = mkt_model
            fit.sec_model = sec_model
            res_m = mkt_targets - mkt_model.predict(xm) * m_scale
            res_s = sec_targets - sec_model.predict(xm) * s_scale
            fit.mkt_sigma = max(float(np.sqrt(np.average(res_m ** 2, weights=day_w))), 0.002 * math.sqrt(horizon))
            fit.sec_sigma = max(float(np.sqrt(np.average(res_s ** 2, weights=day_w))), 0.001 * math.sqrt(horizon))

        # Construct pure cross-sectional residual target for Layer 2
        day_m_map = pd.Series(mkt_targets, index=day_df['date'])
        day_s_map = pd.Series(sec_targets, index=day_df['date'])
        beta_col = 'f_beta_overnight' if horizon == 1 else 'f_beta_shrunk'
        bm = train[beta_col].fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
        bs = train['f_beta_sector'].fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)
        resid_target = r_tr - bm * train['date'].map(day_m_map).to_numpy(dtype=float) - bs * train['date'].map(day_s_map).to_numpy(dtype=float)
        sigma0_tr = horizon_vol_scale(train, horizon)
        z_target = np.clip(resid_target / sigma0_tr, -6.0, 6.0)
        stock_cols = _eligible_cols(train, STOCK_CROSS_SECTIONAL_COLS, cfg.min_feature_days)
    else:
        sigma0_tr = horizon_vol_scale(train, horizon)
        z_target = np.clip(r_tr / sigma0_tr, -6.0, 6.0)
        cols = POOLED_COLS + (EVENING_MARKET_COLS if cfg.use_evening else ()) + (cfg.extra_cols if cfg.use_extra_market else ())
        stock_cols = _eligible_cols(train, cols, cfg.min_feature_days)

    if stock_cols:
        s_scaler = _Scaler.fit(train, stock_cols)
        xs = s_scaler.transform(train)
        alpha_s = max(25.0, 40.0 * math.sqrt(neff_scale))
        if cfg.formulation == 'quantile_crps':
            qs = np.array([0.08, 0.20, 0.35, 0.50, 0.65, 0.80, 0.92])
            q_models = [
                QuantileRegressor(quantile=float(q), alpha=max(0.015, 0.025 * math.sqrt(neff_scale)), solver='highs').fit(
                    xs, z_target, sample_weight=sw
                )
                for q in qs
            ]
            fit.stock_scaler = s_scaler
            fit.quantiles = qs
            fit.quantile_models = q_models
            fit.stock_model = q_models[3]
            res_z = z_target - fit.stock_model.predict(xs)
            fit.stock_sigma = max(float(np.sqrt(np.average(res_z ** 2, weights=sw))), 0.25)
        else:
            if cfg.weighting == 'group_dro':
                s_model, dro_w = _group_dro_fit(xs, z_target, sw, _fixed_ten_groups(train), cfg.learner, alpha_s)
                fit.dro_weights = dro_w
            else:
                s_model = _fit_regressor(xs, z_target, sw, cfg.learner, alpha_s)
            fit.stock_scaler = s_scaler
            fit.stock_model = s_model
            res_z = z_target - s_model.predict(xs)
            base_sig = max(float(np.sqrt(np.average(res_z ** 2, weights=sw))), 0.25)
            fit.stock_sigma = base_sig
            # Heteroskedastic residual log-variance model (heavily shrunk)
            log_r2 = np.log(np.maximum(res_z ** 2, (0.15 * base_sig) ** 2)) - math.log(base_sig ** 2)
            fit.stock_scale_model = Ridge(alpha=alpha_s * 6.0).fit(xs, np.clip(log_r2, -3.0, 3.0), sample_weight=sw)

    # Fit hurdle & Student-t shape parameters strictly on Fixed-10 calibration block!
    mu_cal, sig_cal = _raw_moments(fit, calibration)
    sigma0_cal = horizon_vol_scale(calibration, horizon)
    if cfg.formulation == 'ordered_three_class':
        is_up = calibration['actual_return'].gt(0.0).to_numpy()
        is_dn = calibration['actual_return'].lt(0.0).to_numpy()
        is_tie = ~(is_up | is_dn)
        best = (np.inf, 0.5, 0.5, 1.0, 7.0, 0.0)
        for nu in (5.0, 10.0, 100.0):
            def obj_ord(params):
                g_up, g_dn, log_s, m_sh = params
                s_eff = sig_cal * math.exp(log_s)
                mu_eff = mu_cal + m_sh * sigma0_cal
                h_u = c_cal + (g_up * tick_cal if cfg.use_tick_hurdle else 0.0)
                h_d = c_cal - (g_dn * tick_cal if cfg.use_tick_hurdle else 0.0)
                cdf_u = ndtr((h_u - mu_eff) / s_eff) if nu >= 80.0 else stdtr(nu, (h_u - mu_eff) / s_eff)
                cdf_d = ndtr((h_d - mu_eff) / s_eff) if nu >= 80.0 else stdtr(nu, (h_d - mu_eff) / s_eff)
                p_up = np.clip(1.0 - cdf_u, 1e-6, 1.0 - 1e-6)
                p_dn = np.clip(cdf_d, 1e-6, 1.0 - 1e-6)
                p_ti = np.clip(cdf_u - cdf_d, 1e-6, 1.0 - 1e-6)
                nll = -np.mean(
                    np.where(is_up, np.log(p_up), np.where(is_dn, np.log(p_dn), np.log(p_ti)))
                )
                reg = 0.02 * ((g_up - 0.5) ** 2 + (g_dn - 0.5) ** 2) + 0.04 * (log_s ** 2) + 0.08 * (m_sh ** 2)
                return float(nll + reg)

            m_bounds = (-0.5, 0.5) if cfg.fit_mu_shift else (0.0, 0.0)
            bounds = [(0.05, 1.25), (0.05, 1.25), (-0.7, 0.9), m_bounds] if cfg.use_tick_hurdle else [(0.0, 0.0), (0.0, 0.0), (-0.7, 0.9), m_bounds]
            res = minimize(obj_ord, [0.5 if cfg.use_tick_hurdle else 0.0, 0.5 if cfg.use_tick_hurdle else 0.0, 0.0, 0.0], method='L-BFGS-B', bounds=bounds)
            if res.fun < best[0]:
                best = (float(res.fun), float(res.x[0]), float(res.x[1]), float(math.exp(res.x[2])), nu, float(res.x[3]))
        _, fit.gamma_up, fit.gamma_dn, fit.scale_mult, fit.nu, fit.mu_shift = best
    elif cfg.formulation == 'student_t_hurdle':
        best = (np.inf, 0.5, 1.0, 7.0, 0.0)
        for nu in (4.0, 8.0, 100.0):
            def obj_st(params):
                g_up, log_s, m_sh = params
                h_tot = c_cal + (g_up * tick_cal if cfg.use_tick_hurdle else 0.0)
                p = _student_t_up_prob(mu_cal + m_sh * sigma0_cal, sig_cal, h_tot, math.exp(log_s), nu)
                brier = float(np.mean((p - y_cal) ** 2))
                ll = float(-np.mean(y_cal * np.log(p) + (1.0 - y_cal) * np.log1p(-p)))
                reg = 0.005 * ((g_up - 0.5) ** 2) + 0.015 * (log_s ** 2) + 0.04 * (m_sh ** 2)
                return brier + 0.15 * ll + reg

            m_bounds = (-0.5, 0.5) if cfg.fit_mu_shift else (0.0, 0.0)
            bounds = [(0.0, 1.25), (-0.7, 0.9), m_bounds] if cfg.use_tick_hurdle else [(0.0, 0.0), (-0.7, 0.9), m_bounds]
            init = [0.5 if cfg.use_tick_hurdle else 0.0, 0.0, 0.0]
            res = minimize(obj_st, init, method='L-BFGS-B', bounds=bounds)
            if res.fun < best[0]:
                best = (float(res.fun), float(res.x[0]), float(math.exp(res.x[1])), nu, float(res.x[2]))
        _, fit.gamma_up, fit.scale_mult, fit.nu, fit.mu_shift = best
    elif cfg.formulation == 'skew_student_t_hurdle':
        best = (np.inf, 0.5, 1.0, 7.0, 1.0, 0.0)
        for nu in (4.0, 8.0, 100.0):
            def obj_skew(params):
                g_up, log_s, log_xi, m_sh = params
                h_tot = c_cal + (g_up * tick_cal if cfg.use_tick_hurdle else 0.0)
                p = _student_t_up_prob(mu_cal + m_sh * sigma0_cal, sig_cal, h_tot, math.exp(log_s), nu, math.exp(log_xi))
                brier = float(np.mean((p - y_cal) ** 2))
                ll = float(-np.mean(y_cal * np.log(p) + (1.0 - y_cal) * np.log1p(-p)))
                reg = 0.005 * ((g_up - 0.5) ** 2) + 0.015 * (log_s ** 2) + 0.025 * (log_xi ** 2) + 0.04 * (m_sh ** 2)
                return brier + 0.15 * ll + reg

            m_bounds = (-0.5, 0.5) if cfg.fit_mu_shift else (0.0, 0.0)
            bounds = [(0.0, 1.25), (-0.7, 0.9), (-0.5, 0.5), m_bounds] if cfg.use_tick_hurdle else [(0.0, 0.0), (-0.7, 0.9), (-0.5, 0.5), m_bounds]
            init = [0.5 if cfg.use_tick_hurdle else 0.0, 0.0, 0.0, 0.0]
            res = minimize(obj_skew, init, method='L-BFGS-B', bounds=bounds)
            if res.fun < best[0]:
                best = (float(res.fun), float(res.x[0]), float(math.exp(res.x[1])), nu, float(math.exp(res.x[2])), float(res.x[3]))
        _, fit.gamma_up, fit.scale_mult, fit.nu, fit.skew_xi, fit.mu_shift = best
    elif cfg.formulation == 'quantile_crps':
        fit.gamma_up = 0.5 if cfg.use_tick_hurdle else 0.0

    p_cal = _raw_probability(fit, calibration, c_cal)
    if cfg.formulation in {'student_t_hurdle', 'ordered_three_class', 'skew_student_t_hurdle'}:
        fit.climatology_mu = float(np.average(r_tr, weights=sw))
        _calibrate_distributional(fit, calibration, c_cal, y_cal)
    else:
        _calibrate_fit(fit, p_cal, y_cal)
    return fit


def _raw_probability(fit: _HorizonFit, rows: pd.DataFrame, cash_arr: np.ndarray) -> np.ndarray:
    if fit.config.formulation == 'binary_logistic':
        if fit.stock_scaler is None or fit.stock_model is None:
            return np.full(len(rows), fit.prior, dtype=float)
        avail = rows.reindex(columns=fit.stock_scaler.columns).notna().any(axis=1).to_numpy()
        p = fit.stock_model.predict_proba(fit.stock_scaler.transform(rows))[:, 1]
        return np.clip(np.where(avail, p, fit.prior), 1e-6, 1.0 - 1e-6)

    tick = rows.get('f_tick_pct', pd.Series(0.002, index=rows.index)).fillna(0.002).to_numpy(dtype=float)
    hurdle = cash_arr + (fit.gamma_up * tick if fit.config.use_tick_hurdle else 0.0)

    if fit.config.formulation == 'quantile_crps' and fit.quantile_models and fit.stock_scaler is not None:
        sigma0 = horizon_vol_scale(rows, fit.horizon)
        xs = fit.stock_scaler.transform(rows)
        q_z = np.sort(np.column_stack([m.predict(xs) for m in fit.quantile_models]), axis=1)
        if fit.config.structure == 'decoupled' and fit.mkt_scaler is not None and fit.mkt_model is not None:
            beta_col = 'f_beta_overnight' if fit.horizon == 1 else 'f_beta_shrunk'
            bm = rows.get(beta_col, pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
            bs = rows.get('f_beta_sector', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)
            xm = fit.mkt_scaler.transform(rows)
            shift = bm * (fit.mkt_model.predict(xm) * fit.mkt_target_scale) + bs * (fit.sec_model.predict(xm) * fit.sec_target_scale)
            # Combine market std with quantile spread cleanly
            q_ret = shift[:, None] + q_z * sigma0[:, None]
        else:
            q_ret = q_z * sigma0[:, None]
        probs = np.array([1.0 - np.interp(h_i, q_i, fit.quantiles, left=0.02, right=0.98) for h_i, q_i in zip(hurdle, q_ret, strict=True)])
        return np.clip(probs, 1e-6, 1.0 - 1e-6)

    mu, sig = _raw_moments(fit, rows)
    return _student_t_up_prob(mu, sig, hurdle, fit.scale_mult, fit.nu, fit.skew_xi)


def _calibrated_dist_prob(fit: _HorizonFit, rows: pd.DataFrame, cash_arr: np.ndarray, mu_override: np.ndarray | None = None) -> np.ndarray:
    """Apply return-space S2S climatology blending BEFORE integrating the undiluted physical hurdle."""
    mu_raw, sig = _raw_moments(fit, rows)
    mu = mu_raw if mu_override is None else mu_override
    if fit.config.calibration != 'raw_half':
        mu = (1.0 - fit.climatology_w) * mu + fit.climatology_w * fit.climatology_mu
    tick = rows.get('f_tick_pct', pd.Series(0.002, index=rows.index)).fillna(0.002).to_numpy(dtype=float)
    hurdle = cash_arr + (fit.gamma_up * tick if fit.config.use_tick_hurdle else 0.0)
    p = _student_t_up_prob(mu, sig, hurdle, fit.scale_mult * fit.temperature, fit.nu, fit.skew_xi)
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def _calibrate_distributional(fit: _HorizonFit, calibration: pd.DataFrame, c_cal: np.ndarray, y_cal: np.ndarray):
    """Calibrate distributional return-space climatology blend and scale without diluting physical hurdles."""
    mode = fit.config.calibration
    p0 = _calibrated_dist_prob(fit, calibration, c_cal)
    fit.cal_brier = float(np.mean((p0 - y_cal) ** 2))
    fit.cal_log_loss = float(-np.mean(y_cal * np.log(p0) + (1.0 - y_cal) * np.log1p(-p0)))
    if mode == 'raw_half' or len(np.unique(y_cal)) < 2:
        fit.temperature = 1.0
        fit.climatology_w = 0.0
        fit.threshold = 0.5
        return

    mu_raw, sig = _raw_moments(fit, calibration)
    tick = calibration.get('f_tick_pct', pd.Series(0.002, index=calibration.index)).fillna(0.002).to_numpy(dtype=float)
    hurdle = c_cal + (fit.gamma_up * tick if fit.config.use_tick_hurdle else 0.0)
    best = (np.inf, 0.0, 1.0)
    for w in (0.0, 0.20, 0.40, 0.60, 0.80):
        mu_w = (1.0 - w) * mu_raw + w * fit.climatology_mu
        def obj_s(log_t):
            p = _student_t_up_prob(mu_w, sig, hurdle, fit.scale_mult * math.exp(log_t), fit.nu, fit.skew_xi)
            return float(np.mean((p - y_cal) ** 2)) + 0.005 * (log_t ** 2)
        res = minimize_scalar(obj_s, bounds=(-0.45, 0.65), method='bounded')
        score = float(res.fun) + 0.0002 * w
        if score < best[0]:
            best = (score, float(w), float(math.exp(res.x)))
    fit.climatology_w = best[1]
    fit.temperature = best[2]
    p_cal = _calibrated_dist_prob(fit, calibration, c_cal)
    fit.cal_brier = float(np.mean((p_cal - y_cal) ** 2))
    fit.cal_log_loss = float(-np.mean(y_cal * np.log(p_cal) + (1.0 - y_cal) * np.log1p(-p_cal)))

    if mode == 'causal_prior_shift':
        fit.prior_shift_kappa = 0.35
        fit.threshold = 0.5
    elif mode == 'bounded_adaptive':
        fit.prior_shift_kappa = 0.25
        cands = np.linspace(0.45, 0.55, 21)
        def bal(th):
            v = p_cal >= th
            r1 = float(v[y_cal == 1].mean())
            r0 = float((~v[y_cal == 0]).mean())
            return (0.5 * (r1 + r0), min(r1, r0), -abs(th - 0.5))
        fit.threshold = float(max(cands, key=bal))
    else:
        fit.threshold = 0.5


def _calibrate_fit(fit: _HorizonFit, p_cal: np.ndarray, y_cal: np.ndarray):
    p = np.clip(p_cal, 1e-6, 1.0 - 1e-6)
    fit.cal_brier = float(np.mean((p - y_cal) ** 2))
    fit.cal_log_loss = float(-np.mean(y_cal * np.log(p) + (1.0 - y_cal) * np.log1p(-p)))
    mode = fit.config.calibration
    if mode == 'raw_half' or len(np.unique(y_cal)) < 2 or np.ptp(p) < 1e-8:
        fit.temperature = 1.0
        fit.climatology_w = 0.0
        fit.threshold = 0.5
        return

    odds = logit(p)
    # Fit temperature scaling on calibration block
    def temp_obj(log_t):
        z = odds / math.exp(log_t)
        return float(np.mean(np.logaddexp(0.0, z) - y_cal * z) + 0.02 * (log_t ** 2))

    fit.temperature = float(math.exp(minimize_scalar(temp_obj, bounds=(-0.8, 1.6), method='bounded').x))
    p_temp = expit(odds / fit.temperature)

    # S2S bounded climatology blend (capped at 0.75 so cross-sectional ordering is NEVER wiped out!)
    cal_prior = float(np.mean(y_cal))
    anchor_prior = 0.5 * fit.prior + 0.5 * cal_prior
    best_w = min(
        (0.0, 0.15, 0.30, 0.50, 0.70),
        key=lambda w: float(np.mean(((1.0 - w) * p_temp + w * anchor_prior - y_cal) ** 2)) + 0.0005 * w,
    )
    fit.climatology_w = float(best_w)
    p_blend = (1.0 - fit.climatology_w) * p_temp + fit.climatology_w * anchor_prior
    fit.cal_brier = float(np.mean((p_blend - y_cal) ** 2))
    fit.cal_log_loss = float(-np.mean(y_cal * np.log(np.clip(p_blend, 1e-6, 1.0 - 1e-6)) + (1.0 - y_cal) * np.log1p(-np.clip(p_blend, 1e-6, 1.0 - 1e-6))))

    if mode == 'causal_prior_shift':
        fit.prior_shift_kappa = 0.35
        fit.threshold = 0.5
    elif mode == 'bounded_adaptive':
        fit.prior_shift_kappa = 0.25
        # Bounded cutoff strictly inside [0.45, 0.55] maximizing balanced accuracy on Fixed-10 calibration
        cands = np.linspace(0.45, 0.55, 21)
        def bal(th):
            v = p_blend >= th
            r1 = float(v[y_cal == 1].mean())
            r0 = float((~v[y_cal == 0]).mean())
            return (0.5 * (r1 + r0), min(r1, r0), -abs(th - 0.5))
        fit.threshold = float(max(cands, key=bal))
    else:
        fit.threshold = 0.5


def _fit_incremental_leg(train_df: pd.DataFrame, calendar: pd.DatetimeIndex, start_h: int, end_h: int, cfg: StructuralConfig):
    """Fit a heavily regularized predictor for marginal open-to-open leg O_{T+end}/O_{T+start} - 1."""
    span = end_h - start_h
    r_start = train_df[f'return_{start_h}'].to_numpy(dtype=float)
    r_end = train_df[f'return_{end_h}'].to_numpy(dtype=float)
    valid = np.isfinite(r_start) & np.isfinite(r_end) & (1.0 + r_start > 1e-4)
    sub = train_df.loc[valid].copy()
    if len(sub) < 100:
        return None
    leg_ret = (1.0 + r_end[valid]) / (1.0 + r_start[valid]) - 1.0
    sigma_leg = horizon_vol_scale(sub, span)
    z = np.clip(leg_ret / sigma_leg, -6.0, 6.0)
    cols = _eligible_cols(sub, STOCK_CROSS_SECTIONAL_COLS, cfg.min_feature_days)
    if not cols:
        return None
    scaler = _Scaler.fit(sub, cols)
    w = np.ones(len(sub), dtype=float)
    if cfg.weighting != 'uniform':
        w = _time_decay_weights(sub['date'], half_life_days=378.0)
    model = Ridge(alpha=max(80.0, 60.0 * span)).fit(scaler.transform(sub), z, sample_weight=w)
    return dict(scaler=scaler, model=model, span=span, mean_z=float(np.average(z, weights=w)))


@threadpool_limits.wrap(limits=1)
def fit_structural_suite(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    test_start: pd.Timestamp,
    cfg: StructuralConfig,
    *,
    cash_yields: dict | None = None,
) -> StructuralSuite:
    """Fit all four horizons strictly on mature Fixed-10 splits prior to test_start."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    horizons_fit = {}
    cal_blocks = {}
    for h in HORIZONS:
        train, calibration = _split_fixed_ten(frame, cal, test_start, h, cfg)
        horizons_fit[h] = _fit_one_horizon(train, calibration, cal, h, cfg, cash_map=cash_yields)
        cal_blocks[h] = (train, calibration)

    leg_models = {}
    if cfg.reconciliation == 'path_reconciled' and cfg.formulation != 'binary_logistic':
        # Fit marginal legs on the T+30 common mature training window so all legs exist
        train30, cal30 = cal_blocks[30]
        for a, b in ((1, 5), (5, 10), (10, 30)):
            leg = _fit_incremental_leg(train30, cal, a, b, cfg)
            if leg is not None:
                leg_models[(a, b)] = leg
        # Choose MinT-like reconciliation weight omega_h on each horizon's Fixed-10 calibration block
        for h in (5, 10, 30):
            fit_h = horizons_fit[h]
            _, cal_h = cal_blocks[h]
            y_cal = cal_h['actual_return'].gt(0.0).to_numpy(dtype=float)
            c_cal = np.array([(cash_yields or {}).get((d, t, h), 0.0) for d, t in zip(cal_h['date'], cal_h['ticker'], strict=True)], dtype=float)
            tick_cal = cal_h['f_tick_pct'].fillna(0.002).to_numpy(dtype=float)
            hurdle = c_cal + (fit_h.gamma_up * tick_cal if cfg.use_tick_hurdle else 0.0)
            mu_dir, sig_dir = _raw_moments(fit_h, cal_h)
            mu_path = _path_expected_return(horizons_fit[1], leg_models, cal_h, h)
            best_w, best_loss = 0.0, np.inf
            for w in (0.0, 0.25, 0.50, 0.75, 1.0):
                mu_rec = (1.0 - w) * mu_dir + w * mu_path
                p = _student_t_up_prob(mu_rec, sig_dir, hurdle, fit_h.scale_mult, fit_h.nu, fit_h.skew_xi)
                loss = float(np.mean((p - y_cal) ** 2))
                if loss < best_loss:
                    best_loss, best_w = loss, w
            fit_h.leg_mu_weight = best_w

    # Keep ONLY Fixed-10 mature history for causal prior-shift tracking during prediction
    keep_cols = ['date', 'ticker', *(f'return_{h}' for h in HORIZONS), *(f'target_date_{h}' for h in HORIZONS), *(f'label_available_at_{h}' for h in HORIZONS)]
    fixed_hist = frame.loc[frame['ticker'].isin(TRAINING_TICKERS), [c for c in keep_cols if c in frame.columns]].copy()
    return StructuralSuite(config=cfg, horizons=horizons_fit, leg_models=leg_models, fixed_ten_history=fixed_hist, calendar=cal)


def _path_expected_return(fit_h1: _HorizonFit, leg_models: dict, rows: pd.DataFrame, target_h: int) -> np.ndarray:
    mu1, _ = _raw_moments(fit_h1, rows)
    total = mu1.copy()
    legs = [(1, 5)] if target_h == 5 else [(1, 5), (5, 10)] if target_h == 10 else [(1, 5), (5, 10), (10, 30)]
    for pair in legs:
        leg = leg_models.get(pair)
        if leg is not None:
            z = leg['model'].predict(leg['scaler'].transform(rows))
            total = (1.0 + total) * (1.0 + z * horizon_vol_scale(rows, leg['span'])) - 1.0
    return total


def _causal_ewma_prior(history: pd.DataFrame, anchor_dates: pd.DatetimeIndex, horizon: int, fallback: float, half_life: float = 90.0) -> dict:
    """For each anchor date T, compute causal EWMA up-rate using ONLY Fixed-10 outcomes mature before T."""
    rcol = f'return_{horizon}'
    tcol = f'target_date_{horizon}'
    acol = f'label_available_at_{horizon}'
    if rcol not in history.columns or tcol not in history.columns or acol not in history.columns:
        return {d: fallback for d in anchor_dates}
    core = history[['date', 'ticker', rcol, tcol, acol]].rename(
        columns={rcol: 'actual_return', tcol: 'target_date', acol: 'label_available_at'}
    ).dropna(subset=['actual_return', 'target_date', 'label_available_at'])
    # Daily Fixed-10 average up-rate
    daily = core.groupby('date').agg(
        up=('actual_return', lambda s: float(s.gt(0.0).mean())),
        target_date=('target_date', 'max'),
        avail=('label_available_at', 'max'),
    ).reset_index().sort_values('date')
    daily['avail'] = pd.to_datetime(daily['avail'], utc=True)
    result = {}
    for d in anchor_dates:
        ts = pd.Timestamp(d)
        dec = decision_time(ts)
        eligible = daily.loc[daily['target_date'].lt(ts) & daily['avail'].lt(dec)]
        if len(eligible) < 20:
            result[ts] = fallback
            continue
        age = np.arange(len(eligible) - 1, -1, -1, dtype=float)
        w = np.power(0.5, age / half_life)
        # Shrink gently toward fallback with 15 pseudo-days
        eff_n = w.sum()
        result[ts] = float((np.dot(w, eligible['up'].to_numpy()) + 15.0 * fallback) / (eff_n + 15.0))
    return result


def predict_structural_suite(
    suite: StructuralSuite,
    rows: pd.DataFrame,
    *,
    cash_yields: dict | None = None,
) -> pd.DataFrame:
    """Predict all four horizons for arbitrary target stocks using the frozen Fixed-10 suite."""
    cash_map = cash_yields or {}
    outputs = []
    unique_dates = pd.DatetimeIndex(sorted(rows['date'].unique()))
    for h in HORIZONS:
        fit = suite.horizons[h]
        c_arr = np.array([cash_map.get((d, t, h), 0.0) for d, t in zip(rows['date'], rows['ticker'], strict=True)], dtype=float)
        if fit.config.formulation in {'student_t_hurdle', 'ordered_three_class', 'skew_student_t_hurdle'}:
            mu_use = None
            if suite.config.reconciliation == 'path_reconciled' and h > 1 and fit.leg_mu_weight > 0.0:
                mu_dir, _ = _raw_moments(fit, rows)
                mu_path = _path_expected_return(suite.horizons[1], suite.leg_models, rows, h)
                mu_use = (1.0 - fit.leg_mu_weight) * mu_dir + fit.leg_mu_weight * mu_path
            p_raw = _raw_probability(fit, rows, c_arr) if mu_use is None else _calibrated_dist_prob(fit, rows, c_arr, mu_override=mu_use)
            p_cal = _calibrated_dist_prob(fit, rows, c_arr, mu_override=mu_use)
        else:
            p_raw = _raw_probability(fit, rows, c_arr)
            if fit.config.calibration != 'raw_half':
                p_temp = expit(logit(np.clip(p_raw, 1e-6, 1.0 - 1e-6)) / fit.temperature)
                p_cal = (1.0 - fit.climatology_w) * p_temp + fit.climatology_w * fit.prior
            else:
                p_cal = p_raw

        # Optional causal prior-shift log-odds offset (Fixed-10 mature history only!)
        if fit.config.calibration in {'causal_prior_shift', 'bounded_adaptive'} and fit.prior_shift_kappa > 0.0:
            ewma_map = _causal_ewma_prior(suite.fixed_ten_history, unique_dates, h, fit.prior)
            live_prior = rows['date'].map(ewma_map).fillna(fit.prior).to_numpy(dtype=float)
            shift = fit.prior_shift_kappa * (
                logit(np.clip(live_prior, 0.05, 0.95)) - logit(np.clip(fit.prior, 0.05, 0.95))
            )
            p_final = expit(logit(np.clip(p_cal, 1e-6, 1.0 - 1e-6)) + shift)
        else:
            p_final = p_cal

        p_final = np.clip(np.where(np.isfinite(p_final), p_final, fit.prior), 1e-6, 1.0 - 1e-6)
        mu_diag, sig_diag = _raw_moments(fit, rows) if fit.config.formulation != 'binary_logistic' else (np.full(len(rows), np.nan), np.full(len(rows), np.nan))
        out = pd.DataFrame(
            dict(
                date=rows['date'].to_numpy(),
                ticker=rows['ticker'].to_numpy(),
                horizon=h,
                probability_up=p_final,
                raw_probability=np.clip(p_raw, 1e-6, 1.0 - 1e-6),
                expected_return=mu_diag,
                expected_sigma=sig_diag,
                threshold=float(fit.threshold),
            )
        )
        if f'return_{h}' in rows.columns:
            out['actual_return'] = rows[f'return_{h}'].to_numpy()
        if f'target_date_{h}' in rows.columns:
            out['target_date'] = rows[f'target_date_{h}'].to_numpy()
        outputs.append(out)
    return pd.concat(outputs, ignore_index=True)
