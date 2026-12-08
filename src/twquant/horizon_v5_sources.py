"""Strictly causal PIT feature builders for the three V5 Goal external data sources:
  X1: TAIFEX TXO Options (Put/Call Ratios, Black-76 ATM IV, 25-Delta & 10-Delta Skew,
      IV Term Structure Slope, Variance Risk Premium, OI Skew Center)
  X2: TWSE/FinMind SBL Securities Borrowing & Lending (strictly T-1 lagged!)
  X3: TWSE/FinMind Monthly Revenue Surprise (strict statutory PIT >= 11th of M+1!)

All market-wide aggregations are restricted strictly to TRAINING_TICKERS.
"""

from __future__ import annotations

import calendar as pycal
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .universe import TRAINING_TICKERS


TXO_MARKET_COLS = (
    'f_txo_pc_vol_ratio',
    'f_txo_pc_oi_ratio',
    'f_txo_pc_oi_chg5',
    'f_txo_pc_oi_z20',
    'f_txo_atm_iv',
    'f_txo_skew_25d',
    'f_txo_skew_10d',
    'f_txo_skew_z20',
    'f_txo_iv_term_slope',
    'f_txo_vrp',
    'f_txo_oi_skew_dist',
)

SBL_STOCK_COLS = (
    'f_sbl_dtc',
    'f_sbl_chg5',
    'f_sbl_chg20',
    'f_sbl_net_flow_5d',
    'f_sbl_quota_util',
)

SBL_MARKET_COLS = (
    'f_f10_sbl_chg5',
    'f_f10_sbl_chg20',
    'f_f10_sbl_net_flow_5d',
)

REV_STOCK_COLS = (
    'f_rev_yoy',
    'f_rev_mom',
    'f_rev_mom_surprise',
    'f_rev_yoy_accel',
    'f_rev_freshness',
    'f_rev_fresh_surprise',
)

REV_MARKET_COLS = (
    'f_f10_rev_yoy_mean',
    'f_f10_rev_accel_mean',
)


# ---------------------------------------------------------------------------
# X1: TAIFEX TXO Options Black-76 IV, 25-Delta Skew & Put/Call Ratios
# ---------------------------------------------------------------------------

def _third_wednesday(year: int, month: int) -> pd.Timestamp:
    """Return statutory TAIFEX monthly TXO expiration (3rd Wednesday of month)."""
    c = pycal.monthcalendar(year, month)
    weds = [week[pycal.WEDNESDAY] for week in c if week[pycal.WEDNESDAY] != 0]
    return pd.Timestamp(year=year, month=month, day=weds[2])


def _black76_iv_vectorized(
    prices: np.ndarray,
    fwd: float,
    strikes: np.ndarray,
    tau: float,
    is_call: np.ndarray,
    r: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized Black-76 implied volatility & delta solver via damped Newton-Raphson."""
    n = len(prices)
    if n == 0 or tau <= 1e-4 or fwd <= 0:
        return np.full(n, np.nan), np.full(n, np.nan)

    disc = math.exp(-r * tau)
    sqrt_t = math.sqrt(tau)
    intrinsic = disc * np.where(is_call, np.maximum(fwd - strikes, 0.0), np.maximum(strikes - fwd, 0.0))
    valid = np.isfinite(prices) & (prices > intrinsic + 0.25) & (strikes > 0.0)
    iv = np.full(n, np.nan, dtype=float)
    delta = np.full(n, np.nan, dtype=float)
    if not valid.any():
        return iv, delta

    p_v = prices[valid]
    k_v = strikes[valid]
    c_v = is_call[valid]
    log_fk = np.log(fwd / k_v)

    sig = np.full(len(p_v), 0.22, dtype=float)
    for _ in range(10):
        s_st = sig * sqrt_t
        d1 = (log_fk + 0.5 * sig * sig * tau) / s_st
        d2 = d1 - s_st
        n_d1 = ndtr(d1)
        n_d2 = ndtr(d2)
        model_p = disc * np.where(c_v, fwd * n_d1 - k_v * n_d2, k_v * (1.0 - n_d2) - fwd * (1.0 - n_d1))
        vega = disc * fwd * sqrt_t * (np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi))
        diff = model_p - p_v
        step = np.where(vega > 1e-4, diff / np.maximum(vega, 1e-4), 0.0)
        sig = np.clip(sig - np.clip(step, -0.25, 0.25), 0.03, 1.80)

    # Final residual accuracy check & delta computation
    s_st = sig * sqrt_t
    d1 = (log_fk + 0.5 * sig * sig * tau) / s_st
    d2 = d1 - s_st
    n_d1 = ndtr(d1)
    n_d2 = ndtr(d2)
    model_p = disc * np.where(c_v, fwd * n_d1 - k_v * n_d2, k_v * (1.0 - n_d2) - fwd * (1.0 - n_d1))
    converged = np.abs(model_p - p_v) <= np.maximum(3.0, 0.08 * p_v)
    d_out = disc * np.where(c_v, n_d1, n_d1 - 1.0)

    iv_v = np.where(converged, sig, np.nan)
    d_v = np.where(converged, d_out, np.nan)
    iv[valid] = iv_v
    delta[valid] = d_v
    return iv, delta


def _interp_iv_at_delta(deltas: np.ndarray, ivs: np.ndarray, target_delta: float) -> float:
    ok = np.isfinite(deltas) & np.isfinite(ivs)
    if ok.sum() < 2:
        return np.nan
    d = deltas[ok]
    v = ivs[ok]
    order = np.argsort(d)
    d, v = d[order], v[order]
    if target_delta < d[0] - 0.08 or target_delta > d[-1] + 0.08:
        return np.nan
    return float(np.interp(target_delta, d, v))


def build_txo_options_features(
    txo_chains: pd.DataFrame,
    tx_regular_close: pd.Series,
    calendar: pd.DatetimeIndex,
    f10_mkt_vol20: pd.Series | None = None,
) -> pd.DataFrame:
    """Build strictly causal daily TXO options P/C ratios, ATM IV, 25D/10D Skew & Term Slope.

    ``tx_regular_close`` is a date-indexed Series of same-day front-month TX regular close.
    """
    cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]')).sort_values()
    out = pd.DataFrame({'date': cal})
    if txo_chains is None or txo_chains.empty:
        for col in TXO_MARKET_COLS:
            out[col] = np.nan
        return out

    df = txo_chains.copy()
    df['date'] = pd.to_datetime(df['date']).astype('datetime64[ns]')
    df = df.loc[df['date'].isin(cal)].copy()
    if df.empty:
        for col in TXO_MARKET_COLS:
            out[col] = np.nan
        return out

    # Pre-compute expiry dates for 6-digit monthly expiries
    exp_str = df['expiry'].astype(str).str.strip()
    is_monthly = exp_str.str.fullmatch(r'[0-9]{6}', na=False)
    df['is_monthly'] = is_monthly
    uniq_m = exp_str.loc[is_monthly].unique()
    exp_date_map = {e: _third_wednesday(int(e[:4]), int(e[4:6])) for e in uniq_m}

    tx_rc = tx_regular_close.copy()
    tx_rc.index = pd.DatetimeIndex(pd.to_datetime(tx_rc.index).astype('datetime64[ns]'))
    fwd_map = tx_rc.reindex(cal).to_dict()
    records = []

    for dt, sub in df.groupby('date', sort=True):
        c_sub = sub.loc[sub['cp'].eq('C')]
        p_sub = sub.loc[sub['cp'].eq('P')]
        c_vol, p_vol = float(c_sub['volume'].sum()), float(p_sub['volume'].sum())
        c_oi, p_oi = float(c_sub['oi'].sum()), float(p_sub['oi'].sum())
        pc_vol = math.log((p_vol + 1.0) / (c_vol + 1.0)) if (c_vol + p_vol) > 0 else np.nan
        pc_oi = math.log((p_oi + 1.0) / (c_oi + 1.0)) if (c_oi + p_oi) > 0 else np.nan

        fwd = float(fwd_map.get(dt, np.nan))
        atm_iv = np.nan
        skew_25 = np.nan
        skew_10 = np.nan
        iv_slope = np.nan
        oi_skew = np.nan

        if np.isfinite(fwd) and fwd > 1000.0:
            # OI-weighted Put vs Call strike center (across all active contracts)
            if p_oi > 100 and c_oi > 100:
                p_center = float(np.average(p_sub['strike'], weights=p_sub['oi']))
                c_center = float(np.average(c_sub['strike'], weights=c_sub['oi']))
                oi_skew = float(np.clip((p_center - c_center) / fwd, -0.30, 0.30))

            # Select liquid monthly expiries with DTE >= 5 days
            m_sub = sub.loc[sub['is_monthly']].copy()
            if not m_sub.empty:
                m_exps = sorted(m_sub['expiry'].unique())
                valid_exps = []
                for e in m_exps:
                    ed = exp_date_map.get(e)
                    if ed is not None:
                        dte = (ed - dt).days
                        if 5 <= dte <= 95:
                            valid_exps.append((dte, e))
                valid_exps.sort()

                if valid_exps:
                    # Front monthly expiry (DTE in [5, 50])
                    dte1, exp1 = valid_exps[0]
                    e1 = m_sub.loc[m_sub['expiry'].eq(exp1) & ((m_sub['volume'] >= 5) | (m_sub['oi'] >= 30)) & m_sub['close'].gt(0)]
                    if len(e1) >= 6:
                        # Prefer OTM/ATM options: puts with K <= 1.03*F, calls with K >= 0.97*F
                        is_c = e1['cp'].eq('C').to_numpy()
                        k_arr = e1['strike'].to_numpy(dtype=float)
                        otm_mask = np.where(is_c, k_arr >= 0.97 * fwd, k_arr <= 1.03 * fwd)
                        e1_f = e1.loc[otm_mask]
                        if len(e1_f) >= 4:
                            iv1, d1 = _black76_iv_vectorized(
                                e1_f['close'].to_numpy(dtype=float),
                                fwd,
                                e1_f['strike'].to_numpy(dtype=float),
                                dte1 / 365.25,
                                e1_f['cp'].eq('C').to_numpy(),
                            )
                            c_mask = e1_f['cp'].eq('C').to_numpy()
                            p_mask = ~c_mask
                            iv_c50 = _interp_iv_at_delta(d1[c_mask], iv1[c_mask], 0.50)
                            iv_p50 = _interp_iv_at_delta(d1[p_mask], iv1[p_mask], -0.50)
                            if np.isfinite(iv_c50) and np.isfinite(iv_p50):
                                atm_iv = 0.5 * (iv_c50 + iv_p50)
                            elif np.isfinite(iv_c50):
                                atm_iv = iv_c50
                            elif np.isfinite(iv_p50):
                                atm_iv = iv_p50

                            iv_p25 = _interp_iv_at_delta(d1[p_mask], iv1[p_mask], -0.25)
                            iv_c25 = _interp_iv_at_delta(d1[c_mask], iv1[c_mask], 0.25)
                            if np.isfinite(iv_p25) and np.isfinite(iv_c25):
                                skew_25 = float(np.clip(iv_p25 - iv_c25, -0.35, 0.50))

                            iv_p10 = _interp_iv_at_delta(d1[p_mask], iv1[p_mask], -0.10)
                            iv_c10 = _interp_iv_at_delta(d1[c_mask], iv1[c_mask], 0.10)
                            if np.isfinite(iv_p10) and np.isfinite(iv_c10):
                                skew_10 = float(np.clip(iv_p10 - iv_c10, -0.50, 0.80))

                    # Second monthly expiry for IV term structure slope
                    if len(valid_exps) >= 2 and np.isfinite(atm_iv):
                        dte2, exp2 = valid_exps[1]
                        e2 = m_sub.loc[m_sub['expiry'].eq(exp2) & ((m_sub['volume'] >= 2) | (m_sub['oi'] >= 20)) & m_sub['close'].gt(0)]
                        if len(e2) >= 4:
                            iv2, d2 = _black76_iv_vectorized(
                                e2['close'].to_numpy(dtype=float),
                                fwd,
                                e2['strike'].to_numpy(dtype=float),
                                dte2 / 365.25,
                                e2['cp'].eq('C').to_numpy(),
                            )
                            c2 = e2['cp'].eq('C').to_numpy()
                            iv2_c = _interp_iv_at_delta(d2[c2], iv2[c2], 0.50)
                            iv2_p = _interp_iv_at_delta(d2[~c2], iv2[~c2], -0.50)
                            atm2 = 0.5 * (iv2_c + iv2_p) if (np.isfinite(iv2_c) and np.isfinite(iv2_p)) else (iv2_c if np.isfinite(iv2_c) else iv2_p)
                            if np.isfinite(atm2):
                                iv_slope = float(np.clip(atm2 - atm_iv, -0.30, 0.30))

        records.append(
            dict(
                date=dt,
                f_txo_pc_vol_ratio=pc_vol,
                f_txo_pc_oi_ratio=pc_oi,
                f_txo_atm_iv=atm_iv,
                f_txo_skew_25d=skew_25,
                f_txo_skew_10d=skew_10,
                f_txo_iv_term_slope=iv_slope,
                f_txo_oi_skew_dist=oi_skew,
            )
        )

    res = pd.DataFrame(records).set_index('date').reindex(cal)
    # Causal rolling diffs & Z-scores
    pc_oi_s = res['f_txo_pc_oi_ratio']
    res['f_txo_pc_oi_chg5'] = pc_oi_s.diff(5).clip(-1.0, 1.0)
    res['f_txo_pc_oi_z20'] = ((pc_oi_s - pc_oi_s.rolling(20, min_periods=10).mean()) / pc_oi_s.rolling(20, min_periods=10).std().clip(lower=0.03)).clip(-4.0, 4.0)

    sk_s = res['f_txo_skew_25d']
    res['f_txo_skew_z20'] = ((sk_s - sk_s.rolling(20, min_periods=10).mean()) / sk_s.rolling(20, min_periods=10).std().clip(lower=0.008)).clip(-4.0, 4.0)

    if f10_mkt_vol20 is not None:
        v20 = f10_mkt_vol20.copy()
        v20.index = pd.DatetimeIndex(pd.to_datetime(v20.index).astype('datetime64[ns]'))
        rv_ann = v20.reindex(cal) * math.sqrt(252.0)
        res['f_txo_vrp'] = (res['f_txo_atm_iv'] - rv_ann).clip(-0.40, 0.50)
    else:
        res['f_txo_vrp'] = np.nan

    res = res.rename_axis('date').reset_index()
    return res[['date', *TXO_MARKET_COLS]].replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# X2: SBL Securities Borrowing & Lending (STRICTLY T-1 LAGGED!)
# ---------------------------------------------------------------------------

def build_sbl_features(
    sbl_df: pd.DataFrame,
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly T-1 lagged SBL short-sale stock features and Fixed-10 market aggregates.

    TWSE publishes TWT93U after 20:00 (~20:30-21:00 TST), so every series is shifted
    strictly by 1 trading session (shift(1)).
    """
    cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]')).sort_values()
    tickers = sorted(prices['ticker'].unique())
    if sbl_df is None or sbl_df.empty:
        empty_m = pd.DataFrame({'date': cal, **{c: np.nan for c in SBL_MARKET_COLS}})
        empty_s = pd.DataFrame(columns=['date', 'ticker', *SBL_STOCK_COLS])
        return empty_m, empty_s

    p_vol = prices[['date', 'ticker', 'volume']].copy()
    p_vol['date'] = pd.to_datetime(p_vol['date']).astype('datetime64[ns]')
    p_vol = p_vol.drop_duplicates(['date', 'ticker'], keep='last')
    vol_m = p_vol.pivot(index='date', columns='ticker', values='volume').reindex(index=cal, columns=tickers)
    vol_ma20_l1 = vol_m.rolling(20, min_periods=10).mean().shift(1)
    denom = vol_ma20_l1.where(vol_ma20_l1 > 1e3)

    s = sbl_df.copy()
    s['date'] = pd.to_datetime(s['date']).astype('datetime64[ns]')
    s['ticker'] = s['stock_id'].astype(str).str.strip()
    s = s.loc[s['ticker'].isin(tickers)].drop_duplicates(['date', 'ticker'], keep='last')
    for col in ('SBLShortSalesCurrentDayBalance', 'SBLShortSalesShortSales', 'SBLShortSalesReturns', 'SBLShortSalesShortCovering', 'SBLShortSalesQuota'):
        s[col] = pd.to_numeric(s.get(col), errors='coerce')

    # Strictly shift(1) -> T-1 lagged!
    bal_l1 = s.pivot(index='date', columns='ticker', values='SBLShortSalesCurrentDayBalance').reindex(index=cal, columns=tickers).shift(1)
    sell_l1 = s.pivot(index='date', columns='ticker', values='SBLShortSalesShortSales').reindex(index=cal, columns=tickers).shift(1)
    ret_l1 = s.pivot(index='date', columns='ticker', values='SBLShortSalesReturns').reindex(index=cal, columns=tickers).shift(1)
    cov_l1 = s.pivot(index='date', columns='ticker', values='SBLShortSalesShortCovering').reindex(index=cal, columns=tickers).shift(1)
    quo_l1 = s.pivot(index='date', columns='ticker', values='SBLShortSalesQuota').reindex(index=cal, columns=tickers).shift(1)

    dtc = np.log1p((bal_l1 / (denom + 1e3)).clip(lower=0.0, upper=200.0))
    chg5 = ((bal_l1 - bal_l1.shift(5)) / (5.0 * denom + 1e4)).clip(-3.0, 3.0)
    chg20 = ((bal_l1 - bal_l1.shift(20)) / (20.0 * denom + 1e4)).clip(-3.0, 3.0)
    net_daily = sell_l1.fillna(0.0) - ret_l1.fillna(0.0) - cov_l1.fillna(0.0)
    net_daily = net_daily.where(sell_l1.notna() | ret_l1.notna())
    net_flow_5d = (net_daily.rolling(5, min_periods=3).sum() / (5.0 * denom + 1e4)).clip(-3.0, 3.0)
    quota_util = (sell_l1 / (quo_l1.abs() + 1e3)).clip(0.0, 1.5)

    # Strictly Fixed-10 market aggregates!
    f10 = [tk for tk in TRAINING_TICKERS if tk in chg5.columns]
    sbl_market = pd.DataFrame(
        dict(
            date=cal,
            f_f10_sbl_chg5=chg5[f10].mean(axis=1).to_numpy(dtype=float),
            f_f10_sbl_chg20=chg20[f10].mean(axis=1).to_numpy(dtype=float),
            f_f10_sbl_net_flow_5d=net_flow_5d[f10].mean(axis=1).to_numpy(dtype=float),
        )
    ).replace([np.inf, -np.inf], np.nan)

    parts = [
        pd.DataFrame(
            dict(
                date=cal,
                ticker=tk,
                f_sbl_dtc=dtc[tk].to_numpy(dtype=float),
                f_sbl_chg5=chg5[tk].to_numpy(dtype=float),
                f_sbl_chg20=chg20[tk].to_numpy(dtype=float),
                f_sbl_net_flow_5d=net_flow_5d[tk].to_numpy(dtype=float),
                f_sbl_quota_util=quota_util[tk].to_numpy(dtype=float),
            )
        )
        for tk in tickers
    ]
    sbl_stock = pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    return sbl_market, sbl_stock


# ---------------------------------------------------------------------------
# X3: Monthly Revenue Surprise (STRICT STATUTORY PIT >= 11th of Month M+1!)
# ---------------------------------------------------------------------------

def _statutory_rev_avail_date(year: int, month: int) -> pd.Timestamp:
    """Return strict statutory PIT date (11th of month M+1, after Taiwan's 10th deadline)."""
    if month == 12:
        return pd.Timestamp(year=year + 1, month=1, day=11)
    return pd.Timestamp(year=year, month=month + 1, day=11)


def build_monthly_revenue_features(
    rev_df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    tickers: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly statutory-PIT Monthly Revenue YoY, MoM seasonal surprise & acceleration."""
    cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]')).sort_values()
    if rev_df is None or rev_df.empty:
        empty_m = pd.DataFrame({'date': cal, **{c: np.nan for c in REV_MARKET_COLS}})
        empty_s = pd.DataFrame(columns=['date', 'ticker', *REV_STOCK_COLS])
        return empty_m, empty_s

    r = rev_df.copy()
    r['ticker'] = r['stock_id'].astype(str).str.strip()
    r['revenue_year'] = pd.to_numeric(r['revenue_year'], errors='coerce')
    r['revenue_month'] = pd.to_numeric(r['revenue_month'], errors='coerce')
    r['revenue'] = pd.to_numeric(r['revenue'], errors='coerce')
    r = r.loc[r['ticker'].isin(tickers) & r['revenue_year'].notna() & r['revenue_month'].between(1, 12) & r['revenue'].gt(0)].copy()
    r['revenue_year'] = r['revenue_year'].astype(int)
    r['revenue_month'] = r['revenue_month'].astype(int)
    r['ym_idx'] = r['revenue_year'] * 12 + r['revenue_month']
    r = r.sort_values(['ticker', 'ym_idx']).drop_duplicates(['ticker', 'ym_idx'], keep='last')

    stock_parts = []
    cal_df = pd.DataFrame({'date': cal})

    for tk in sorted(tickers):
        sub = r.loc[r['ticker'].eq(tk)].sort_values('ym_idx').copy()
        if sub.empty:
            stock_parts.append(pd.DataFrame({'date': cal, 'ticker': tk, **{c: np.nan for c in REV_STOCK_COLS}}))
            continue

        # Build complete monthly grid so shift(1) = true previous month & shift(12) = true prior year!
        ym_min, ym_max = int(sub['ym_idx'].min()), int(sub['ym_idx'].max())
        full_ym = pd.DataFrame({'ym_idx': np.arange(ym_min, ym_max + 1)})
        m = full_ym.merge(sub[['ym_idx', 'revenue_year', 'revenue_month', 'revenue']], on='ym_idx', how='left')
        m['revenue_year'] = (m['ym_idx'] - 1) // 12
        m['revenue_month'] = (m['ym_idx'] - 1) % 12 + 1

        rev_s = m['revenue']
        yoy = (rev_s / rev_s.shift(12) - 1.0).clip(-0.80, 1.50)
        mom = (rev_s / rev_s.shift(1) - 1.0).clip(-0.60, 0.80)

        # Seasonal MoM surprise: current MoM minus trailing 3-year same-calendar-month mean MoM (strictly prior!)
        mom_l12 = mom.shift(12)
        mom_l24 = mom.shift(24)
        mom_l36 = mom.shift(36)
        seasonal_norm = pd.concat([mom_l12, mom_l24, mom_l36], axis=1).mean(axis=1)
        mom_surp = (mom - seasonal_norm).clip(-0.60, 0.60)
        yoy_accel = (yoy - yoy.shift(1).rolling(3, min_periods=2).mean()).clip(-1.0, 1.0)

        m['avail_date'] = pd.to_datetime(
            [_statutory_rev_avail_date(int(y), int(mo)) for y, mo in zip(m['revenue_year'], m['revenue_month'], strict=True)]
        ).astype('datetime64[ns]')
        m['f_rev_yoy'] = yoy
        m['f_rev_mom'] = mom
        m['f_rev_mom_surprise'] = mom_surp
        m['f_rev_yoy_accel'] = yoy_accel
        # Keep only actual observed revenue months for backward PIT merge_asof!
        obs = m.loc[m['revenue'].notna(), ['avail_date', 'f_rev_yoy', 'f_rev_mom', 'f_rev_mom_surprise', 'f_rev_yoy_accel']].sort_values('avail_date')

        joined = pd.merge_asof(
            cal_df,
            obs,
            left_on='date',
            right_on='avail_date',
            direction='backward',
            allow_exact_matches=True,
            tolerance=pd.Timedelta(days=65),
        )
        days_since = (joined['date'] - joined['avail_date']).dt.days.astype(float)
        fresh = np.exp(-days_since.clip(lower=0.0) / 15.0)
        joined['f_rev_freshness'] = fresh
        joined['f_rev_fresh_surprise'] = joined['f_rev_mom_surprise'] * fresh
        joined['ticker'] = tk
        stock_parts.append(joined[['date', 'ticker', *REV_STOCK_COLS]])

    rev_stock = pd.concat(stock_parts, ignore_index=True).replace([np.inf, -np.inf], np.nan)

    # Strictly Fixed-10 market-level earnings cycle aggregate!
    core_rev = rev_stock.loc[rev_stock['ticker'].isin(TRAINING_TICKERS)]
    agg = core_rev.groupby('date')[['f_rev_yoy', 'f_rev_yoy_accel']].mean().reindex(cal)
    rev_market = pd.DataFrame(
        dict(
            date=cal,
            f_f10_rev_yoy_mean=agg['f_rev_yoy'].to_numpy(dtype=float),
            f_f10_rev_accel_mean=agg['f_rev_yoy_accel'].to_numpy(dtype=float),
        )
    ).replace([np.inf, -np.inf], np.nan)
    return rev_market, rev_stock
