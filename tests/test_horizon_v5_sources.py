"""Unit tests for V5 Goal external PIT sources: TXO Options Skew, SBL (T-1), Monthly Revenue (M+1 11th)."""

import math
import numpy as np
import pandas as pd
from scipy.special import ndtr

from twquant.horizon_v5_sources import (
    _black76_iv_vectorized,
    build_monthly_revenue_features,
    build_sbl_features,
    build_txo_options_features,
)
from twquant.universe import TRAINING_TICKERS


def test_black76_iv_inversion_and_txo_skew():
    # Generate synthetic Black-76 smile with explicit put skew: put IV = 0.28, ATM = 0.20, call IV = 0.16
    fwd = 22000.0
    dt = pd.Timestamp('2026-06-01')
    # 3rd Wednesday of June 2026 is 2026-06-17 -> 16 calendar days
    tau = 16.0 / 365.25
    r = 0.015
    disc = math.exp(-r * tau)
    rows = []
    strikes = np.arange(19500.0, 24600.0, 200.0)
    for k in strikes:
        # Linear skew vs moneyness: lower K -> higher IV
        iv_true = float(np.clip(0.20 - 0.8 * math.log(k / fwd), 0.12, 0.40))
        d1 = (math.log(fwd / k) + 0.5 * iv_true * iv_true * tau) / (iv_true * math.sqrt(tau))
        d2 = d1 - iv_true * math.sqrt(tau)
        c_px = disc * (fwd * ndtr(d1) - k * ndtr(d2))
        p_px = disc * (k * (1.0 - ndtr(d2)) - fwd * (1.0 - ndtr(d1)))
        rows.append(dict(date=dt, expiry='202606', strike=k, cp='C', close=c_px, volume=100.0, oi=500.0))
        rows.append(dict(date=dt, expiry='202606', strike=k, cp='P', close=p_px, volume=150.0, oi=800.0))

    df = pd.DataFrame(rows)
    cal = pd.DatetimeIndex([dt])
    fwd_s = pd.Series([fwd], index=cal)
    out = build_txo_options_features(df, fwd_s, cal)
    assert np.isclose(out['f_txo_atm_iv'].iloc[0], 0.20, atol=0.01)
    # 25-Delta Put IV > 25-Delta Call IV => strictly positive skew!
    assert out['f_txo_skew_25d'].iloc[0] > 0.03
    assert out['f_txo_pc_oi_ratio'].iloc[0] > 0.0


def test_sbl_strict_t_minus_1_lag():
    cal = pd.bdate_range('2026-01-05', periods=30)
    prices = pd.concat(
        [pd.DataFrame(dict(date=cal, ticker=tk, volume=1_000_000.0)) for tk in TRAINING_TICKERS],
        ignore_index=True,
    )
    # Inject massive spike ONLY on cal[25]; must NOT appear on cal[25], MUST appear on cal[26]!
    def _mk_sbl(spike_val: float):
        rows = []
        for idx, d in enumerate(cal):
            bal = spike_val if idx == 25 else 500_000.0
            for tk in TRAINING_TICKERS:
                rows.append(dict(
                    date=d, stock_id=tk,
                    SBLShortSalesCurrentDayBalance=bal,
                    SBLShortSalesShortSales=100_000.0 if idx == 25 else 10_000.0,
                    SBLShortSalesReturns=5_000.0,
                    SBLShortSalesShortCovering=2_000.0,
                    SBLShortSalesQuota=1_000_000.0,
                ))
        return pd.DataFrame(rows)

    m1, s1 = build_sbl_features(_mk_sbl(500_000.0), prices, cal)
    m2, s2 = build_sbl_features(_mk_sbl(9_000_000.0), prices, cal)
    # Through cal[25] inclusive, both MUST be bit-for-bit identical (strict T-1!)
    assert np.allclose(m1.loc[m1['date'] <= cal[25], 'f_f10_sbl_chg5'], m2.loc[m2['date'] <= cal[25], 'f_f10_sbl_chg5'], equal_nan=True)
    # On cal[26], spike MUST appear
    assert m2.loc[m2['date'] == cal[26], 'f_f10_sbl_chg5'].iloc[0] > m1.loc[m1['date'] == cal[26], 'f_f10_sbl_chg5'].iloc[0] + 0.5


def test_monthly_revenue_strict_statutory_11th_pit():
    # November 2025 revenue must NOT be visible on 2025-12-10, and MUST become visible on 2025-12-11!
    cal = pd.DatetimeIndex(['2025-12-09', '2025-12-10', '2025-12-11', '2025-12-12'])
    rows = []
    for yr in (2024, 2025):
        for mo in range(1, 13):
            if (yr, mo) == (2025, 12):
                continue
            val = 100.0 if yr == 2024 else (150.0 if mo == 11 else 110.0)
            rows.append(dict(stock_id='2330', revenue_year=yr, revenue_month=mo, revenue=val, date=f'{yr}-{mo:02d}-01'))
    rev_df = pd.DataFrame(rows)
    _, stk = build_monthly_revenue_features(rev_df, cal, ['2330'])
    yoy_dec10 = stk.loc[stk['date'] == pd.Timestamp('2025-12-10'), 'f_rev_yoy'].iloc[0]
    yoy_dec11 = stk.loc[stk['date'] == pd.Timestamp('2025-12-11'), 'f_rev_yoy'].iloc[0]
    assert np.isclose(yoy_dec10, 0.10, atol=1e-6)  # Still October's +10% YoY on Dec 10!
    assert np.isclose(yoy_dec11, 0.50, atol=1e-6)  # November's +50% YoY becomes visible on Dec 11!
