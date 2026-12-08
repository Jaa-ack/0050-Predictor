"""Single-Stock >=75% Specialist Engine (Strictly Causal PIT, Fixed-10 Isolated).

Integrates:
  - Full 2015-2026 statutory ex-rights/ex-dividend physical hurdles (TWSE TWT49U / FinMind)
  - UTC-gated global bond, yield curve, FX, life-insurer/bank, and AI-supply-chain macro
  - Strictly T-1 lagged TWSE valuation (PBR/PER/Dividend Yield) & Foreign Shareholding Ratio
  - Multi-scale stock trend, efficiency, seasonality, and fast-settling causal drift
  - 9 diverse specialist architectures (Economic-Return Student-t Huber, Spline-GAM,
    Monotonic LightGBM/CatBoost Regressors & Direct Classifiers, 2-State Regime-Switched
    Logistic, Bagged Residual-MLP, and Fixed-10 Sibling Multi-Task Transfer)
  - Purged Walk-Forward Stability Feature Selection & Calibrated BIN Log-Odds Pooling.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, ndtr, stdtr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor

from .horizon_next.validation import SEED, mature_before, uniqueness
from .horizon_structural import (
    _Scaler,
    _eligible_cols,
    _student_t_up_prob,
    apply_log_odds_pool,
    bin_log_odds_pool,
    horizon_vol_scale,
)
from .horizon_structural_combo import _fit_huber_or_ridge
from .horizon_v4_lab import _SplineGAM
from .horizon_v5_opt import _DeepSkipMLP, _MonoCatBoost, _MonoLGBM
from .opening_horizons import DECISION
from .universe import TRAINING_TICKERS


# ---------------------------------------------------------------------------
# 1. Strictly Causal PIT Domain Feature Builders
# ---------------------------------------------------------------------------

def build_global_domain_macro_features(
    macro_df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    cutoff_minutes_before_2000: int = 10,
) -> pd.DataFrame:
    """Align 26 global bond/rate/FX/insurer/bank/AI-chain daily bars strictly < 19:50 Asia/Taipei."""
    cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]')).sort_values()
    if macro_df is None or macro_df.empty:
        return pd.DataFrame({'date': cal})

    decision_utc = (
        cal.tz_localize('Asia/Taipei') + DECISION - pd.Timedelta(minutes=cutoff_minutes_before_2000)
    ).tz_convert('UTC')
    grid = pd.DataFrame({'date': cal, 'decision_utc': decision_utc}).sort_values('decision_utc')

    m = macro_df.copy()
    m['available_utc'] = pd.to_datetime(m['available_utc'], utc=True).astype('datetime64[ns, UTC]')
    m['close'] = pd.to_numeric(m['close'], errors='coerce')
    m['adj_close'] = pd.to_numeric(m.get('adj_close', m['close']), errors='coerce').fillna(m['close'])

    aligned: dict[str, pd.Series] = {}
    for sym, sub in m.groupby('symbol', sort=True):
        s = sub.dropna(subset=['available_utc', 'adj_close']).sort_values('available_utc')
        if s.empty:
            continue
        joined = pd.merge_asof(
            grid,
            s[['available_utc', 'adj_close', 'close']],
            left_on='decision_utc',
            right_on='available_utc',
            direction='backward',
            allow_exact_matches=True,
            tolerance=pd.Timedelta(days=10),
        )
        aligned[sym] = pd.Series(joined['adj_close'].to_numpy(dtype=float), index=cal)

    out = pd.DataFrame({'date': cal})

    def _ret(sym: str, k: int, clip_v: float = 0.35) -> pd.Series:
        if sym not in aligned:
            return pd.Series(np.nan, index=cal)
        return aligned[sym].pct_change(k, fill_method=None).clip(-clip_v, clip_v)

    def _diff(sym: str, k: int, clip_v: float = 2.0) -> pd.Series:
        if sym not in aligned:
            return pd.Series(np.nan, index=cal)
        return aligned[sym].diff(k).clip(-clip_v, clip_v)

    def _ma_dist(sym: str, w: int, clip_v: float = 0.25) -> pd.Series:
        if sym not in aligned:
            return pd.Series(np.nan, index=cal)
        s = aligned[sym]
        return (s / s.rolling(w, min_periods=max(5, w // 2)).mean() - 1.0).clip(-clip_v, clip_v)

    # Block D1: US Bonds & Yield Curve (critical for life insurers like 2881!)
    for sym, tag in (('TLT', 'tlt'), ('IEF', 'ief'), ('LQD', 'lqd'), ('HYG', 'hyg')):
        out[f'f_dom_{tag}_r5'] = _ret(sym, 5, 0.20).to_numpy()
        out[f'f_dom_{tag}_r20'] = _ret(sym, 20, 0.30).to_numpy()
        out[f'f_dom_{tag}_ma60'] = _ma_dist(sym, 60, 0.25).to_numpy()

    if 'HYG' in aligned and 'LQD' in aligned:
        out['f_dom_credit_spread_r5'] = (_ret('HYG', 5, 0.20) - _ret('LQD', 5, 0.20)).clip(-0.15, 0.15).to_numpy()
        out['f_dom_credit_spread_r20'] = (_ret('HYG', 20, 0.30) - _ret('LQD', 20, 0.30)).clip(-0.20, 0.20).to_numpy()

    for sym, tag in (('^TNX', 'us10y'), ('^TYX', 'us30y'), ('^FVX', 'us5y'), ('^IRX', 'us3m')):
        if sym in aligned:
            out[f'f_dom_{tag}_lvl'] = aligned[sym].clip(0.0, 12.0).to_numpy()
            out[f'f_dom_{tag}_chg5'] = _diff(sym, 5, 1.5).to_numpy()
            out[f'f_dom_{tag}_chg20'] = _diff(sym, 20, 2.5).to_numpy()

    if '^TNX' in aligned and '^IRX' in aligned:
        slope = (aligned['^TNX'] - aligned['^IRX']).clip(-3.0, 5.0)
        out['f_dom_yc_10_3m'] = slope.to_numpy()
        out['f_dom_yc_10_3m_chg20'] = slope.diff(20).clip(-2.0, 2.0).to_numpy()
    if '^TYX' in aligned and '^FVX' in aligned:
        out['f_dom_yc_30_5'] = (aligned['^TYX'] - aligned['^FVX']).clip(-2.0, 4.0).to_numpy()

    # Block D2: FX & Life-Insurer Hedging Shock (USD/TWD, DXY, USD/JPY)
    for sym, tag in (('TWD=X', 'usdtwd'), ('DX-Y.NYB', 'dxy'), ('JPY=X', 'usdjpy')):
        if sym in aligned:
            out[f'f_dom_{tag}_r5'] = _ret(sym, 5, 0.10).to_numpy()
            out[f'f_dom_{tag}_r20'] = _ret(sym, 20, 0.15).to_numpy()
            out[f'f_dom_{tag}_r60'] = _ret(sym, 60, 0.25).to_numpy()
            out[f'f_dom_{tag}_ma60'] = _ma_dist(sym, 60, 0.15).to_numpy()
            if tag == 'usdtwd':
                r1 = _ret(sym, 1, 0.05)
                out['f_dom_usdtwd_vol20'] = r1.rolling(20, min_periods=10).std().clip(0.0, 0.05).to_numpy()

    # Composite Fubon Life OCI mark-to-market proxy (Long US bonds + USD/TWD strength!)
    if 'TLT' in aligned and 'LQD' in aligned and 'TWD=X' in aligned:
        out['f_dom_insurer_oci_5d'] = (0.45 * _ret('TLT', 5, 0.2) + 0.30 * _ret('LQD', 5, 0.2) + 0.65 * _ret('TWD=X', 5, 0.1)).clip(-0.25, 0.25).to_numpy()
        out['f_dom_insurer_oci_20d'] = (0.45 * _ret('TLT', 20, 0.3) + 0.30 * _ret('LQD', 20, 0.3) + 0.65 * _ret('TWD=X', 20, 0.15)).clip(-0.35, 0.35).to_numpy()

    # Block D3: Global Life Insurers & Banks + Same-Day Tokyo Life Insurer Twins (8750.T, 8766.T)
    us_ins_syms = [s for s in ('KIE', 'MET', 'PRU', 'AFL') if s in aligned]
    if us_ins_syms:
        for k in (1, 5, 10, 20):
            out[f'f_dom_us_ins_r{k}'] = pd.concat([_ret(s, k, 0.35) for s in us_ins_syms], axis=1).mean(axis=1).to_numpy()
        out['f_dom_us_ins_ma60'] = pd.concat([_ma_dist(s, 60, 0.30) for s in us_ins_syms], axis=1).mean(axis=1).to_numpy()

    us_bnk_syms = [s for s in ('XLF', 'KRE', 'JPM') if s in aligned]
    if us_bnk_syms:
        for k in (1, 5, 10, 20):
            out[f'f_dom_us_bank_r{k}'] = pd.concat([_ret(s, k, 0.35) for s in us_bnk_syms], axis=1).mean(axis=1).to_numpy()

    jp_ins_syms = [s for s in ('8750.T', '8766.T') if s in aligned]
    if jp_ins_syms:
        for k in (1, 5, 10, 20):
            out[f'f_dom_jp_ins_r{k}'] = pd.concat([_ret(s, k, 0.35) for s in jp_ins_syms], axis=1).mean(axis=1).to_numpy()
        out['f_dom_jp_ins_ma60'] = pd.concat([_ma_dist(s, 60, 0.30) for s in jp_ins_syms], axis=1).mean(axis=1).to_numpy()

    # Block D4: AI Server / Semi Supply Chain (for 2383 / 2330 / tech)
    ai_syms = [s for s in ('NVDA', 'AVGO', 'ANET', '^SOX', 'ASML') if s in aligned]
    if ai_syms:
        for k in (1, 5, 10, 20):
            out[f'f_dom_ai_chain_r{k}'] = pd.concat([_ret(s, k, 0.45) for s in ai_syms], axis=1).mean(axis=1).to_numpy()
        out['f_dom_ai_chain_ma60'] = pd.concat([_ma_dist(s, 60, 0.45) for s in ai_syms], axis=1).mean(axis=1).to_numpy()
        for sym, tag in (('AVGO', 'avgo'), ('ANET', 'anet'), ('^SOX', 'sox')):
            if sym in aligned:
                out[f'f_dom_{tag}_r10'] = _ret(sym, 10, 0.40).to_numpy()
                out[f'f_dom_{tag}_ma60'] = _ma_dist(sym, 60, 0.40).to_numpy()

    return out.replace([np.inf, -np.inf], np.nan)


def build_valuation_shareholding_features(
    per_df: pd.DataFrame,
    fshare_df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    tickers: list[str],
) -> pd.DataFrame:
    """Build strictly T-1 lagged daily TWSE valuation (PBR/PER/DY) and foreign shareholding features."""
    cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]')).sort_values()
    parts = []

    p = per_df.copy() if per_df is not None and not per_df.empty else pd.DataFrame(columns=['date', 'stock_id', 'dividend_yield', 'PER', 'PBR'])
    if not p.empty:
        p['date'] = pd.to_datetime(p['date']).astype('datetime64[ns]')
        p['ticker'] = p['stock_id'].astype(str).str.strip()
        for c in ('dividend_yield', 'PER', 'PBR'):
            p[c] = pd.to_numeric(p[c], errors='coerce')
        p = p.drop_duplicates(['date', 'ticker'], keep='last')

    fs = fshare_df.copy() if fshare_df is not None and not fshare_df.empty else pd.DataFrame(columns=['date', 'stock_id', 'ForeignInvestmentSharesRatio'])
    if not fs.empty:
        fs['date'] = pd.to_datetime(fs['date']).astype('datetime64[ns]')
        fs['ticker'] = fs['stock_id'].astype(str).str.strip()
        fs['ForeignInvestmentSharesRatio'] = pd.to_numeric(fs['ForeignInvestmentSharesRatio'], errors='coerce')
        fs = fs.drop_duplicates(['date', 'ticker'], keep='last')

    for tk in sorted(tickers):
        d = pd.DataFrame({'date': cal, 'ticker': tk})
        sp = p.loc[p['ticker'].eq(tk)].set_index('date').reindex(cal) if not p.empty else pd.DataFrame(index=cal)
        # Strictly shift(1) -> T-1 lagged!
        pbr = sp['PBR'].shift(1) if 'PBR' in sp.columns else pd.Series(np.nan, index=cal)
        per = sp['PER'].shift(1).where(lambda x: x > 0) if 'PER' in sp.columns else pd.Series(np.nan, index=cal)
        dy = sp['dividend_yield'].shift(1) if 'dividend_yield' in sp.columns else pd.Series(np.nan, index=cal)

        d['f_val_pbr'] = pbr.clip(0.1, 30.0).to_numpy(dtype=float)
        d['f_val_pbr_z60'] = ((pbr - pbr.rolling(60, min_periods=20).mean()) / pbr.rolling(60, min_periods=20).std().clip(lower=0.02)).clip(-4.0, 4.0).to_numpy(dtype=float)
        d['f_val_pbr_z252'] = ((pbr - pbr.rolling(252, min_periods=60).mean()) / pbr.rolling(252, min_periods=60).std().clip(lower=0.03)).clip(-4.0, 4.0).to_numpy(dtype=float)
        d['f_val_pbr_chg20'] = pbr.pct_change(20, fill_method=None).clip(-0.40, 0.40).to_numpy(dtype=float)
        d['f_val_dy'] = dy.clip(0.0, 15.0).to_numpy(dtype=float)
        d['f_val_dy_z252'] = ((dy - dy.rolling(252, min_periods=60).mean()) / dy.rolling(252, min_periods=60).std().clip(lower=0.10)).clip(-4.0, 4.0).to_numpy(dtype=float)
        ey = (100.0 / per).clip(0.0, 30.0)
        d['f_val_ey_z252'] = ((ey - ey.rolling(252, min_periods=60).mean()) / ey.rolling(252, min_periods=60).std().clip(lower=0.20)).clip(-4.0, 4.0).to_numpy(dtype=float)

        sf = fs.loc[fs['ticker'].eq(tk)].set_index('date').reindex(cal) if not fs.empty else pd.DataFrame(index=cal)
        fr = sf['ForeignInvestmentSharesRatio'].shift(1) if 'ForeignInvestmentSharesRatio' in sf.columns else pd.Series(np.nan, index=cal)
        d['f_fshare_ratio'] = fr.clip(0.0, 100.0).to_numpy(dtype=float)
        d['f_fshare_chg5'] = fr.diff(5).clip(-5.0, 5.0).to_numpy(dtype=float)
        d['f_fshare_chg20'] = fr.diff(20).clip(-10.0, 10.0).to_numpy(dtype=float)
        d['f_fshare_chg60'] = fr.diff(60).clip(-15.0, 15.0).to_numpy(dtype=float)
        d['f_fshare_z60'] = ((fr - fr.rolling(60, min_periods=20).mean()) / fr.rolling(60, min_periods=20).std().clip(lower=0.05)).clip(-4.0, 4.0).to_numpy(dtype=float)
        parts.append(d)

    return pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan)


def build_full_statutory_actions(finmind_div_df: pd.DataFrame, twse_act_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Combine 2015-2026 FinMind TaiwanStockDividendResult + official TWSE TWT49U into a unified statutory table."""
    rows = []
    if finmind_div_df is not None and not finmind_div_df.empty:
        fd = finmind_div_df.copy()
        fd['ex_date'] = pd.to_datetime(fd['date']).astype('datetime64[ns]')
        fd['ticker'] = fd['stock_id'].astype(str).str.strip()
        bp = pd.to_numeric(fd['before_price'], errors='coerce')
        ap = pd.to_numeric(fd['after_price'], errors='coerce')
        fd['drop_ratio'] = ((bp - ap) / bp).clip(0.0, 0.50)
        fd['kind'] = fd.get('stock_or_cache_dividend', '息').astype(str)
        rows.append(fd[['ex_date', 'ticker', 'drop_ratio', 'kind']].dropna(subset=['ex_date', 'drop_ratio']))
    if twse_act_df is not None and not twse_act_df.empty:
        ta = twse_act_df.copy()
        ta['ex_date'] = pd.to_datetime(ta['ex_date']).astype('datetime64[ns]')
        ta['ticker'] = ta['ticker'].astype(str).str.strip()
        rows.append(ta[['ex_date', 'ticker', 'drop_ratio', 'kind']].dropna(subset=['ex_date', 'drop_ratio']))
    if not rows:
        return pd.DataFrame(columns=['ex_date', 'ticker', 'drop_ratio', 'kind'])
    out = pd.concat(rows, ignore_index=True).drop_duplicates(['ex_date', 'ticker'], keep='last').sort_values(['ticker', 'ex_date'])
    return out


def build_horizon_hurdle_series(
    dates: pd.Series,
    target_dates: pd.Series,
    ticker: str,
    actions_df: pd.DataFrame,
    *,
    announce_lead_days: int = 16,
) -> np.ndarray:
    """Compute exact statutory ex-dividend/ex-rights return hurdle in (date, target_date] for a ticker.

    Uses only statutory actions whose ex_date falls in (anchor_date, target_date] AND is within
    the statutory public pre-announcement window (TWSE TWT48U announces >= 16 calendar days before ex-date;
    for T+10 = ~14 calendar days, ex_date - anchor_date <= 16 calendar days is strictly known before anchor!).
    """
    n = len(dates)
    out = np.zeros(n, dtype=float)
    if actions_df is None or actions_df.empty:
        return out
    sub = actions_df.loc[actions_df['ticker'].eq(ticker)]
    if sub.empty:
        return out
    ex_arr = pd.to_datetime(sub['ex_date']).to_numpy(dtype='datetime64[ns]')
    dr_arr = sub['drop_ratio'].to_numpy(dtype=float)
    d_arr = pd.to_datetime(dates).to_numpy(dtype='datetime64[ns]')
    td_arr = pd.to_datetime(target_dates).to_numpy(dtype='datetime64[ns]')
    lead_ns = np.timedelta64(announce_lead_days, 'D')

    for ex_d, dr in zip(ex_arr, dr_arr, strict=True):
        if not np.isfinite(dr) or dr <= 0.0:
            continue
        # Strictly known before anchor_date (ex_d - d <= announce_lead_days) AND effective inside (d, td]!
        hit = (d_arr < ex_d) & (ex_d <= td_arr) & ((ex_d - d_arr) <= lead_ns)
        out[hit] += dr
    return out


def add_specialist_stock_features(
    panel: pd.DataFrame,
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    domain_macro: pd.DataFrame | None = None,
    val_fshare: pd.DataFrame | None = None,
    actions_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Append strictly causal multi-scale technicals, valuation, shareholding, global macro, and sibling signals."""
    cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]')).sort_values()
    out = panel.copy()
    out['date'] = pd.to_datetime(out['date']).astype('datetime64[ns]')

    if domain_macro is not None and not domain_macro.empty:
        dm = domain_macro.copy()
        dm['date'] = pd.to_datetime(dm['date']).astype('datetime64[ns]')
        dcols = [c for c in dm.columns if c.startswith('f_') and c not in out.columns]
        if dcols:
            out = out.merge(dm[['date', *dcols]].drop_duplicates('date'), on='date', how='left', validate='many_to_one')

    if val_fshare is not None and not val_fshare.empty:
        vf = val_fshare.copy()
        vf['date'] = pd.to_datetime(vf['date']).astype('datetime64[ns]')
        vcols = [c for c in vf.columns if c.startswith('f_') and c not in out.columns]
        if vcols:
            out = out.merge(vf[['date', 'ticker', *vcols]].drop_duplicates(['date', 'ticker']), on=['date', 'ticker'], how='left', validate='one_to_one')

    # Strictly Fixed-10 Financial Pair (2881 + 2891) causal momentum & fast-settling drift!
    p = prices[['date', 'ticker', 'open', 'high', 'low', 'close', 'volume']].copy()
    p['date'] = pd.to_datetime(p['date']).astype('datetime64[ns]')
    p = p.drop_duplicates(['date', 'ticker'], keep='last')

    fin_core = p.loc[p['ticker'].isin(('2881', '2891'))]
    fc_c = fin_core.pivot(index='date', columns='ticker', values='close').reindex(index=cal, columns=['2881', '2891'])
    fc_o = fin_core.pivot(index='date', columns='ticker', values='open').reindex(index=cal, columns=['2881', '2891'])
    fin_r1 = fc_c.pct_change(1, fill_method=None).mean(axis=1)
    fin_r5 = fc_c.pct_change(5, fill_method=None).mean(axis=1)
    fin_r10 = fc_c.pct_change(10, fill_method=None).mean(axis=1)
    fin_r20 = fc_c.pct_change(20, fill_method=None).mean(axis=1)
    fin_mat5 = (fc_o / fc_c.shift(5) - 1.0).mean(axis=1)
    fin_mat10 = (fc_o / fc_c.shift(10) - 1.0).mean(axis=1)
    fin_idx = (1.0 + fin_r1.fillna(0.0)).cumprod()
    fin_ma20 = fin_idx / fin_idx.rolling(20, min_periods=10).mean() - 1.0
    fin_ma60 = fin_idx / fin_idx.rolling(60, min_periods=20).mean() - 1.0
    fin_ma120 = fin_idx / fin_idx.rolling(120, min_periods=40).mean() - 1.0

    # Calendar seasonality (Taiwan dividend & year-end institutional cycle)
    doy = cal.day_of_year.to_numpy(dtype=float)
    fin_df = pd.DataFrame(
        dict(
            date=cal,
            f_spec_fin_r5=fin_r5.clip(-0.25, 0.25).to_numpy(dtype=float),
            f_spec_fin_r10=fin_r10.clip(-0.30, 0.30).to_numpy(dtype=float),
            f_spec_fin_r20=fin_r20.clip(-0.35, 0.35).to_numpy(dtype=float),
            f_spec_fin_ma20=fin_ma20.clip(-0.25, 0.25).to_numpy(dtype=float),
            f_spec_fin_ma60=fin_ma60.clip(-0.30, 0.30).to_numpy(dtype=float),
            f_spec_fin_ma120=fin_ma120.clip(-0.35, 0.35).to_numpy(dtype=float),
            f_spec_fin_fast5_ewm=fin_mat5.ewm(halflife=8.0, min_periods=4, ignore_na=True).mean().clip(-0.20, 0.20).to_numpy(dtype=float),
            f_spec_fin_fast10_ewm=fin_mat10.ewm(halflife=12.0, min_periods=4, ignore_na=True).mean().clip(-0.25, 0.25).to_numpy(dtype=float),
            f_spec_fin_fast10_up=(fc_o.gt(fc_c.shift(10)).where(fc_o.notna() & fc_c.shift(10).notna()).mean(axis=1)).ewm(halflife=12.0, min_periods=4, ignore_na=True).mean().to_numpy(dtype=float),
            f_spec_cal_sin=np.sin(2.0 * math.pi * doy / 365.25),
            f_spec_cal_cos=np.cos(2.0 * math.pi * doy / 365.25),
        )
    )
    out = out.drop(columns=[c for c in fin_df.columns if c != 'date' and c in out.columns]).merge(
        fin_df, on='date', how='left', validate='many_to_one'
    )

    # Strictly per-stock multi-scale trend, RSI, MACD, Donchian, Efficiency Ratio, ATR, OBV & fast matured drift
    tks = sorted(out['ticker'].unique())
    c_all = p.pivot(index='date', columns='ticker', values='close').reindex(index=cal, columns=tks)
    o_all = p.pivot(index='date', columns='ticker', values='open').reindex(index=cal, columns=tks)
    h_all = p.pivot(index='date', columns='ticker', values='high').reindex(index=cal, columns=tks)
    l_all = p.pivot(index='date', columns='ticker', values='low').reindex(index=cal, columns=tks)
    v_all = p.pivot(index='date', columns='ticker', values='volume').reindex(index=cal, columns=tks)

    stk_parts = []
    for tk in tks:
        c = c_all[tk]
        o = o_all[tk]
        hi = h_all[tk]
        lo = l_all[tk]
        vol = v_all[tk]
        r1 = c.pct_change(1, fill_method=None)

        ma5 = c.rolling(5, min_periods=3).mean()
        ma10 = c.rolling(10, min_periods=5).mean()
        ma20 = c.rolling(20, min_periods=10).mean()
        ma60 = c.rolling(60, min_periods=20).mean()
        ma120 = c.rolling(120, min_periods=40).mean()
        ma200 = c.rolling(200, min_periods=60).mean()

        ema12 = c.ewm(span=12, min_periods=6, adjust=False).mean()
        ema26 = c.ewm(span=26, min_periods=12, adjust=False).mean()
        macd = (ema12 - ema26) / c.clip(lower=1e-4)
        macd_sig = macd.ewm(span=9, min_periods=5, adjust=False).mean()
        macd_hist = (macd - macd_sig).clip(-0.10, 0.10)

        delta = c.diff(1)
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=10, adjust=False).mean()
        loss = (-delta).clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=10, adjust=False).mean()
        rsi14 = (gain / (gain + loss).clip(lower=1e-8) - 0.5).clip(-0.5, 0.5)

        sd20 = c.rolling(20, min_periods=10).std().clip(lower=1e-4)
        bb_z = ((c - ma20) / sd20).clip(-4.0, 4.0)

        hi20 = hi.rolling(20, min_periods=10).max()
        lo20 = lo.rolling(20, min_periods=10).min()
        don20 = ((c - lo20) / (hi20 - lo20).clip(lower=1e-4) - 0.5).clip(-0.5, 0.5)
        hi60 = hi.rolling(60, min_periods=20).max()
        lo60 = lo.rolling(60, min_periods=20).min()
        don60 = ((c - lo60) / (hi60 - lo60).clip(lower=1e-4) - 0.5).clip(-0.5, 0.5)

        # Kaufman Efficiency Ratio (trend smoothness over 10d and 20d)
        abs_chg = c.diff(1).abs()
        er10 = ((c - c.shift(10)) / abs_chg.rolling(10, min_periods=6).sum().clip(lower=1e-4)).clip(-1.0, 1.0)
        er20 = ((c - c.shift(20)) / abs_chg.rolling(20, min_periods=10).sum().clip(lower=1e-4)).clip(-1.0, 1.0)

        # ATR14 / close
        tr = pd.concat([(hi - lo), (hi - c.shift(1)).abs(), (lo - c.shift(1)).abs()], axis=1).max(axis=1)
        atr14 = (tr.rolling(14, min_periods=8).mean() / c.clip(lower=1e-4)).clip(0.0, 0.15)

        # Signed volume pressure (OBV 10d & 20d normalized)
        svol = np.sign(r1.fillna(0.0)) * vol.fillna(0.0)
        vma20 = vol.rolling(20, min_periods=10).mean().clip(lower=1e3)
        obv10 = (svol.rolling(10, min_periods=5).sum() / (10.0 * vma20)).clip(-3.0, 3.0)
        obv20 = (svol.rolling(20, min_periods=10).sum() / (20.0 * vma20)).clip(-3.0, 3.0)

        # Target's own fast-settling matured T+5 and T+10 returns (observed at T 09:00 <= T 20:00!)
        mat5 = (o / c.shift(5) - 1.0).clip(-0.25, 0.25)
        mat10 = (o / c.shift(10) - 1.0).clip(-0.35, 0.35)
        mat5_ewm = mat5.ewm(halflife=8.0, min_periods=4, ignore_na=True).mean()
        mat10_ewm = mat10.ewm(halflife=12.0, min_periods=4, ignore_na=True).mean()
        mat10_up_ewm = mat10.gt(0.0).where(mat10.notna()).ewm(halflife=12.0, min_periods=4, ignore_na=True).mean()

        # Relative strength vs Fixed-10 Financial pair
        rel_fin_10 = (c.pct_change(10, fill_method=None) - fin_r10).clip(-0.30, 0.30)
        rel_fin_20 = (c.pct_change(20, fill_method=None) - fin_r20).clip(-0.35, 0.35)

        stk_parts.append(
            pd.DataFrame(
                dict(
                    date=cal,
                    ticker=tk,
                    f_spec_ma5_dist=(c / ma5 - 1.0).clip(-0.20, 0.20).to_numpy(dtype=float),
                    f_spec_ma10_dist=(c / ma10 - 1.0).clip(-0.25, 0.25).to_numpy(dtype=float),
                    f_spec_ma20_dist=(c / ma20 - 1.0).clip(-0.30, 0.30).to_numpy(dtype=float),
                    f_spec_ma120_dist=(c / ma120 - 1.0).clip(-0.45, 0.45).to_numpy(dtype=float),
                    f_spec_ma200_dist=(c / ma200 - 1.0).clip(-0.55, 0.55).to_numpy(dtype=float),
                    f_spec_ma_stack=((ma5 > ma20).astype(float) + (ma20 > ma60).astype(float) + (ma60 > ma120).astype(float) - 1.5).to_numpy(dtype=float),
                    f_spec_macd=macd.clip(-0.15, 0.15).to_numpy(dtype=float),
                    f_spec_macd_hist=macd_hist.to_numpy(dtype=float),
                    f_spec_rsi14=rsi14.to_numpy(dtype=float),
                    f_spec_bb_z=bb_z.to_numpy(dtype=float),
                    f_spec_don20=don20.to_numpy(dtype=float),
                    f_spec_don60=don60.to_numpy(dtype=float),
                    f_spec_er10=er10.to_numpy(dtype=float),
                    f_spec_er20=er20.to_numpy(dtype=float),
                    f_spec_atr14=atr14.to_numpy(dtype=float),
                    f_spec_obv10=obv10.to_numpy(dtype=float),
                    f_spec_obv20=obv20.to_numpy(dtype=float),
                    f_spec_own_mat5_ewm=mat5_ewm.to_numpy(dtype=float),
                    f_spec_own_mat10_ewm=mat10_ewm.to_numpy(dtype=float),
                    f_spec_own_mat10_up=mat10_up_ewm.to_numpy(dtype=float),
                    f_spec_rel_fin_10=rel_fin_10.to_numpy(dtype=float),
                    f_spec_rel_fin_20=rel_fin_20.to_numpy(dtype=float),
                )
            )
        )

    stk_df = pd.concat(stk_parts, ignore_index=True)
    new_scols = [c for c in stk_df.columns if c not in ('date', 'ticker')]
    out = out.drop(columns=[c for c in new_scols if c in out.columns]).merge(
        stk_df, on=['date', 'ticker'], how='left', validate='one_to_one'
    )
    return out.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# 2. Specialist Feature Groups & Monotonicity Signs
# ---------------------------------------------------------------------------

SPEC_MONO_SIGNS = {
    'f_spec_ma20_dist': 1,
    'f_spec_ma120_dist': 1,
    'f_spec_ma_stack': 1,
    'f_spec_er20': 1,
    'f_spec_fin_ma60': 1,
    'f_spec_fin_fast10_ewm': 1,
    'f_spec_own_mat10_ewm': 1,
    'f_v5_stock_ma60_dist': 1,
    'f_mkt_ma60_dist': 1,
    'f_v5_fast5_ret': 1,
    'f_v5_fast10_up': 1,
    'f_fshare_chg20': 1,
    'f_inst_foreign_5d': 1,
    'f_inst_trust_5d': 1,
    'f_rev_yoy': 1,
    'f_rev_yoy_accel': 1,
    'f_txo_skew_25d': -1,
    'f_txo_skew_z20': -1,
    'f_sbl_chg5': -1,
    'f_sbl_chg20': -1,
    'f_mkt_stress_index': -1,
    'f_spec_hurdle': -1,
}


def get_specialist_candidate_cols(frame: pd.DataFrame, domain_mode: str = 'financial') -> tuple[str, ...]:
    """Return curated domain-focused causal feature list for single-stock modeling."""
    core_stock = [
        'f_spec_ma5_dist', 'f_spec_ma10_dist', 'f_spec_ma20_dist', 'f_v5_stock_ma60_dist',
        'f_spec_ma120_dist', 'f_spec_ma200_dist', 'f_spec_ma_stack',
        'f_spec_macd', 'f_spec_macd_hist', 'f_spec_rsi14', 'f_spec_bb_z',
        'f_spec_don20', 'f_spec_don60', 'f_spec_er10', 'f_spec_er20', 'f_spec_atr14',
        'f_spec_obv10', 'f_spec_obv20',
        'f_spec_own_mat5_ewm', 'f_spec_own_mat10_ewm', 'f_spec_own_mat10_up',
        'f_return_1', 'f_return_5', 'f_return_20', 'f_volatility_20', 'f_rvol_20',
        'f_tick_pct', 'f_overhead_supply_20',
        'f_inst_foreign_1d', 'f_inst_foreign_5d', 'f_inst_trust_5d', 'f_inst_dealer_1d',
        'f_margin_chg5', 'f_short_ratio', 'f_flow_agree_5d', 'f_flow_both_sell_5d', 'f_margin_knife_5d',
        'f_sbl_dtc', 'f_sbl_chg5', 'f_sbl_chg20', 'f_sbl_net_flow_5d',
        'f_rev_yoy', 'f_rev_mom', 'f_rev_mom_surprise', 'f_rev_yoy_accel', 'f_rev_fresh_surprise', 'f_v5_rev_x_trend',
        'f_val_pbr', 'f_val_pbr_z60', 'f_val_pbr_z252', 'f_val_pbr_chg20', 'f_val_dy', 'f_val_dy_z252', 'f_val_ey_z252',
        'f_fshare_ratio', 'f_fshare_chg5', 'f_fshare_chg20', 'f_fshare_chg60', 'f_fshare_z60',
        'f_spec_cal_sin', 'f_spec_cal_cos',
    ]
    core_market = [
        'f_mkt_ma20_dist', 'f_mkt_ma60_dist', 'f_mkt_drawdown_60',
        'f_mkt_breadth_ma5', 'f_mkt_breadth_ma20', 'f_mkt_stress_index', 'f_mkt_vol_ratio_20_60',
        'f_v5_fast5_up', 'f_v5_fast5_ret', 'f_v5_fast10_up', 'f_v5_fast10_ret',
        'f_txo_pc_oi_ratio', 'f_txo_pc_oi_chg5', 'f_txo_pc_oi_z20',
        'f_txo_atm_iv', 'f_txo_skew_25d', 'f_txo_skew_z20', 'f_txo_iv_term_slope', 'f_txo_vrp',
        'f_f10_foreign_flow_5d', 'f_f10_sbl_chg5', 'f_f10_sbl_chg20', 'f_f10_rev_yoy_mean', 'f_f10_rev_accel_mean',
        'f_tx_term_spread', 'f_evening_tx_open', 'f_macro_vix_z20',
    ]
    fin_dom = [
        'f_spec_fin_r5', 'f_spec_fin_r10', 'f_spec_fin_r20', 'f_spec_fin_ma20', 'f_spec_fin_ma60', 'f_spec_fin_ma120',
        'f_spec_fin_fast5_ewm', 'f_spec_fin_fast10_ewm', 'f_spec_fin_fast10_up',
        'f_spec_rel_fin_10', 'f_spec_rel_fin_20',
        'f_evening_tf_open', 'f_tf_basis_1345', 'f_tf_reg_close_loc', 'f_prev_tf_night_ret',
        'f_dom_tlt_r5', 'f_dom_tlt_r20', 'f_dom_tlt_ma60',
        'f_dom_ief_r5', 'f_dom_ief_r20', 'f_dom_lqd_r5', 'f_dom_lqd_r20', 'f_dom_hyg_r5', 'f_dom_hyg_r20',
        'f_dom_credit_spread_r5', 'f_dom_credit_spread_r20',
        'f_dom_us10y_lvl', 'f_dom_us10y_chg5', 'f_dom_us10y_chg20',
        'f_dom_us30y_chg20', 'f_dom_us3m_lvl', 'f_dom_yc_10_3m', 'f_dom_yc_10_3m_chg20', 'f_dom_yc_30_5',
        'f_dom_usdtwd_r5', 'f_dom_usdtwd_r20', 'f_dom_usdtwd_r60', 'f_dom_usdtwd_ma60', 'f_dom_usdtwd_vol20',
        'f_dom_dxy_r5', 'f_dom_dxy_r20', 'f_dom_usdjpy_r5', 'f_dom_usdjpy_r20',
        'f_dom_insurer_oci_5d', 'f_dom_insurer_oci_20d',
        'f_dom_us_ins_r1', 'f_dom_us_ins_r5', 'f_dom_us_ins_r10', 'f_dom_us_ins_r20', 'f_dom_us_ins_ma60',
        'f_dom_us_bank_r1', 'f_dom_us_bank_r5', 'f_dom_us_bank_r10', 'f_dom_us_bank_r20',
        'f_dom_jp_ins_r1', 'f_dom_jp_ins_r5', 'f_dom_jp_ins_r10', 'f_dom_jp_ins_r20', 'f_dom_jp_ins_ma60',
    ]
    tech_dom = [
        'f_evening_te_open', 'f_evening_te_minus_tx', 'f_te_term_spread',
        'f_us_nvda_ret1', 'f_us_nvda_ret5', 'f_us_nvda_vs_spy', 'f_asia_n225_ret5',
        'f_dom_ai_chain_r1', 'f_dom_ai_chain_r5', 'f_dom_ai_chain_r10', 'f_dom_ai_chain_r20', 'f_dom_ai_chain_ma60',
        'f_dom_avgo_r10', 'f_dom_avgo_ma60', 'f_dom_anet_r10', 'f_dom_anet_ma60', 'f_dom_sox_r10', 'f_dom_sox_ma60',
        'f_dom_us10y_chg20', 'f_dom_usdtwd_r20',
    ]
    cols = core_stock + core_market + (fin_dom if domain_mode == 'financial' else tech_dom)
    return tuple(dict.fromkeys(c for c in cols if c in frame.columns))


# ---------------------------------------------------------------------------
# 3. Specialist Model Architectures (S1..S9) & Purged Feature Selection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpecialistConfig:
    name: str
    family: str  # econ_huber | econ_gam | econ_mono_lgbm | econ_mono_cat | direct_lgbm | direct_cat | regime_logit | econ_mlp | multitask_lgbm
    domain_mode: str = 'financial'  # financial | tech
    training_days: int = 1800
    calibration_days: int = 504
    top_k_features: int = 45
    regime_balanced: bool = True
    use_sibling_tickers: tuple[str, ...] = ()
    sibling_weight: float = 0.45
    use_monotone: bool = True
    clim_cap: float = 0.25


def _select_stable_features(
    train_df: pd.DataFrame,
    y_target: np.ndarray,
    cand_cols: tuple[str, ...],
    top_k: int,
    min_obs: int = 120,
) -> tuple[str, ...]:
    """Strictly causal temporal-stability feature selector inside train_df only.

    Splits train_df chronologically into 3 equal chunks and scores each feature by
    ``mean(|corr|) * sign_consistency_bonus`` so only features with persistent
    multi-regime economic signal survive!
    """
    n = len(train_df)
    if n < 180 or len(cand_cols) <= top_k:
        return tuple(c for c in cand_cols if train_df[c].notna().sum() >= min_obs)

    cuts = [0, n // 3, 2 * n // 3, n]
    scored = []
    for c in cand_cols:
        v = train_df[c].to_numpy(dtype=float)
        if np.isfinite(v).sum() < min_obs:
            continue
        corrs = []
        for i in range(3):
            vs = v[cuts[i]:cuts[i + 1]]
            ys = y_target[cuts[i]:cuts[i + 1]]
            ok = np.isfinite(vs) & np.isfinite(ys)
            if ok.sum() < 25 or np.std(vs[ok]) < 1e-8 or np.std(ys[ok]) < 1e-8:
                corrs.append(0.0)
            else:
                corrs.append(float(np.corrcoef(vs[ok], ys[ok])[0, 1]))
        # Stability score: reward same-sign correlation across eras, penalize sign-flipping noise!
        mean_c = float(np.mean(corrs))
        same_sign = sum(1 for x in corrs if x * mean_c > 0)
        score = abs(mean_c) * (0.4 + 0.3 * same_sign)
        scored.append((score, c))
    scored.sort(reverse=True)
    return tuple(c for _, c in scored[:top_k])


def _regime_weights(df: pd.DataFrame, base_w: np.ndarray, y_bin: np.ndarray) -> np.ndarray:
    ma60 = df.get('f_spec_fin_ma60', df.get('f_mkt_ma60_dist', pd.Series(0.0, index=df.index))).fillna(0.0).to_numpy(dtype=float)
    is_bear = (ma60 < -0.01).astype(int)
    y_i = (y_bin > 0.5).astype(int)
    strata = is_bear * 2 + y_i
    w = base_w.copy()
    tot = float(np.sum(w))
    for s in (0, 1, 2, 3):
        mask = strata == s
        if mask.sum() < 15:
            continue
        frac = float(np.sum(w[mask])) / max(tot, 1e-8)
        w[mask] *= np.clip(math.sqrt(0.25 / max(frac, 0.03)), 0.60, 2.0)
    return w / max(float(np.mean(w)), 1e-8)


class _RegimeSwitchedLogit:
    """2-State Causal Regime-Switched ElasticNet Logistic Regression (Bull vs Bear experts)."""

    def __init__(self, m_bull, m_bear, gate_col_idx: int):
        self.m_bull = m_bull
        self.m_bear = m_bear
        self.gate_col_idx = gate_col_idx

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, sw: np.ndarray, p_bear: np.ndarray):
        w_bull = sw * np.clip(1.15 - p_bear, 0.15, 1.0)
        w_bear = sw * np.clip(0.15 + p_bear, 0.15, 1.0)
        mb = LogisticRegression(C=0.05, max_iter=800, tol=1e-3, random_state=SEED).fit(x, y, sample_weight=w_bull)
        mr = LogisticRegression(C=0.05, max_iter=800, tol=1e-3, random_state=SEED).fit(x, y, sample_weight=w_bear)
        return cls(mb, mr, gate_col_idx=-1)

    def predict_proba_gated(self, x: np.ndarray, p_bear: np.ndarray) -> np.ndarray:
        pb = np.clip(self.m_bull.predict_proba(x)[:, 1], 1e-5, 1.0 - 1e-5)
        pr = np.clip(self.m_bear.predict_proba(x)[:, 1], 1e-5, 1.0 - 1e-5)
        odds = (1.0 - p_bear) * logit(pb) + p_bear * logit(pr)
        return expit(odds)


def _causal_bear_prob(rows: pd.DataFrame, domain_mode: str) -> np.ndarray:
    col = 'f_spec_fin_ma60' if (domain_mode == 'financial' and 'f_spec_fin_ma60' in rows.columns) else 'f_mkt_ma60_dist'
    ma60 = rows.get(col, pd.Series(0.0, index=rows.index)).fillna(0.0).to_numpy(dtype=float)
    f10 = rows.get('f_spec_own_mat10_ewm', rows.get('f_v5_fast5_ret', pd.Series(0.0, index=rows.index))).fillna(0.0).to_numpy(dtype=float)
    skew = rows.get('f_txo_skew_z20', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-3.0, 3.0).to_numpy(dtype=float)
    score = -18.0 * ma60 - 12.0 * f10 + 0.35 * skew
    return np.clip(expit(score), 0.02, 0.98)


@dataclass
class SpecialistFit:
    ticker: str
    horizon: int
    config: SpecialistConfig
    cols: tuple[str, ...]
    scaler: _Scaler
    model: object
    pca: PCA | None = None
    target_scale: float = 0.03
    resid_sigma: float = 0.03
    bull_clim: float = 0.01
    bear_clim: float = -0.01
    gamma_up: float = 0.5
    scale_mult: float = 1.0
    nu: float = 8.0
    bear_shift: float = 0.0
    clim_w: float = 0.0
    temp: float = 1.0
    platt_a: float = 1.0
    platt_b: float = 0.0
    prior: float = 0.5
    cal_brier: float = np.nan


def _spec_predict_prob(fit: SpecialistFit, rows: pd.DataFrame, hurdle: np.ndarray) -> np.ndarray:
    h = fit.horizon
    tick = rows.get('f_tick_pct', pd.Series(0.002, index=rows.index)).fillna(0.002).to_numpy(dtype=float)
    x = fit.scaler.transform(rows)
    if fit.pca is not None:
        x_in = fit.pca.transform(x)
    else:
        x_in = x

    p_bear = _causal_bear_prob(rows, fit.config.domain_mode)

    if fit.config.family in ('direct_lgbm', 'direct_cat', 'regime_logit'):
        if fit.config.family == 'regime_logit':
            p_raw = fit.model.predict_proba_gated(x_in, p_bear)
        else:
            p_raw = np.clip(fit.model.predict_proba(x_in)[:, 1], 1e-5, 1.0 - 1e-5)
        sig0 = horizon_vol_scale(rows, h)
        # Physical statutory hurdle shift in log-odds space!
        h_shift = -1.85 * (hurdle / np.maximum(sig0, 1e-4))
        return np.clip(expit(fit.platt_a * logit(p_raw) + fit.platt_b + h_shift), 1e-6, 1.0 - 1e-6)

    # Economic return regression -> Student-t probability over physical hurdle!
    mu_raw = fit.model.predict(x_in) * fit.target_scale
    if fit.bear_shift > 0.0:
        mu_raw = mu_raw - fit.bear_shift * p_bear * (0.65 * fit.resid_sigma)
    reg_clim = (1.0 - p_bear) * fit.bull_clim + p_bear * fit.bear_clim
    mu = (1.0 - fit.clim_w) * mu_raw + fit.clim_w * reg_clim

    vol_now = rows.get('f_volatility_20', pd.Series(0.015, index=rows.index)).fillna(0.015).clip(0.004, 0.08).to_numpy(dtype=float)
    sig = np.maximum(fit.resid_sigma * (vol_now / 0.015) ** 0.5, 1e-4)
    total_hurdle = hurdle + fit.gamma_up * tick
    return _student_t_up_prob(mu, sig, total_hurdle, fit.scale_mult * fit.temp, fit.nu, 1.0)


def fit_specialist(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    ticker: str,
    horizon: int,
    test_start: pd.Timestamp,
    cfg: SpecialistConfig,
    actions_df: pd.DataFrame,
) -> SpecialistFit:
    """Strictly Fixed-10 causal fit for a single-stock specialist before test_start."""
    if ticker not in TRAINING_TICKERS:
        raise ValueError(f'Target ticker {ticker} must be inside immutable TRAINING_TICKERS!')
    for sib in cfg.use_sibling_tickers:
        if sib not in TRAINING_TICKERS:
            raise ValueError(f'Sibling ticker {sib} must be inside immutable TRAINING_TICKERS!')

    cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]'))
    pos = cal.get_loc(pd.Timestamp(test_start))
    use_tks = tuple(dict.fromkeys((ticker,) + tuple(cfg.use_sibling_tickers)))

    sub = frame.loc[frame['ticker'].isin(use_tks)].copy()
    sub['actual_return'] = sub[f'return_{horizon}']
    sub['target_date'] = sub[f'target_date_{horizon}']
    sub['label_available_at'] = sub[f'label_available_at_{horizon}']
    sub = sub.dropna(subset=['actual_return', 'target_date']).copy()

    # Exact statutory physical hurdle for every row (strictly PIT!)
    hurdle_all = np.zeros(len(sub), dtype=float)
    for tk in use_tks:
        m = sub['ticker'].eq(tk).to_numpy()
        if m.any():
            hurdle_all[m] = build_horizon_hurdle_series(sub.loc[m, 'date'], sub.loc[m, 'target_date'], tk, actions_df)
    sub['f_spec_hurdle'] = hurdle_all
    sub['econ_return'] = sub['actual_return'] + hurdle_all

    def _window(boundary_idx: int, count: int, target_only: bool = False):
        stop = boundary_idx - horizon
        start = max(0, stop - count)
        days = cal[start:stop]
        ok = sub['date'].isin(days) & mature_before(sub, cal[boundary_idx])
        if target_only:
            ok = ok & sub['ticker'].eq(ticker)
        return start, sub.loc[ok].sort_values(['date', 'ticker']).copy()

    cal_days = min(cfg.calibration_days, max(126, (pos - horizon) // 3))
    cal_start, cal_df = _window(pos, cal_days, target_only=True)
    _, train_df = _window(cal_start, cfg.training_days, target_only=(len(use_tks) == 1))

    # Sample weights: overlap uniqueness + sibling downweight + regime balance
    u_w = np.asarray(uniqueness(train_df[['date', 'ticker', 'target_date']], cal), dtype=float)
    sib_m = np.where(train_df['ticker'].eq(ticker).to_numpy(), 1.0, cfg.sibling_weight)
    base_sw = u_w * sib_m
    base_sw = base_sw / max(float(np.mean(base_sw)), 1e-8)

    r_econ = train_df['econ_return'].to_numpy(dtype=float)
    y_bin = train_df['actual_return'].gt(0.0).to_numpy(dtype=float)
    sw = _regime_weights(train_df, base_sw, y_bin) if cfg.regime_balanced else base_sw
    prior = float((np.dot(base_sw, y_bin) + 1.0) / (base_sw.sum() + 2.0))

    # Candidate feature selection strictly on target rows of train_df!
    cand_cols = get_specialist_candidate_cols(train_df, cfg.domain_mode)
    if cfg.family in ('direct_lgbm', 'direct_cat', 'regime_logit'):
        cand_cols = tuple(dict.fromkeys(list(cand_cols) + ['f_spec_hurdle']))
    t_only = train_df.loc[train_df['ticker'].eq(ticker)]
    sel_target = t_only['actual_return'].gt(0.0).to_numpy(dtype=float) if cfg.family in ('direct_lgbm', 'direct_cat', 'regime_logit') else t_only['econ_return'].to_numpy(dtype=float)
    sel_cols = _select_stable_features(t_only, sel_target, cand_cols, top_k=cfg.top_k_features, min_obs=max(60, len(t_only) // 5))
    if not sel_cols:
        sel_cols = _eligible_cols(train_df, cand_cols, 60)[:cfg.top_k_features]

    scaler = _Scaler.fit(train_df, sel_cols)
    x_tr = scaler.transform(train_df)
    x_cal = scaler.transform(cal_df)

    pca = None
    if cfg.family == 'econ_mlp':
        n_comp = min(18, x_tr.shape[1], max(4, len(x_tr) // 25))
        pca = PCA(n_components=n_comp, random_state=SEED).fit(x_tr)
        x_tr_m = pca.transform(x_tr)
    else:
        x_tr_m = x_tr

    # Bull vs Bear historical economic climatology on target train rows
    p_bear_tr = _causal_bear_prob(t_only, cfg.domain_mode)
    r_ec_t = np.clip(t_only['econ_return'].to_numpy(dtype=float), -0.25, 0.25)
    bull_clim = float(np.average(r_ec_t, weights=np.clip(1.0 - p_bear_tr, 0.05, 1.0)))
    bear_clim = min(float(np.average(r_ec_t, weights=np.clip(p_bear_tr, 0.05, 1.0))), min(0.0, bull_clim))

    mono = [SPEC_MONO_SIGNS.get(c, 0) if cfg.use_monotone else 0 for c in sel_cols]
    t_scale = max(float(np.sqrt(np.average(r_econ ** 2, weights=sw))), 0.005)
    y_std = np.clip(r_econ / t_scale, -5.0, 5.0)
    alpha_reg = max(40.0, 60.0 * math.sqrt(horizon) * max(1.0, x_tr_m.shape[1] / 20.0))

    if cfg.family == 'econ_huber':
        model = _fit_huber_or_ridge(x_tr_m, y_std, sw, alpha_reg)
    elif cfg.family == 'econ_gam':
        model = _SplineGAM.fit(x_tr_m, y_std, sw, alpha_reg)
    elif cfg.family in ('econ_mono_lgbm', 'multitask_lgbm'):
        model = _MonoLGBM.fit(x_tr_m, y_std, sw, mono, max_depth=3, n_est=110)
    elif cfg.family == 'econ_mono_cat':
        model = _MonoCatBoost.fit(x_tr_m, y_std, sw, mono, depth=4, iters=150)
    elif cfg.family == 'econ_mlp':
        model = _DeepSkipMLP.fit(x_tr_m, y_std, sw, alpha_reg)
    elif cfg.family == 'direct_lgbm':
        import lightgbm as lgb

        model = lgb.LGBMClassifier(
            objective='binary', n_estimators=130, learning_rate=0.03, max_depth=3, num_leaves=6,
            min_child_samples=max(25, len(x_tr_m) // 50), subsample=0.75, subsample_freq=1,
            colsample_bytree=0.65, reg_alpha=3.0, reg_lambda=25.0, monotone_constraints=mono,
            random_state=SEED, n_jobs=1, verbose=-1,
        ).fit(x_tr_m, y_bin.astype(int), sample_weight=sw)
    elif cfg.family == 'direct_cat':
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(
            loss_function='Logloss', iterations=150, learning_rate=0.035, depth=4, l2_leaf_reg=22.0,
            random_strength=1.5, monotone_constraints=mono, random_seed=SEED, thread_count=1,
            verbose=0, allow_writing_files=False,
        ).fit(x_tr_m, y_bin.astype(int), sample_weight=sw)
    elif cfg.family == 'regime_logit':
        pb_all = _causal_bear_prob(train_df, cfg.domain_mode)
        model = _RegimeSwitchedLogit.fit(x_tr_m, y_bin.astype(int), sw, pb_all)
    else:
        raise ValueError(f'Unknown specialist family: {cfg.family}')

    resid_sigma = 0.03
    if cfg.family not in ('direct_lgbm', 'direct_cat', 'regime_logit'):
        res = r_econ - model.predict(x_tr_m) * t_scale
        resid_sigma = max(float(np.sqrt(np.average(res ** 2, weights=sw))), 0.004 * math.sqrt(horizon))

    fit = SpecialistFit(
        ticker=ticker, horizon=horizon, config=cfg, cols=sel_cols, scaler=scaler, model=model,
        pca=pca, target_scale=t_scale, resid_sigma=resid_sigma, bull_clim=bull_clim, bear_clim=bear_clim, prior=prior,
    )

    # Multi-regime 504d Calibration strictly on target calibration rows!
    y_cal = cal_df['actual_return'].gt(0.0).to_numpy(dtype=float)
    h_cal = cal_df['f_spec_hurdle'].to_numpy(dtype=float)
    cal_u = np.asarray(uniqueness(cal_df[['date', 'ticker', 'target_date']], cal), dtype=float)
    cal_w = cal_u / max(float(np.mean(cal_u)), 1e-8)

    if cfg.family in ('direct_lgbm', 'direct_cat', 'regime_logit'):
        pb_cal = _causal_bear_prob(cal_df, cfg.domain_mode)
        p0 = fit.model.predict_proba_gated(x_cal, pb_cal) if cfg.family == 'regime_logit' else np.clip(fit.model.predict_proba(x_cal)[:, 1], 1e-5, 1.0 - 1e-5)
        raw_odds = logit(np.clip(p0, 1e-5, 1.0 - 1e-5))
        sig0 = horizon_vol_scale(cal_df, horizon)
        h_shift = -1.85 * (h_cal / np.maximum(sig0, 1e-4))

        def obj_p(params):
            a, b = params
            p = expit(a * raw_odds + b + h_shift)
            return float(np.average((p - y_cal) ** 2, weights=cal_w)) + 0.008 * ((a - 0.9) ** 2) + 0.008 * (b ** 2)

        rp = minimize(obj_p, [0.9, 0.0], method='L-BFGS-B', bounds=[(0.25, 2.2), (-0.8, 0.8)])
        fit.platt_a, fit.platt_b = float(rp.x[0]), float(rp.x[1])
        fit.cal_brier = float(np.mean((_spec_predict_prob(fit, cal_df, h_cal) - y_cal) ** 2))
        return fit

    # Calibrate Student-t scale, nu, bear_shift & clim_w on 504d multi-regime window
    tick_cal = cal_df.get('f_tick_pct', pd.Series(0.002, index=cal_df.index)).fillna(0.002).to_numpy(dtype=float)
    vol_cal = cal_df.get('f_volatility_20', pd.Series(0.015, index=cal_df.index)).fillna(0.015).clip(0.004, 0.08).to_numpy(dtype=float)
    sig_cal = np.maximum(fit.resid_sigma * (vol_cal / 0.015) ** 0.5, 1e-4)
    x_cal_m = pca.transform(x_cal) if pca is not None else x_cal
    mu_cal_base = model.predict(x_cal_m) * t_scale
    pb_cal = _causal_bear_prob(cal_df, cfg.domain_mode)
    reg_clim_cal = (1.0 - pb_cal) * bull_clim + pb_cal * bear_clim

    best = (np.inf, 1.0, 8.0, 0.0, 0.0)
    for nu in (5.0, 12.0, 100.0):
        for cw in tuple(w for w in (0.0, 0.12, 0.25) if w <= cfg.clim_cap + 1e-9):
            def obj_r(params):
                log_s, bs = params
                mu_e = (1.0 - cw) * (mu_cal_base - bs * pb_cal * (0.65 * resid_sigma)) + cw * reg_clim_cal
                p = _student_t_up_prob(mu_e, sig_cal, h_cal + 0.5 * tick_cal, math.exp(log_s), nu, 1.0)
                return float(np.average((p - y_cal) ** 2, weights=cal_w)) + 0.01 * (log_s ** 2) + 0.01 * (bs ** 2) + 0.0003 * cw
            rr = minimize(obj_r, [0.0, 0.0], method='L-BFGS-B', bounds=[(-0.6, 0.8), (0.0, 1.8)])
            if rr.fun < best[0]:
                best = (float(rr.fun), float(math.exp(rr.x[0])), nu, float(rr.x[1]), float(cw))
    _, fit.scale_mult, fit.nu, fit.bear_shift, fit.clim_w = best
    fit.cal_brier = float(np.mean((_spec_predict_prob(fit, cal_df, h_cal) - y_cal) ** 2))
    return fit


def predict_specialist(
    fit: SpecialistFit,
    rows: pd.DataFrame,
    actions_df: pd.DataFrame,
    *,
    ticker_override: str | None = None,
) -> pd.DataFrame:
    tk = ticker_override or fit.ticker
    h = fit.horizon
    td_col = f'target_date_{h}'
    hurdle = build_horizon_hurdle_series(rows['date'], rows[td_col], tk, actions_df) if td_col in rows.columns else np.zeros(len(rows))
    r_in = rows.copy()
    r_in['f_spec_hurdle'] = hurdle
    p = _spec_predict_prob(fit, r_in, hurdle)
    out = pd.DataFrame(
        dict(
            date=rows['date'].to_numpy(),
            ticker=rows['ticker'].to_numpy(),
            horizon=int(h),
            probability_up=np.clip(np.where(np.isfinite(p), p, fit.prior), 1e-6, 1.0 - 1e-6),
            threshold=0.5,
            hurdle=hurdle,
        )
    )
    ret_col = f'return_{h}'
    if ret_col in rows.columns:
        out['actual_return'] = rows[ret_col].to_numpy(dtype=float)
    if td_col in rows.columns:
        out['target_date'] = rows[td_col].to_numpy()
    return out


def build_specialist_catalog(
    domain_mode: str = 'financial',
    sibling_tickers: tuple[str, ...] = ('2891',),
) -> dict[str, SpecialistConfig]:
    """Return 9 diverse specialist architectures for exhaustive purged walk-forward competition."""
    return {
        'S1_Econ_Huber': SpecialistConfig(
            name='S1_Econ_Huber', family='econ_huber', domain_mode=domain_mode,
            training_days=1800, calibration_days=504, top_k_features=35, use_monotone=False,
        ),
        'S2_Econ_SplineGAM': SpecialistConfig(
            name='S2_Econ_SplineGAM', family='econ_gam', domain_mode=domain_mode,
            training_days=1800, calibration_days=504, top_k_features=35, use_monotone=False,
        ),
        'S3_Econ_MonoLGBM': SpecialistConfig(
            name='S3_Econ_MonoLGBM', family='econ_mono_lgbm', domain_mode=domain_mode,
            training_days=1800, calibration_days=504, top_k_features=45, use_monotone=True,
        ),
        'S4_Econ_MonoCatBoost': SpecialistConfig(
            name='S4_Econ_MonoCatBoost', family='econ_mono_cat', domain_mode=domain_mode,
            training_days=1800, calibration_days=504, top_k_features=45, use_monotone=True,
        ),
        'S5_Direct_MonoLGBM': SpecialistConfig(
            name='S5_Direct_MonoLGBM', family='direct_lgbm', domain_mode=domain_mode,
            training_days=1800, calibration_days=504, top_k_features=45, use_monotone=True,
        ),
        'S6_Direct_MonoCatBoost': SpecialistConfig(
            name='S6_Direct_MonoCatBoost', family='direct_cat', domain_mode=domain_mode,
            training_days=1800, calibration_days=504, top_k_features=45, use_monotone=True,
        ),
        'S7_Regime_Switched_Logit': SpecialistConfig(
            name='S7_Regime_Switched_Logit', family='regime_logit', domain_mode=domain_mode,
            training_days=1800, calibration_days=504, top_k_features=32, use_monotone=False,
        ),
        'S8_Econ_DeepSkipMLP': SpecialistConfig(
            name='S8_Econ_DeepSkipMLP', family='econ_mlp', domain_mode=domain_mode,
            training_days=1800, calibration_days=504, top_k_features=40, use_monotone=False,
        ),
        'S9_MultiTask_Sibling_LGBM': SpecialistConfig(
            name='S9_MultiTask_Sibling_LGBM', family='multitask_lgbm', domain_mode=domain_mode,
            training_days=1800, calibration_days=504, top_k_features=48, use_monotone=True,
            use_sibling_tickers=sibling_tickers, sibling_weight=0.50,
        ),
    }
