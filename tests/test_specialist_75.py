"""Unit tests for the single-stock >=75% specialist engine (strict PIT causality & Fixed-10 isolation)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from twquant.horizon_v5 import add_v5_goal_interactions
from twquant.horizon_v5_opt import add_v5_features
from twquant.opening_horizons import build_targets
from twquant.specialist_75 import (
    SpecialistConfig,
    add_specialist_stock_features,
    build_full_statutory_actions,
    build_global_domain_macro_features,
    build_horizon_hurdle_series,
    build_valuation_shareholding_features,
    fit_specialist,
    predict_specialist,
)
from twquant.universe import TRAINING_TICKERS


def _synth_specialist_fixture(n_days: int = 340):
    rng = np.random.default_rng(77)
    cal = pd.bdate_range('2024-01-02', periods=n_days)
    tickers = list(TRAINING_TICKERS) + ['9999']
    p_rows, per_rows, fs_rows = [], [], []
    mkt = rng.normal(0.0005, 0.01, size=n_days)
    mkt[150:200] -= 0.005
    for tk in tickers:
        r = mkt + rng.normal(0.0, 0.01, size=n_days)
        c = 80.0 * np.exp(np.cumsum(r))
        o = c * np.exp(rng.normal(0.0, 0.003, size=n_days))
        hi = np.maximum(o, c) * (1.0 + rng.uniform(0.001, 0.012, size=n_days))
        lo = np.minimum(o, c) * (1.0 - rng.uniform(0.001, 0.012, size=n_days))
        v = rng.uniform(5e6, 2e7, size=n_days)
        p_rows.append(
            pd.DataFrame(
                dict(
                    date=cal, ticker=tk, open=o, high=hi, low=lo, close=c, adj_close=c, volume=v,
                    available_at=cal.tz_localize('Asia/Taipei') + pd.Timedelta(hours=16, minutes=30),
                )
            )
        )
        per_rows.append(
            pd.DataFrame(dict(date=cal, stock_id=tk, PBR=rng.uniform(1.0, 1.8, size=n_days), PER=rng.uniform(10, 20, size=n_days), dividend_yield=rng.uniform(3.0, 6.0, size=n_days)))
        )
        fs_rows.append(
            pd.DataFrame(dict(date=cal, stock_id=tk, ForeignInvestmentSharesRatio=rng.uniform(25.0, 35.0, size=n_days)))
        )
    prices = pd.concat(p_rows, ignore_index=True)
    per_df = pd.concat(per_rows, ignore_index=True)
    fs_df = pd.concat(fs_rows, ignore_index=True)

    m_rows = []
    for sym in ('TLT', 'LQD', 'HYG', '^TNX', '^IRX', 'TWD=X', 'KIE', 'XLF', '8750.T', 'NVDA'):
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=n_days)))
        avail_utc = (cal.tz_localize('Asia/Taipei') + pd.Timedelta(hours=6)).tz_convert('UTC')
        m_rows.append(pd.DataFrame(dict(symbol=sym, bar_date=cal, available_utc=avail_utc, close=px, adj_close=px)))
    macro_df = pd.concat(m_rows, ignore_index=True)
    div_df = pd.DataFrame([dict(date=cal[min(280, n_days - 10)], stock_id='2881', before_price=100.0, after_price=95.0, stock_or_cache_dividend='息')])
    return prices, cal, per_df, fs_df, macro_df, div_df


def test_specialist_features_causal_prefix_t1_lag_and_fixed10_isolation():
    prices, cal, per_df, fs_df, macro_df, div_df = _synth_specialist_fixture(140)
    tks = sorted(prices['ticker'].unique())

    dm_full = build_global_domain_macro_features(macro_df, cal)
    vf_full = build_valuation_shareholding_features(per_df, fs_df, cal, tks)
    base_full = add_v5_goal_interactions(add_v5_features(prices, cal), prices, cal)
    full = add_specialist_stock_features(base_full, prices, cal, domain_macro=dm_full, val_fshare=vf_full)
    fcols = [c for c in full.columns if c.startswith(('f_dom_', 'f_val_', 'f_fshare_', 'f_spec_'))]

    # 1. Prefix invariance at day 95
    cut = cal[95]
    p_c = prices.loc[prices['date'] <= cut].copy()
    cal_c = cal[cal <= cut]
    dm_c = build_global_domain_macro_features(macro_df.loc[macro_df['bar_date'] <= cut], cal_c)
    vf_c = build_valuation_shareholding_features(per_df.loc[per_df['date'] <= cut], fs_df.loc[fs_df['date'] <= cut], cal_c, tks)
    pref = add_specialist_stock_features(add_v5_goal_interactions(add_v5_features(p_c, cal_c), p_c, cal_c), p_c, cal_c, domain_macro=dm_c, val_fshare=vf_c)

    a = full.loc[full['date'] <= cut].set_index(['date', 'ticker']).sort_index()[fcols].to_numpy(dtype=float)
    b = pref.set_index(['date', 'ticker']).sort_index()[fcols].to_numpy(dtype=float)
    assert np.isclose(a, b, atol=1e-12, rtol=1e-10, equal_nan=True).all()

    # 2. Strict T-1 lag on valuation & foreign shareholding (changing last day must NOT change last day's features!)
    per_mod = per_df.copy()
    per_mod.loc[per_mod['date'].eq(cal[-1]), ['PBR', 'dividend_yield']] = 99.0
    fs_mod = fs_df.copy()
    fs_mod.loc[fs_mod['date'].eq(cal[-1]), 'ForeignInvestmentSharesRatio'] = 99.0
    vf_mod = build_valuation_shareholding_features(per_mod, fs_mod, cal, tks)
    vcols = [c for c in vf_full.columns if c.startswith(('f_val_', 'f_fshare_'))]
    assert np.isclose(
        vf_full.loc[vf_full['date'].eq(cal[-1]), vcols].to_numpy(dtype=float),
        vf_mod.loc[vf_mod['date'].eq(cal[-1]), vcols].to_numpy(dtype=float),
        atol=1e-12, equal_nan=True,
    ).all()

    # 3. External-stock perturbation isolation (9999 x 25 must NOT change Fixed-10 features!)
    pert_p = prices.copy()
    pert_p.loc[pert_p['ticker'].eq('9999'), ['open', 'high', 'low', 'close']] *= 25.0
    pert = add_specialist_stock_features(add_v5_goal_interactions(add_v5_features(pert_p, cal), pert_p, cal), pert_p, cal, domain_macro=dm_full, val_fshare=vf_full)
    fa = full.loc[full['ticker'].isin(TRAINING_TICKERS)].set_index(['date', 'ticker']).sort_index()[fcols].to_numpy(dtype=float)
    fb = pert.loc[pert['ticker'].isin(TRAINING_TICKERS)].set_index(['date', 'ticker']).sort_index()[fcols].to_numpy(dtype=float)
    assert float(np.nanmax(np.abs(np.nan_to_num(fa - fb, nan=0.0)))) <= 1e-12


def test_statutory_hurdle_lead_and_specialist_end_to_end():
    prices, cal, per_df, fs_df, macro_df, div_df = _synth_specialist_fixture(340)
    tks = sorted(prices['ticker'].unique())
    actions = build_full_statutory_actions(div_df)

    # Hurdle lead check: ex_date = cal[280]; anchor cal[275] (7 cal days before) -> 0.05; anchor cal[250] (>16 cal days) -> 0.0
    h_vals = build_horizon_hurdle_series(pd.Series([cal[275], cal[250]]), pd.Series([cal[285], cal[285]]), '2881', actions, announce_lead_days=16)
    assert np.isclose(h_vals[0], 0.05)
    assert np.isclose(h_vals[1], 0.0)

    dm = build_global_domain_macro_features(macro_df, cal)
    vf = build_valuation_shareholding_features(per_df, fs_df, cal, tks)
    panel = add_specialist_stock_features(add_v5_goal_interactions(add_v5_features(prices, cal), prices, cal), prices, cal, domain_macro=dm, val_fshare=vf)
    targets = build_targets(prices, cal, tks)
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

    test_start = cal[300]
    test_rows = frame.loc[frame['date'].ge(test_start) & frame['ticker'].eq('2881')].copy()

    for fam in ('econ_huber', 'econ_gam', 'regime_logit', 'econ_mlp'):
        cfg = SpecialistConfig(
            name=f't_{fam}', family=fam, domain_mode='financial',
            training_days=200, calibration_days=70, top_k_features=16,
            use_sibling_tickers=('2891',),
        )
        fit = fit_specialist(frame, cal, '2881', 10, test_start, cfg, actions)
        pred = predict_specialist(fit, test_rows, actions)
        assert len(pred) == len(test_rows)
        assert pred['probability_up'].notna().all()
        assert pred['probability_up'].between(1e-6, 1.0 - 1e-6).all()

    from twquant.specialist_decoupled import (
        DecoupledSpecConfig,
        fit_decoupled_specialist,
        predict_decoupled_specialist,
    )
    for fam in ('spline_gam', 'huber_dro', 'emb_knn'):
        dcfg = DecoupledSpecConfig(
            name=f'td_{fam}', family=fam, domain_mode='financial',
            training_days=200, calibration_days=70, min_feature_days=30,
        )
        dfit = fit_decoupled_specialist(frame, cal, '2881', 10, test_start, dcfg, actions)
        dpred = predict_decoupled_specialist(dfit, test_rows, actions)
        assert len(dpred) == len(test_rows)
        assert dpred['probability_up'].notna().all()
        assert dpred['probability_up'].between(1e-6, 1.0 - 1e-6).all()
