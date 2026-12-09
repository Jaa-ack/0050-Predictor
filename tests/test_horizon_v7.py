"""Unit & invariant tests for standalone twquant.horizon_v7 module."""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from twquant.horizon_v7 import (
    MKT_CYCLE_COLS,
    MKT_SPREADS_COLS,
    V7HorizonModel,
    V7MemberConfig,
    V7PyramidEnsemble,
    add_v7_features,
    compute_causal_exdiv_seasonality,
)
from twquant.universe import TRAINING_TICKERS


def _make_synthetic_panel(n_days: int = 240, extra_tickers: tuple[str, ...] = ('2882', '0050')) -> tuple[pd.DataFrame, pd.DatetimeIndex, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(20261209)
    cal = pd.bdate_range('2024-01-02', periods=n_days)
    tickers = list(TRAINING_TICKERS) + list(extra_tickers)

    # Synthetic global macro (UTC available strictly before 19:50 Taipei)
    g_rows = []
    for sym, base in [('^IRX', 4.5), ('^FVX', 4.0), ('^TNX', 4.2), ('^TYX', 4.6)]:
        vals = base + np.cumsum(rng.normal(0.0, 0.03, size=n_days))
        for d, v in zip(cal, vals, strict=True):
            avail = (pd.Timestamp(d).tz_localize('Asia/Taipei') + pd.Timedelta(hours=5)).tz_convert('UTC')
            g_rows.append({'symbol': sym, 'available_utc': avail, 'close': float(v)})
    global_macro = pd.DataFrame(g_rows)

    # Synthetic valuation & shareholding
    val_rows, fsh_rows, act_rows = [], [], []
    for tk in tickers:
        dy = np.clip(3.0 + np.cumsum(rng.normal(0.0, 0.05, size=n_days)), 0.5, 12.0)
        pbr = np.clip(1.5 + np.cumsum(rng.normal(0.0, 0.02, size=n_days)), 0.4, 8.0)
        fshr = np.clip(35.0 + np.cumsum(rng.normal(0.0, 0.15, size=n_days)), 5.0, 80.0)
        for d, dv, pv, fv in zip(cal, dy, pbr, fshr, strict=True):
            val_rows.append({'date': d, 'stock_id': tk, 'dividend_yield': float(dv), 'PBR': float(pv)})
            fsh_rows.append({'date': d, 'stock_id': tk, 'ForeignInvestmentSharesRatio': float(fv)})
        # Historical prior-year ex-div dates
        act_rows.append({'ex_date': pd.Timestamp('2023-07-10'), 'ticker': tk, 'drop_ratio': 0.04, 'kind': 'cash'})
        act_rows.append({'ex_date': pd.Timestamp('2024-07-12'), 'ticker': tk, 'drop_ratio': 0.045, 'kind': 'cash'})
    valuation_df = pd.DataFrame(val_rows)
    shareholding_df = pd.DataFrame(fsh_rows)
    actions_df = pd.DataFrame(act_rows)

    # Daily macro features shared across rows
    m_day = pd.DataFrame({
        'date': cal,
        'f_dom_yc_30_5': rng.normal(0.4, 0.2, size=n_days),
        'f_macro_term_spread': rng.normal(0.3, 0.2, size=n_days),
        'f_macro_m2_yoy': rng.normal(5.0, 1.0, size=n_days),
        'f_dom_us5y_lvl': rng.normal(4.0, 0.3, size=n_days),
        'f_dom_us10y_lvl': rng.normal(4.2, 0.3, size=n_days),
        'f_dom_usdtwd_ma60': rng.normal(0.0, 0.02, size=n_days),
        'f_dom_avgo_ma60': rng.normal(0.05, 0.08, size=n_days),
        'f_tx_term_spread': rng.normal(0.0, 0.005, size=n_days),
        'f_txo_skew_10d': rng.normal(0.05, 0.02, size=n_days),
        'f_fut_day_lead': rng.normal(0.0, 0.005, size=n_days),
        'f_fut_evening_open': rng.normal(0.0, 0.006, size=n_days),
        'f_fut_night_ret': rng.normal(0.0, 0.008, size=n_days),
        'f_fut_te_day_lead': rng.normal(0.0, 0.005, size=n_days),
        'f_fut_tf_day_lead': rng.normal(0.0, 0.004, size=n_days),
        'f_fut_te_minus_tx': rng.normal(0.0, 0.003, size=n_days),
        'f_us_smh_ret': rng.normal(0.0, 0.015, size=n_days),
        'f_us_tsm_ret': rng.normal(0.0, 0.018, size=n_days),
        'f_us_spy_ret': rng.normal(0.0, 0.010, size=n_days),
        'f_us_vix_chg': rng.normal(0.0, 0.05, size=n_days),
    })

    # Stock-level features and targets
    rows = []
    mkt_signal = rng.normal(0.002, 0.03, size=n_days)
    for tk in tickers:
        beta = 1.1 if tk in TRAINING_TICKERS[:5] else 0.7
        for i, d in enumerate(cal):
            row = {
                'date': d,
                'ticker': tk,
                'f_volatility_20': 0.02,
                'f_volatility_60': 0.02 + (0.005 if beta > 1 else 0.0),
                'f_intraday_vol_20': 0.018,
                'f_overnight_vol_60': 0.012,
                'f_beta_shrunk': beta,
                'f_beta_dn': beta * 1.05,
                'f_beta_overnight': beta * 0.95,
                'f_emb_aff_techfin': 0.8 if beta > 1 else -0.6,
                'f_tick_pct': 0.002,
                'f_close_pos': float(rng.uniform(0.0, 1.0)),
                'f_ret_1d': float(rng.normal(0.0, 0.015)),
                'f_overnight_1d': float(rng.normal(0.0, 0.01)),
                'f_inst_foreign_60d': float(rng.normal(0.0, 1.0)),
                'f_inst_foreign_20d': float(rng.normal(0.0, 1.0)),
                'f_inst_foreign_pos20': float(rng.uniform(0.0, 1.0)),
                'f_inst_total_20d': float(rng.normal(0.0, 1.0)),
                'f_inst_foreign_120d': float(rng.normal(0.0, 1.0)),
                'f_inst_foreign_10d': float(rng.normal(0.0, 1.0)),
                'f_inst_foreign_5d': float(rng.normal(0.0, 1.0)),
                'f_inst_trust_20d': float(rng.normal(0.0, 1.0)),
                'f_inst_dealer_20d': float(rng.normal(0.0, 1.0)),
                'f_sbl_net_flow_5d': float(rng.normal(0.0, 1.0)),
                'f_xsz_inst_foreign_60d': float(rng.normal(0.0, 1.0)),
                'f_xsz_inst_foreign_20d': float(rng.normal(0.0, 1.0)),
                'f_xsz_inst_foreign_pos20': float(rng.normal(0.0, 1.0)),
                'f_xsz_sbl_net_flow_5d': float(rng.normal(0.0, 1.0)),
            }
            for h in (1, 5, 10, 30):
                row[f'f_stat_hurdle_{h}'] = 0.04 if (h == 30 and d.month == 6 and d.day >= 20) else 0.0
                if i + h < n_days:
                    td = cal[i + h]
                    row[f'target_date_{h}'] = td
                    row[f'label_available_at_{h}'] = pd.Timestamp(td).tz_localize('Asia/Taipei') + pd.Timedelta(hours=9)
                    row[f'return_{h}'] = float(beta * mkt_signal[i] + rng.normal(0.0, 0.025) - row[f'f_stat_hurdle_{h}'])
                else:
                    row[f'target_date_{h}'] = pd.NaT
                    row[f'label_available_at_{h}'] = pd.NaT
                    row[f'return_{h}'] = np.nan
            rows.append(row)
    panel = pd.DataFrame(rows).merge(m_day, on='date', how='left')
    return panel, cal, global_macro, valuation_df, shareholding_df, actions_df


def test_v7_causal_prefix_invariance() -> None:
    """Truncating all data at a historical cutoff must yield identical V7 features for date <= cutoff."""
    panel, cal, gmacro, val_df, fsh_df, act_df = _make_synthetic_panel(n_days=220)
    cutoff = cal[160]
    cut_utc = (pd.Timestamp(cutoff).tz_localize('Asia/Taipei') + pd.Timedelta(hours=19, minutes=50)).tz_convert('UTC')

    full_feat = add_v7_features(
        panel, global_macro_df=gmacro, valuation_df=val_df, shareholding_df=fsh_df, actions_df=act_df,
    )
    pref_feat = add_v7_features(
        panel.loc[panel['date'] <= cutoff].copy(),
        global_macro_df=gmacro.loc[gmacro['available_utc'] <= cut_utc].copy(),
        valuation_df=val_df.loc[val_df['date'] <= cutoff].copy(),
        shareholding_df=fsh_df.loc[fsh_df['date'] <= cutoff].copy(),
        actions_df=act_df.loc[act_df['ex_date'] <= cutoff + pd.Timedelta(days=16)].copy(),
    )

    f_sub = full_feat.loc[full_feat['date'] <= cutoff].sort_values(['date', 'ticker']).reset_index(drop=True)
    p_sub = pref_feat.sort_values(['date', 'ticker']).reset_index(drop=True)
    v7_cols = [
        c for c in p_sub.columns
        if c.startswith(('f_dom_yc_', 'f_v7_', 'f_xsz_', 'f_causal_exdiv_season30', 'f_stat_hurdle_'))
        or c.endswith(('_rz504', '_d60'))
    ]
    assert len(v7_cols) >= 20
    for c in v7_cols:
        a = f_sub[c].to_numpy(dtype=float)
        b = p_sub[c].to_numpy(dtype=float)
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True, err_msg=f'Causal prefix mismatch on {c}')


def test_v7_strict_t1_lag_and_prior_year_seasonality() -> None:
    """Same-day T valuation/shareholding and same-year ex-div dates must NOT leak into day T."""
    panel, cal, gmacro, val_df, fsh_df, act_df = _make_synthetic_panel(n_days=180)
    target_day = cal[140]

    base = add_v7_features(panel, global_macro_df=gmacro, valuation_df=val_df, shareholding_df=fsh_df, actions_df=act_df)

    # Perturb ONLY target_day's valuation & shareholding
    val_p = val_df.copy()
    val_p.loc[val_p['date'] == target_day, ['dividend_yield', 'PBR']] = 999.0
    fsh_p = fsh_df.copy()
    fsh_p.loc[fsh_p['date'] == target_day, 'ForeignInvestmentSharesRatio'] = 99.0

    # Add a huge future ex-div in the SAME calendar year as target_day
    act_p = pd.concat([
        act_df,
        pd.DataFrame([{'ex_date': target_day + pd.Timedelta(days=10), 'ticker': TRAINING_TICKERS[0], 'drop_ratio': 0.14, 'kind': 'cash'}]),
    ], ignore_index=True)

    pert = add_v7_features(panel, global_macro_df=gmacro, valuation_df=val_p, shareholding_df=fsh_p, actions_df=act_p)

    b_day = base.loc[base['date'] == target_day].sort_values('ticker')
    p_day = pert.loc[pert['date'] == target_day].sort_values('ticker')
    for c in ('f_v7_dy_t1', 'f_v7_pbr_t1', 'f_v7_fshr_t1', 'f_v7_fshr_chg60', 'f_causal_exdiv_season30'):
        np.testing.assert_allclose(
            b_day[c].to_numpy(dtype=float),
            p_day[c].to_numpy(dtype=float),
            rtol=0.0, atol=0.0, equal_nan=True,
            err_msg=f'Same-day or same-year leakage detected in {c}',
        )


def test_v7_external_stock_perturbation_isolation() -> None:
    """Perturbing external (non-Fixed-10) stocks by 50x must have ZERO effect on Fixed-10 features or fitted model."""
    panel, cal, gmacro, val_df, fsh_df, act_df = _make_synthetic_panel(n_days=220, extra_tickers=('2882', '0050', 'IX0001'))
    as_of = cal[180]

    base_feat = add_v7_features(panel, global_macro_df=gmacro, valuation_df=val_df, shareholding_df=fsh_df, actions_df=act_df)

    # Wildly perturb external tickers across panel, valuation, shareholding
    panel_p = panel.copy()
    ext_m = ~panel_p['ticker'].isin(TRAINING_TICKERS)
    for col in ('f_inst_total_20d', 'f_inst_foreign_120d', 'f_inst_foreign_10d', 'f_inst_trust_20d', 'f_inst_dealer_20d', 'return_30', 'return_10', 'return_5'):
        panel_p.loc[ext_m, col] = panel_p.loc[ext_m, col] * 50.0 + 17.3
    val_p = val_df.copy()
    val_p.loc[~val_p['stock_id'].isin(TRAINING_TICKERS), ['dividend_yield', 'PBR']] = 888.0
    fsh_p = fsh_df.copy()
    fsh_p.loc[~fsh_p['stock_id'].isin(TRAINING_TICKERS), 'ForeignInvestmentSharesRatio'] = 99.9

    pert_feat = add_v7_features(panel_p, global_macro_df=gmacro, valuation_df=val_p, shareholding_df=fsh_p, actions_df=act_df)

    # 1. Fixed-10 features must be bit-for-bit identical (max_abs_diff == 0.0)
    b_f10 = base_feat.loc[base_feat['ticker'].isin(TRAINING_TICKERS)].sort_values(['date', 'ticker']).reset_index(drop=True)
    p_f10 = pert_feat.loc[pert_feat['ticker'].isin(TRAINING_TICKERS)].sort_values(['date', 'ticker']).reset_index(drop=True)
    num_cols = [c for c in b_f10.columns if c.startswith('f_') and pd.api.types.is_numeric_dtype(b_f10[c])]
    for c in num_cols:
        np.testing.assert_allclose(
            b_f10[c].to_numpy(dtype=float),
            p_f10[c].to_numpy(dtype=float),
            rtol=0.0, atol=0.0, equal_nan=True,
            err_msg=f'External stock leaked into Fixed-10 feature {c}',
        )

    # 2. Fitted V7 model predictions on Fixed-10 holdout must be bit-for-bit identical!
    cfg = V7MemberConfig(name='test_m1', horizon=30, macro_cols=MKT_CYCLE_COLS, engines=('et', 'cb', 'hgb', 'reg'))
    m_base = V7HorizonModel.fit(base_feat, cal, as_of, cfg)
    m_pert = V7HorizonModel.fit(pert_feat, cal, as_of, cfg)
    eval_f10 = base_feat.loc[base_feat['ticker'].isin(TRAINING_TICKERS) & (base_feat['date'] >= as_of)].copy()
    pb = m_base.predict_proba(eval_f10)
    pp = m_pert.predict_proba(eval_f10)
    np.testing.assert_allclose(pb, pp, rtol=0.0, atol=0.0)


def test_v7_bear_vuln_non_positive_and_four_horizons_end_to_end() -> None:
    """Verify _val_bear_vuln <= 0 always and end-to-end V7 fit/predict works across T+1, T+5, T+10, T+30."""
    panel, cal, gmacro, val_df, fsh_df, act_df = _make_synthetic_panel(n_days=220)
    feat = add_v7_features(panel, global_macro_df=gmacro, valuation_df=val_df, shareholding_df=fsh_df, actions_df=act_df)
    as_of = cal[180]
    ev = feat.loc[feat['date'] >= as_of].copy()

    # Check non-positive BearVuln invariant explicitly
    cfg30 = V7MemberConfig(name='check_bv', horizon=30, macro_cols=MKT_SPREADS_COLS, engines=('et',))
    m30 = V7HorizonModel.fit(feat, cal, as_of, cfg30)
    guides = {k: b.predict_logit(ev) for k, b in m30.guides.items()}
    s2_df = m30._build_stage2_frame(ev, guides)
    bv = s2_df['_val_bear_vuln'].to_numpy(dtype=float)
    zm = guides['_p_mkt_h30']
    assert np.all(bv <= 0.0 + 1e-15)
    if np.any(zm >= 0.0):
        assert np.allclose(bv[zm >= 0.0], 0.0, atol=1e-15)

    # End-to-end 4 horizons (full ensemble on T+30, single/ensemble on T+1, T+5, T+10)
    for h in (1, 5, 10, 30):
        ens = V7PyramidEnsemble.fit(feat, cal, as_of, horizon=h)
        preds = ens.predict_proba(ev)
        assert len(preds) == len(ev)
        assert np.all(np.isfinite(preds))
        assert np.all((preds > 0.0) & (preds < 1.0))


class TestHorizonV7(unittest.TestCase):
    def test_causal_prefix(self) -> None:
        test_v7_causal_prefix_invariance()

    def test_strict_t1_and_seasonality(self) -> None:
        test_v7_strict_t1_lag_and_prior_year_seasonality()

    def test_external_isolation(self) -> None:
        test_v7_external_stock_perturbation_isolation()

    def test_bear_vuln_and_four_horizons(self) -> None:
        test_v7_bear_vuln_non_positive_and_four_horizons_end_to_end()


if __name__ == '__main__':
    unittest.main()
