"""Standalone V3 portable JSON model, pure-numpy inference, and live public feed parsers.

Enables zero-pickle, cross-Python-version (3.11 <-> 3.14) bit-for-bit exact
deployment of the dev-selected V3 multi-horizon optimal strategy on the paper VM,
completely independent of V1 and V2.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
import re

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtr, stdtr

from .horizon_structural import (
    FIXED_TECH,
    apply_log_odds_pool,
    horizon_vol_scale,
)
from .horizon_structural_combo import (
    ComboSuite,
    _ComboHorizonFit,
    _beta_col_for,
    add_combo_features,
)
from .opening_horizons import HORIZONS
from .universe import TRAINING_TICKERS


V3_TASK = '2000_future_open_above_anchor_close_v3'
V3_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Portable Pure-JSON Model Export & Exact Numpy/Scipy Inference
# ---------------------------------------------------------------------------

def _export_scaler(scaler) -> dict | None:
    if scaler is None:
        return None
    return dict(
        columns=list(scaler.columns),
        low=[float(x) for x in scaler.low],
        high=[float(x) for x in scaler.high],
        median=[float(x) for x in scaler.median],
        center=[float(x) for x in scaler.robust.center_],
        scale=[float(x) for x in scaler.robust.scale_],
    )


def _export_linear(model) -> dict | None:
    if model is None:
        return None
    return dict(
        coef=[float(x) for x in np.asarray(model.coef_, dtype=float).ravel()],
        intercept=float(np.asarray(model.intercept_, dtype=float).ravel()[0]),
    )


def _export_rff(rff) -> dict | None:
    if rff is None:
        return None
    return dict(
        weights=[[float(v) for v in row] for row in rff.weights],
        bias=[float(x) for x in rff.bias],
        ridge=_export_linear(rff.ridge),
    )


def _export_horizon_fit(fit: _ComboHorizonFit) -> dict:
    return dict(
        horizon=int(fit.horizon),
        config=dict(fit.config.__dict__),
        prior=float(fit.prior),
        mkt_scaler=_export_scaler(fit.mkt_scaler),
        mkt_model=_export_linear(fit.mkt_model),
        sec_model=_export_linear(fit.sec_model),
        mkt_target_scale=float(fit.mkt_target_scale),
        sec_target_scale=float(fit.sec_target_scale),
        mkt_sigma=float(fit.mkt_sigma),
        sec_sigma=float(fit.sec_sigma),
        mkt_vol_med=float(fit.mkt_vol_med),
        stock_scaler=_export_scaler(fit.stock_scaler),
        stock_model=_export_linear(fit.stock_model),
        stock_rff_model=_export_rff(fit.stock_rff_model),
        rff_weight=float(fit.rff_weight),
        scale_scaler=_export_scaler(fit.scale_scaler),
        stock_scale_model=_export_linear(fit.stock_scale_model),
        stock_sigma=float(fit.stock_sigma),
        quantiles=[float(x) for x in fit.quantiles] if fit.quantiles is not None else None,
        quantile_models=[_export_linear(m) for m in fit.quantile_models] if fit.quantile_models else [],
        gamma_up=float(fit.gamma_up),
        gamma_dn=float(fit.gamma_dn),
        scale_mult=float(fit.scale_mult),
        nu=float(fit.nu),
        mu_shift=float(fit.mu_shift),
        downside_kappa=float(fit.downside_kappa),
        stress_vol_boost=float(fit.stress_vol_boost),
        temperature=float(fit.temperature),
        climatology_w=float(fit.climatology_w),
        climatology_mu=float(fit.climatology_mu),
        prior_shift_kappa=float(fit.prior_shift_kappa),
        threshold=float(fit.threshold),
        leg_mu_weight=float(fit.leg_mu_weight),
    )


def _export_leg(leg: dict) -> dict:
    return dict(
        span=int(leg['span']),
        scaler=_export_scaler(leg['scaler']),
        model=_export_linear(leg['model']),
    )


def export_portable_v3(
    members_by_horizon: dict[int, list[tuple[str, ComboSuite, float]]],
    *,
    metadata: dict | None = None,
) -> dict:
    """Serialize per-horizon V3 experts & BIN weights into pure JSON (zero pickle)."""
    horizons_out = {}
    for h in HORIZONS:
        entries = members_by_horizon[h]
        weights = np.asarray([float(w) for _, _, w in entries], dtype=float)
        if len(weights) == 0 or np.any(weights < 0.0) or float(weights.sum()) <= 0.0:
            raise ValueError(f'Invalid V3 ensemble weights for horizon {h}')
        weights = weights / weights.sum()
        exported_members = []
        for (name, suite, _), w_norm in zip(entries, weights, strict=True):
            fit_h = suite.horizons[h]
            member_doc = dict(
                name=str(name),
                weight=float(w_norm),
                fit=_export_horizon_fit(fit_h),
                path_h1=None,
                path_legs={},
            )
            if (
                suite.config.reconciliation == 'path_reconciled'
                and fit_h.config.formulation != 'quantile_crps'
                and h > 1
                and fit_h.leg_mu_weight > 0.0
            ):
                member_doc['path_h1'] = _export_horizon_fit(suite.horizons[1])
                legs_needed = [(1, 5)] if h == 5 else [(1, 5), (5, 10)] if h == 10 else [(1, 5), (5, 10), (10, 30)]
                for pair in legs_needed:
                    if pair in suite.leg_models:
                        member_doc['path_legs'][f'{pair[0]}_{pair[1]}'] = _export_leg(suite.leg_models[pair])
            exported_members.append(member_doc)
        horizons_out[str(h)] = dict(
            horizon=int(h),
            threshold=0.5,
            members=exported_members,
        )
    return dict(
        schema_version=V3_SCHEMA_VERSION,
        task=V3_TASK,
        trained_on=list(TRAINING_TICKERS),
        metadata=dict(metadata or {}),
        horizons=horizons_out,
    )


def _apply_scaler(sc: dict, frame: pd.DataFrame) -> np.ndarray:
    cols = sc['columns']
    arr = frame.reindex(columns=cols).to_numpy(dtype=float)
    low = np.asarray(sc['low'], dtype=float)
    high = np.asarray(sc['high'], dtype=float)
    med = np.asarray(sc['median'], dtype=float)
    center = np.asarray(sc['center'], dtype=float)
    scale = np.asarray(sc['scale'], dtype=float)
    clipped = np.clip(arr, low, high)
    filled = np.where(np.isfinite(clipped), clipped, med)
    scaled = np.clip((filled - center) / scale, -8.0, 8.0)
    return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)


def _apply_linear(lin: dict, x: np.ndarray) -> np.ndarray:
    coef = np.asarray(lin['coef'], dtype=float)
    return x @ coef + float(lin['intercept'])


def _apply_rff(rff: dict, x: np.ndarray) -> np.ndarray:
    w = np.asarray(rff['weights'], dtype=float)
    b = np.asarray(rff['bias'], dtype=float)
    z = math.sqrt(2.0 / w.shape[1]) * np.cos(x @ w + b)
    return _apply_linear(rff['ridge'], np.column_stack([x, z]))


def _portable_raw_moments(fit_doc: dict, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    h = int(fit_doc['horizon'])
    cfg = fit_doc['config']
    sigma0 = horizon_vol_scale(rows, h)
    beta_col = 'f_beta_overnight_stab' if (h == 1 and cfg.get('use_hetero_weak')) else ('f_beta_overnight' if h == 1 else 'f_beta_shrunk')
    beta_m = rows.get(beta_col, pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
    beta_s = rows.get('f_beta_sector', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)

    if fit_doc['mkt_scaler'] is not None and fit_doc['mkt_model'] is not None:
        xm = _apply_scaler(fit_doc['mkt_scaler'], rows)
        mu_m = _apply_linear(fit_doc['mkt_model'], xm) * float(fit_doc['mkt_target_scale'])
        mu_s = (_apply_linear(fit_doc['sec_model'], xm) * float(fit_doc['sec_target_scale'])) if fit_doc['sec_model'] is not None else np.zeros(len(rows))
    else:
        mu_m = np.zeros(len(rows))
        mu_s = np.zeros(len(rows))

    vol_med = float(fit_doc['mkt_vol_med'])
    mkt_vol_now = rows.get('f_market_vol_20', pd.Series(vol_med, index=rows.index)).fillna(vol_med).to_numpy(dtype=float)
    vol_ratio = np.clip(mkt_vol_now / max(vol_med, 1e-4), 0.55, 2.2)
    sig_m = float(fit_doc['mkt_sigma']) * vol_ratio
    sig_s = float(fit_doc['sec_sigma']) * vol_ratio

    if cfg.get('use_downside_regime'):
        stress = rows.get('f_mkt_stress_index', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 4.0).to_numpy(dtype=float)
        dk = float(fit_doc['downside_kappa'])
        sv = float(fit_doc['stress_vol_boost'])
        if dk > 0.0:
            mu_m = mu_m - dk * stress * (0.35 * float(fit_doc['mkt_sigma']))
        if sv > 0.0:
            sig_m = sig_m * (1.0 + sv * stress * 0.25)

    if fit_doc['stock_scaler'] is not None and fit_doc['stock_model'] is not None:
        xs = _apply_scaler(fit_doc['stock_scaler'], rows)
        mu_z = _apply_linear(fit_doc['stock_model'], xs)
        rw = float(fit_doc['rff_weight'])
        if fit_doc['stock_rff_model'] is not None and rw > 0.0:
            mu_z = (1.0 - rw) * mu_z + rw * _apply_rff(fit_doc['stock_rff_model'], xs)
        if fit_doc['stock_scale_model'] is not None and fit_doc['scale_scaler'] is not None:
            xscale = _apply_scaler(fit_doc['scale_scaler'], rows)
            log_v = np.clip(_apply_linear(fit_doc['stock_scale_model'], xscale), -1.4, 1.4)
            sig_z = float(fit_doc['stock_sigma']) * np.exp(0.5 * log_v)
        else:
            sig_z = np.full(len(rows), float(fit_doc['stock_sigma']))
    else:
        mu_z = np.zeros(len(rows))
        sig_z = np.full(len(rows), float(fit_doc['stock_sigma']))

    mu = beta_m * mu_m + beta_s * mu_s + sigma0 * mu_z + float(fit_doc['mu_shift']) * sigma0
    sig_e = sigma0 * sig_z
    sig = np.sqrt((beta_m * sig_m) ** 2 + (beta_s * sig_s) ** 2 + sig_e ** 2)
    return mu, np.maximum(sig, 1e-4)


def _portable_student_t_prob(mu: np.ndarray, sig: np.ndarray, hurdle: np.ndarray, scale_mult: float, nu: float) -> np.ndarray:
    s = np.maximum(sig * scale_mult, 1e-5)
    z = (hurdle - mu) / s
    cdf = ndtr(z) if nu >= 80.0 else stdtr(nu, z)
    return np.clip(1.0 - cdf, 1e-6, 1.0 - 1e-6)


def _predict_portable_member(member_doc: dict, rows: pd.DataFrame, cash_arr: np.ndarray) -> np.ndarray:
    fit_doc = member_doc['fit']
    h = int(fit_doc['horizon'])
    cfg = fit_doc['config']
    tick = rows.get('f_tick_pct', pd.Series(0.002, index=rows.index)).fillna(0.002).to_numpy(dtype=float)
    hurdle = cash_arr + (float(fit_doc['gamma_up']) * tick if cfg.get('use_tick_hurdle', True) else 0.0)

    if cfg.get('formulation') == 'quantile_crps' and fit_doc['quantile_models'] and fit_doc['stock_scaler'] is not None:
        sigma0 = horizon_vol_scale(rows, h)
        xs = _apply_scaler(fit_doc['stock_scaler'], rows)
        q_z = np.sort(np.column_stack([_apply_linear(m, xs) for m in fit_doc['quantile_models']]), axis=1)
        beta_col = 'f_beta_overnight_stab' if (h == 1 and cfg.get('use_hetero_weak')) else ('f_beta_overnight' if h == 1 else 'f_beta_shrunk')
        bm = rows.get(beta_col, pd.Series(1.0, index=rows.index)).fillna(1.0).clip(0.0, 2.2).to_numpy(dtype=float)
        bs = rows.get('f_beta_sector', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(-1.5, 1.5).to_numpy(dtype=float)
        if fit_doc['mkt_scaler'] is not None and fit_doc['mkt_model'] is not None:
            xm = _apply_scaler(fit_doc['mkt_scaler'], rows)
            mu_m = _apply_linear(fit_doc['mkt_model'], xm) * float(fit_doc['mkt_target_scale'])
            mu_s = (_apply_linear(fit_doc['sec_model'], xm) * float(fit_doc['sec_target_scale'])) if fit_doc['sec_model'] is not None else np.zeros(len(rows))
            if cfg.get('use_downside_regime') and float(fit_doc['downside_kappa']) > 0.0:
                stress = rows.get('f_mkt_stress_index', pd.Series(0.0, index=rows.index)).fillna(0.0).clip(0.0, 4.0).to_numpy(dtype=float)
                mu_m = mu_m - float(fit_doc['downside_kappa']) * stress * (0.35 * float(fit_doc['mkt_sigma']))
            shift = bm * mu_m + bs * mu_s
        else:
            shift = np.zeros(len(rows))
        q_ret = shift[:, None] + q_z * sigma0[:, None]
        qs = np.asarray(fit_doc['quantiles'], dtype=float)
        p_raw = np.array([1.0 - np.interp(h_i, q_i, qs, left=0.02, right=0.98) for h_i, q_i in zip(hurdle, q_ret, strict=True)])
        p_raw = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
        if cfg.get('calibration') != 'raw_half':
            p_temp = expit(logit(p_raw) / float(fit_doc['temperature']))
            p_cal = (1.0 - float(fit_doc['climatology_w'])) * p_temp + float(fit_doc['climatology_w']) * float(fit_doc['prior'])
        else:
            p_cal = p_raw
        return np.clip(np.where(np.isfinite(p_cal), p_cal, float(fit_doc['prior'])), 1e-6, 1.0 - 1e-6)

    mu_raw, sig = _portable_raw_moments(fit_doc, rows)
    mu = mu_raw
    leg_w = float(fit_doc['leg_mu_weight'])
    if cfg.get('reconciliation') == 'path_reconciled' and h > 1 and leg_w > 0.0 and member_doc.get('path_h1') is not None:
        mu1, _ = _portable_raw_moments(member_doc['path_h1'], rows)
        total = mu1.copy()
        legs = [(1, 5)] if h == 5 else [(1, 5), (5, 10)] if h == 10 else [(1, 5), (5, 10), (10, 30)]
        for a, b in legs:
            leg_doc = member_doc.get('path_legs', {}).get(f'{a}_{b}')
            if leg_doc is not None:
                z = _apply_linear(leg_doc['model'], _apply_scaler(leg_doc['scaler'], rows))
                total = (1.0 + total) * (1.0 + z * horizon_vol_scale(rows, int(leg_doc['span']))) - 1.0
        mu = (1.0 - leg_w) * mu_raw + leg_w * total

    if cfg.get('calibration') != 'raw_half':
        cw = float(fit_doc['climatology_w'])
        mu = (1.0 - cw) * mu + cw * float(fit_doc['climatology_mu'])
    p_cal = _portable_student_t_prob(mu, sig, hurdle, float(fit_doc['scale_mult']) * float(fit_doc['temperature']), float(fit_doc['nu']))
    return np.clip(np.where(np.isfinite(p_cal), p_cal, float(fit_doc['prior'])), 1e-6, 1.0 - 1e-6)


def predict_portable_v3(
    portable_model: dict,
    rows: pd.DataFrame,
    *,
    cash_yields: dict | None = None,
) -> pd.DataFrame:
    """Run zero-pickle exact inference across all four 20:00 opening horizons."""
    if portable_model.get('task') != V3_TASK or tuple(portable_model.get('trained_on', ())) != TRAINING_TICKERS:
        raise ValueError('Invalid V3 portable model task or training universe')
    cash_map = cash_yields or {}
    outputs = []
    for h in HORIZONS:
        h_doc = portable_model['horizons'][str(h)]
        c_arr = np.array([cash_map.get((d, t, h), 0.0) for d, t in zip(rows['date'], rows['ticker'], strict=True)], dtype=float)
        members = h_doc['members']
        probs = [_predict_portable_member(m, rows, c_arr) for m in members]
        weights = np.asarray([float(m['weight']) for m in members], dtype=float)
        if len(probs) == 1:
            p_final = probs[0]
        else:
            p_final = apply_log_odds_pool(np.column_stack(probs), weights, prior=float(members[0]['fit']['prior']))
        p_final = np.clip(np.where(np.isfinite(p_final), p_final, 0.5), 1e-6, 1.0 - 1e-6)
        outputs.append(
            pd.DataFrame(
                dict(
                    date=rows['date'].to_numpy(),
                    ticker=rows['ticker'].to_numpy(),
                    horizon=int(h),
                    probability_up=p_final,
                    threshold=float(h_doc.get('threshold', 0.5)),
                )
            )
        )
    return pd.concat(outputs, ignore_index=True)


# ---------------------------------------------------------------------------
# Official Public Live Data Parsers (TAIFEX OpenAPI, TAIFEX MIS, TWSE, Yahoo)
# ---------------------------------------------------------------------------

def _to_float(val) -> float:
    if val is None:
        return np.nan
    s = str(val).strip().replace(',', '')
    if not s or s in {'-', '--', 'NULL', 'N/A'}:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_taifex_openapi_fut(raw_bytes: bytes) -> pd.DataFrame:
    """Parse official TAIFEX OpenAPI DailyMarketReportFut JSON for TX and TE."""
    rows = json.loads(raw_bytes)
    if not isinstance(rows, list):
        raise ValueError('Unexpected TAIFEX OpenAPI payload')
    out = []
    for item in rows:
        contract = str(item.get('Contract', '')).strip()
        if contract not in {'TX', 'TE'}:
            continue
        expiry = str(item.get('ContractMonth(Week)', '')).strip()
        if not re.fullmatch(r'[0-9]{6}', expiry):
            continue
        sess_raw = str(item.get('TradingSession', '')).strip()
        session = 'regular' if sess_raw == '一般' else 'night' if sess_raw == '盤後' else None
        if session is None:
            continue
        d_str = str(item.get('Date', '')).strip()
        if not re.fullmatch(r'[0-9]{8}', d_str):
            continue
        opened = _to_float(item.get('Open'))
        high = _to_float(item.get('High'))
        low = _to_float(item.get('Low'))
        close = _to_float(item.get('Last'))
        volume = _to_float(item.get('Volume'))
        if not (np.isfinite(close) and close > 0):
            continue
        out.append(
            dict(
                trade_date=pd.Timestamp(f'{d_str[:4]}-{d_str[4:6]}-{d_str[6:8]}'),
                contract=contract,
                expiry=expiry,
                session=session,
                open=opened,
                high=high,
                low=low,
                close=close,
                volume=volume if np.isfinite(volume) else 0.0,
            )
        )
    return pd.DataFrame(out, columns=['trade_date', 'contract', 'expiry', 'session', 'open', 'high', 'low', 'close', 'volume'])


def parse_taifex_mis_night(
    raw_bytes: bytes,
    contract_prefix: str,
    regular_close: float,
    expected_day: str,
) -> dict | None:
    """Parse official TAIFEX MIS real-time night quote for nearest monthly TXF/EXF contract."""
    if not (np.isfinite(regular_close) and regular_close > 0.0):
        return None
    doc = json.loads(raw_bytes)
    quotes = doc.get('RtData', {}).get('QuoteList', [])
    if not isinstance(quotes, list):
        return None
    exp_compact = expected_day.replace('-', '')
    # Near-month after-hours single-leg symbols look like TXFL6-M, EXFL6-M (no spread '/')
    pattern = re.compile(rf'^{re.escape(contract_prefix)}[A-L][0-9]-M$')
    candidates = []
    for q in quotes:
        sym = str(q.get('SymbolID', '')).strip()
        if not pattern.fullmatch(sym):
            continue
        cdate = str(q.get('CDate', '')).strip()
        if cdate and cdate != exp_compact:
            continue
        op = _to_float(q.get('COpenPrice'))
        lp = _to_float(q.get('CLastPrice'))
        if np.isfinite(op) and op > 0.0:
            candidates.append(
                dict(
                    symbol=sym,
                    disp_name=str(q.get('DispEName', '')).strip(),
                    open=float(op),
                    last=float(lp) if (np.isfinite(lp) and lp > 0.0) else float(op),
                    ref=float(_to_float(q.get('CRefPrice'))),
                    quote_date=cdate,
                    quote_time=str(q.get('CTime', '')).strip(),
                    evening_open_ret=float(op / regular_close - 1.0),
                    latest_ret=float((lp if np.isfinite(lp) and lp > 0.0 else op) / regular_close - 1.0),
                )
            )
    if not candidates:
        return None
    # TAIFEX returns QuoteList in contract-expiry order; first valid single-leg is front month!
    return candidates[0]


def parse_twse_t86(raw_bytes: bytes, expected_day: str) -> pd.DataFrame:
    """Parse official TWSE T86 institutional flow JSON for a trading date."""
    doc = json.loads(raw_bytes)
    if doc.get('stat') != 'OK' or doc.get('date') != expected_day.replace('-', ''):
        return pd.DataFrame(columns=['date', 'ticker', 'foreign_net', 'trust_net', 'dealer_net'])
    fields = doc.get('fields', [])
    idx_code = fields.index('證券代號')
    idx_f1 = fields.index('外陸資買賣超股數(不含外資自營商)') if '外陸資買賣超股數(不含外資自營商)' in fields else None
    idx_f2 = fields.index('外資自營商買賣超股數') if '外資自營商買賣超股數' in fields else None
    idx_tr = fields.index('投信買賣超股數') if '投信買賣超股數' in fields else None
    idx_dl = fields.index('自營商買賣超股數') if '自營商買賣超股數' in fields else None
    dt = pd.Timestamp(expected_day)
    out = []
    for row in doc.get('data', []):
        tk = str(row[idx_code]).strip()
        if not tk:
            continue
        f_net = (0.0 if idx_f1 is None else (_to_float(row[idx_f1]) if np.isfinite(_to_float(row[idx_f1])) else 0.0)) + (
            0.0 if idx_f2 is None else (_to_float(row[idx_f2]) if np.isfinite(_to_float(row[idx_f2])) else 0.0)
        )
        t_net = 0.0 if idx_tr is None else (_to_float(row[idx_tr]) if np.isfinite(_to_float(row[idx_tr])) else 0.0)
        d_net = 0.0 if idx_dl is None else (_to_float(row[idx_dl]) if np.isfinite(_to_float(row[idx_dl])) else 0.0)
        out.append(dict(date=dt, ticker=tk, foreign_net=f_net, trust_net=t_net, dealer_net=d_net))
    return pd.DataFrame(out, columns=['date', 'ticker', 'foreign_net', 'trust_net', 'dealer_net'])


def parse_twse_margin(raw_bytes: bytes, expected_day: str) -> pd.DataFrame:
    """Parse official TWSE MI_MARGN JSON (stock-level table) for margin & short balances."""
    doc = json.loads(raw_bytes)
    if doc.get('stat') != 'OK' or doc.get('date') != expected_day.replace('-', ''):
        return pd.DataFrame(columns=['date', 'ticker', 'margin_bal', 'short_bal'])
    tables = doc.get('tables', [])
    target = None
    for tbl in tables:
        f = tbl.get('fields', [])
        if '代號' in f and f.count('今日餘額') >= 2:
            target = tbl
            break
    if target is None:
        return pd.DataFrame(columns=['date', 'ticker', 'margin_bal', 'short_bal'])
    fields = target['fields']
    idx_code = fields.index('代號')
    bal_positions = [i for i, col in enumerate(fields) if col == '今日餘額']
    idx_m, idx_s = bal_positions[0], bal_positions[1]
    dt = pd.Timestamp(expected_day)
    out = []
    for row in target.get('data', []):
        tk = str(row[idx_code]).strip()
        if not tk:
            continue
        mb = _to_float(row[idx_m])
        sb = _to_float(row[idx_s])
        if np.isfinite(mb):
            out.append(dict(date=dt, ticker=tk, margin_bal=mb, short_bal=sb if np.isfinite(sb) else 0.0))
    return pd.DataFrame(out, columns=['date', 'ticker', 'margin_bal', 'short_bal'])


def parse_yahoo_macro(raw_by_symbol: dict[str, bytes], calendar: pd.DatetimeIndex, as_of_utc: datetime) -> pd.DataFrame:
    """Parse Yahoo Finance chart JSONs with strict UTC cutoff (excluding incomplete/future US bars)."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    if as_of_utc.tzinfo is None:
        raise ValueError('as_of_utc requires timezone')
    # Only include bars whose timestamp is at least 2 hours prior to the 19:50 TST cutoff
    cutoff_ts = (as_of_utc.astimezone(timezone.utc) - timedelta(hours=2)).timestamp()

    series_map: dict[str, pd.Series] = {}
    for sym, raw in raw_by_symbol.items():
        if not raw:
            continue
        try:
            res = json.loads(raw)['chart']['result'][0]
            stamps = res.get('timestamp') or []
            closes = res['indicators']['quote'][0].get('close') or []
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        pts = {}
        for ts, px in zip(stamps, closes, strict=False):
            if ts is None or px is None or float(ts) > cutoff_ts:
                continue
            val = float(px)
            if not (np.isfinite(val) and val > 0.0):
                continue
            # US trading day D closes ~21:00 UTC -> available on Taiwan date D+1 (next calendar day)
            us_day = datetime.fromtimestamp(float(ts), tz=timezone.utc).date()
            avail_tw_day = pd.Timestamp(us_day) + pd.Timedelta(days=1)
            pts[avail_tw_day] = val
        if pts:
            s = pd.Series(pts).sort_index()
            # Map each Taiwan trading day to the latest available prior close (forward-fill up to 7 calendar days for weekends/holidays)
            all_idx = s.index.union(cal).sort_values()
            aligned = s.reindex(all_idx).ffill(limit=7).reindex(cal)
            series_map[sym] = aligned

    out = pd.DataFrame({'date': cal})
    def _ret(sym: str, k: int, clip_lim: float):
        s = series_map.get(sym)
        if s is None:
            return np.full(len(cal), np.nan)
        return np.clip(s.pct_change(k, fill_method=None).to_numpy(dtype=float), -clip_lim, clip_lim)

    if '^VIX' in series_map:
        out['f_macro_vix'] = series_map['^VIX'].to_numpy(dtype=float)
        out['f_macro_vix_chg5'] = np.clip(series_map['^VIX'].pct_change(5, fill_method=None).to_numpy(dtype=float), -0.6, 1.5)
    if '^TNX' in series_map:
        out['f_macro_dgs10_chg5'] = np.clip(series_map['^TNX'].diff(5).to_numpy(dtype=float), -1.5, 1.5)
        if '^IRX' in series_map:
            out['f_macro_term_spread'] = (series_map['^TNX'] - series_map['^IRX']).to_numpy(dtype=float)
    if 'TWD=X' in series_map:
        out['f_macro_fx_ret'] = np.clip(series_map['TWD=X'].pct_change(1, fill_method=None).to_numpy(dtype=float), -0.05, 0.05)
        out['f_macro_fx_ret5'] = np.clip(series_map['TWD=X'].pct_change(5, fill_method=None).to_numpy(dtype=float), -0.10, 0.10)
    out['f_us_smh_ret1'] = _ret('SMH', 1, 0.15)
    out['f_us_smh_ret5'] = _ret('SMH', 5, 0.30)
    out['f_us_tsm_ret1'] = _ret('TSM', 1, 0.15)
    out['f_us_tsm_ret5'] = _ret('TSM', 5, 0.30)
    out['f_us_spy_ret5'] = _ret('SPY', 5, 0.25)
    out['f_us_xlf_ret5'] = _ret('XLF', 5, 0.25)
    return out.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# Live Causal Feature Frame Builder for V3 Inference
# ---------------------------------------------------------------------------

def build_live_v3_frame(
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    taifex_history: pd.DataFrame | None = None,
    live_evening: pd.DataFrame | None = None,
    t86_history: pd.DataFrame | None = None,
    margin_history: pd.DataFrame | None = None,
    macro_history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build complete strictly-causal V3 feature panel from live + warmup histories."""
    cal = pd.DatetimeIndex(calendar).sort_values()

    # 1. Roll-free TAIFEX futures structure (strictly Fixed-10 spot benchmark!)
    futures_struct = None
    if taifex_history is not None and not taifex_history.empty:
        core = prices.loc[prices['ticker'].isin(TRAINING_TICKERS)].copy()
        core['date'] = pd.to_datetime(core['date']).astype('datetime64[ns]')
        core = core.drop_duplicates(['date', 'ticker'], keep='last')
        c_mat = core.pivot(index='date', columns='ticker', values='close').reindex(index=cal, columns=TRAINING_TICKERS)
        r_mat = c_mat.pct_change(1, fill_method=None)
        f10_mkt = r_mat.mean(axis=1).where(r_mat.notna().all(axis=1))
        f10_tech = r_mat[list(FIXED_TECH)].mean(axis=1).where(r_mat[list(FIXED_TECH)].notna().all(axis=1))

        hist = taifex_history.copy()
        hist['trade_date'] = pd.to_datetime(hist['trade_date']).astype('datetime64[ns]')
        fs = pd.DataFrame({'date': cal})
        for code, bench in (('TX', f10_mkt), ('TE', f10_tech)):
            lc = code.lower()
            sub = hist.loc[hist['contract'].eq(code)].copy()
            reg_all = sub.loc[sub['session'].eq('regular') & sub['close'].gt(0)].drop_duplicates(['trade_date', 'expiry'], keep='last').sort_values(['expiry', 'trade_date'])
            reg_all['prev_close'] = reg_all.groupby('expiry')['close'].shift(1)
            reg = reg_all.loc[reg_all['expiry'].ge(reg_all['trade_date'].dt.strftime('%Y%m'))].sort_values(['trade_date', 'expiry']).drop_duplicates('trade_date')
            reg['ret_reg'] = reg['close'] / reg['prev_close'] - 1.0
            hl = (reg['high'] - reg['low']).where(reg['high'] > reg['low'])
            reg['reg_close_loc'] = ((reg['close'] - reg['low']) / hl).fillna(0.5) - 0.5
            reg_s = reg.set_index('trade_date').reindex(cal)

            prev_n = sub.loc[
                sub['session'].eq('night') & sub['open'].gt(0) & sub['close'].gt(0)
                & sub['trade_date'].isin(cal) & sub['expiry'].ge(sub['trade_date'].dt.strftime('%Y%m'))
            ].sort_values(['trade_date', 'expiry']).drop_duplicates('trade_date').set_index('trade_date').reindex(cal)

            fs[f'f_{lc}_basis_1345'] = np.clip((reg_s['ret_reg'] - bench).to_numpy(dtype=float), -0.06, 0.06)
            fs[f'f_{lc}_reg_close_loc'] = reg_s['reg_close_loc'].to_numpy(dtype=float)
            fs[f'f_prev_{lc}_night_ret'] = np.clip((prev_n['close'] / prev_n['open'] - 1.0).to_numpy(dtype=float), -0.10, 0.10)
            fs[f'f_prev_{lc}_night_range'] = np.clip(((prev_n['high'] - prev_n['low']) / prev_n['open']).to_numpy(dtype=float), 0.0, 0.15)
        futures_struct = fs.replace([np.inf, -np.inf], np.nan)

    # 2. Strictly T-1 lagged institutional flow & margin/short features
    slow_stock = None
    if (t86_history is not None and not t86_history.empty) or (margin_history is not None and not margin_history.empty):
        p_vol = prices[['date', 'ticker', 'volume']].copy()
        p_vol['date'] = pd.to_datetime(p_vol['date']).astype('datetime64[ns]')
        p_vol = p_vol.drop_duplicates(['date', 'ticker'], keep='last')
        tickers = sorted(p_vol['ticker'].unique())
        vol_mat = p_vol.pivot(index='date', columns='ticker', values='volume').reindex(index=cal, columns=tickers)
        vol_ma20_lag1 = vol_mat.rolling(20, min_periods=10).mean().shift(1)
        denom = vol_ma20_lag1.where(vol_ma20_lag1 > 1e3)

        f_for_1d = pd.DataFrame(np.nan, index=cal, columns=tickers)
        f_for_5d = pd.DataFrame(np.nan, index=cal, columns=tickers)
        f_tru_5d = pd.DataFrame(np.nan, index=cal, columns=tickers)
        f_dlr_1d = pd.DataFrame(np.nan, index=cal, columns=tickers)
        if t86_history is not None and not t86_history.empty:
            t86 = t86_history.copy()
            t86['date'] = pd.to_datetime(t86['date']).astype('datetime64[ns]')
            t86 = t86.loc[t86['ticker'].isin(tickers)].drop_duplicates(['date', 'ticker'], keep='last')
            # Strictly shift(1) -> T-1 lagged!
            for_lag1 = t86.pivot(index='date', columns='ticker', values='foreign_net').reindex(index=cal, columns=tickers).shift(1)
            tru_lag1 = t86.pivot(index='date', columns='ticker', values='trust_net').reindex(index=cal, columns=tickers).shift(1)
            dlr_lag1 = t86.pivot(index='date', columns='ticker', values='dealer_net').reindex(index=cal, columns=tickers).shift(1)
            f_for_1d = (for_lag1 / denom).clip(-3.0, 3.0)
            f_for_5d = (for_lag1.rolling(5, min_periods=3).sum() / (5.0 * denom)).clip(-3.0, 3.0)
            f_tru_5d = (tru_lag1.rolling(5, min_periods=3).sum() / (5.0 * denom)).clip(-3.0, 3.0)
            f_dlr_1d = (dlr_lag1 / denom).clip(-3.0, 3.0)

        f_mchg5 = pd.DataFrame(np.nan, index=cal, columns=tickers)
        f_srat = pd.DataFrame(np.nan, index=cal, columns=tickers)
        if margin_history is not None and not margin_history.empty:
            mg = margin_history.copy()
            mg['date'] = pd.to_datetime(mg['date']).astype('datetime64[ns]')
            mg = mg.loc[mg['ticker'].isin(tickers)].drop_duplicates(['date', 'ticker'], keep='last')
            m_lag1 = mg.pivot(index='date', columns='ticker', values='margin_bal').reindex(index=cal, columns=tickers).astype(float).shift(1)
            s_lag1 = mg.pivot(index='date', columns='ticker', values='short_bal').reindex(index=cal, columns=tickers).astype(float).shift(1)
            m_prev5 = m_lag1.shift(5)
            f_mchg5 = ((m_lag1 - m_prev5) / (m_prev5.abs() + 50.0)).clip(-0.5, 0.5)
            f_srat = (s_lag1 / (m_lag1.abs() + 100.0)).clip(0.0, 1.0)

        parts = [
            pd.DataFrame(
                dict(
                    date=cal,
                    ticker=tk,
                    f_inst_foreign_1d=f_for_1d[tk].to_numpy(),
                    f_inst_foreign_5d=f_for_5d[tk].to_numpy(),
                    f_inst_trust_5d=f_tru_5d[tk].to_numpy(),
                    f_inst_dealer_1d=f_dlr_1d[tk].to_numpy(),
                    f_margin_chg5=f_mchg5[tk].to_numpy(),
                    f_short_ratio=f_srat[tk].to_numpy(),
                )
            )
            for tk in tickers
        ]
        slow_stock = pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan)

    return add_combo_features(
        prices,
        cal,
        evening=live_evening,
        futures_struct=futures_struct,
        slow_market=macro_history,
        slow_stock=slow_stock,
    )
