"""Zero-pickle pure-JSON portable V7 Pyramid exporter, pure-NumPy inference, and live feature builder.

Brand-new standalone module; does NOT import `lightgbm` or `catboost` at module import time,
allowing bit-for-bit exact inference (`max_abs_diff < 1e-10`) on lightweight production VMs
(e.g., 1 GB RAM e2-micro with only numpy/pandas/scipy/pyarrow/requests).
"""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re
import tempfile
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .horizon_structural import FIXED_FIN, FIXED_TECH, horizon_vol_scale
from .horizon_structural_combo import add_combo_features
from .horizon_v3 import parse_taifex_mis_night
from .horizon_v5_sources import build_sbl_features
from .opening_horizons import HORIZONS
from .specialist_75 import build_global_domain_macro_features
from .universe import TRAINING_TICKERS


V7_PORTABLE_SCHEMA_VERSION = 1
V7_TASK_2000 = '2000_future_open_above_anchor_close_v7_pyramid'
V7_TASK_0830 = '0830_preopen_future_open_above_anchor_close_v7_pyramid'

STK_PURE_FLOW_COLS: tuple[str, ...] = (
    'f_xsz_inst_foreign_60d',
    'f_xsz_inst_foreign_20d',
    'f_xsz_inst_foreign_pos20',
    'f_xsz_inst_total_20d',
    'f_xsz_inst_foreign_120d',
    'f_xsz_inst_foreign_10d',
    'f_xsz_inst_trust_20d',
    'f_xsz_inst_dealer_20d',
    'f_xsz_sbl_net_flow_5d',
    'f_causal_exdiv_season30',
    'f_xsz_v7_fshr_chg60',
)

T1_DIRECT_COLS: tuple[str, ...] = (
    'f_fut_day_lead',
    'f_fut_evening_open',
    'f_fut_night_ret',
    'f_fut_te_day_lead',
    'f_fut_tf_day_lead',
    'f_fut_te_minus_tx',
    'f_us_smh_ret',
    'f_us_tsm_ret',
    'f_us_spy_ret',
    'f_us_vix_chg',
    'f_close_pos',
    'f_ret_1d',
    'f_overnight_1d',
    'f_xsz_inst_foreign_5d',
    'f_xsz_inst_foreign_20d',
    'f_xsz_inst_total_20d',
    'f_xsz_v7_fshr_chg60',
    'f_txo_skew_10d_rz504',
)

XSZ_SOURCE_COLS: tuple[str, ...] = (
    'f_inst_foreign_120d',
    'f_inst_foreign_60d',
    'f_inst_foreign_20d',
    'f_inst_foreign_10d',
    'f_inst_foreign_5d',
    'f_inst_foreign_pos20',
    'f_inst_total_20d',
    'f_inst_trust_20d',
    'f_inst_dealer_20d',
    'f_sbl_net_flow_5d',
    'f_v7_dy_t1',
    'f_v7_pbr_t1',
    'f_v7_fshr_t1',
    'f_v7_fshr_chg60',
)

MACRO_ROLL_COLS: tuple[str, ...] = (
    'f_dom_yc_30_5',
    'f_macro_term_spread',
    'f_macro_m2_yoy',
    'f_dom_us5y_lvl',
    'f_dom_us10y_lvl',
    'f_dom_usdtwd_ma60',
    'f_dom_avgo_ma60',
    'f_tx_term_spread',
    'f_txo_skew_10d',
)


# ---------------------------------------------------------------------------
# 1. Zero-Pickle Compact Tree Serializers (Local Export Only)
# ---------------------------------------------------------------------------

def _flatten_lgb_tree(root_node: dict) -> dict:
    feat: list[int] = []
    thresh: list[float] = []
    le: list[int] = []
    left: list[int] = []
    right: list[int] = []
    val: list[float] = []

    def _visit(node: dict) -> int:
        nid = len(feat)
        if 'leaf_value' in node:
            feat.append(-1)
            thresh.append(0.0)
            le.append(1)
            left.append(-1)
            right.append(-1)
            val.append(float(node['leaf_value']))
            return nid
        feat.append(int(node['split_feature']))
        thresh.append(float(node['threshold']))
        le.append(1 if str(node.get('decision_type', '<=')) == '<=' else 0)
        left.append(-1)
        right.append(-1)
        val.append(0.0)
        left[nid] = _visit(node['left_child'])
        right[nid] = _visit(node['right_child'])
        return nid

    _visit(root_node)
    return dict(f=feat, t=thresh, le=le, l=left, r=right, v=val)


def _export_lgb(model: Any, *, is_clf: bool) -> dict:
    dump = model.booster_.dump_model()
    trees = [_flatten_lgb_tree(t['tree_structure']) for t in dump['tree_info']]
    return dict(kind='lgb', is_clf=bool(is_clf), trees=trees)


def _export_cb(model: Any, *, is_clf: bool) -> dict:
    with tempfile.NamedTemporaryFile(suffix='.json') as tmp:
        model.save_model(tmp.name, format='json')
        j = json.loads(Path(tmp.name).read_bytes())
    scale_raw, bias_raw = j.get('scale_and_bias', [1.0, [0.0]])
    scale = float(scale_raw)
    bias = float(bias_raw[0]) if isinstance(bias_raw, list) else float(bias_raw)
    float_feats = j.get('features_info', {}).get('float_features', [])
    flat_map = {i: int(ff.get('flat_feature_index', i)) for i, ff in enumerate(float_feats)}
    trees = []
    for tree in j.get('oblivious_trees', []):
        splits = tree.get('splits', []) or []
        feats = [flat_map.get(int(sp['float_feature_index']), int(sp['float_feature_index'])) for sp in splits]
        borders = [float(sp['border']) for sp in splits]
        leaves = [float(x) for x in tree.get('leaf_values', [])]
        trees.append(dict(f=feats, b=borders, v=leaves))
    return dict(kind='cb', is_clf=bool(is_clf), scale=scale, bias=bias, trees=trees)


def _export_hgb(model: Any) -> dict:
    baseline = float(np.asarray(model._baseline_prediction, dtype=float).ravel()[0])
    trees = []
    for pred_list in model._predictors:
        nodes = pred_list[0].nodes
        is_leaf = nodes['is_leaf'].astype(bool)
        feat = np.where(is_leaf, -1, nodes['feature_idx']).astype(int).tolist()
        thresh = [float(x) for x in nodes['num_threshold']]
        left = [int(x) for x in nodes['left']]
        right = [int(x) for x in nodes['right']]
        val = [float(x) for x in nodes['value']]
        trees.append(dict(f=feat, t=thresh, l=left, r=right, v=val))
    return dict(kind='hgb', baseline=baseline, trees=trees)


def _export_guide(bundle: Any) -> dict:
    return dict(
        cols=list(bundle.cols),
        med=[float(bundle.med[c]) for c in bundle.cols],
        std=[float(bundle.std[c]) for c in bundle.cols],
        s1_cb_weight=float(bundle.s1_cb_weight),
        lgb=_export_lgb(bundle.lgb_model, is_clf=True),
        cb=_export_cb(bundle.cb_model, is_clf=True),
    )


def _export_v7_member(member: Any) -> dict:
    cfg = member.config
    return dict(
        config=dict(
            name=str(cfg.name),
            horizon=int(cfg.horizon),
            use_zeff=bool(cfg.use_zeff),
            hurdle_col=cfg.hurdle_col,
            engines=list(cfg.engines),
            engine_weights=[float(w) for w in cfg.engine_weights],
        ),
        as_of=str(pd.Timestamp(member.as_of).date()),
        guides={k: _export_guide(b) for k, b in member.guides.items()},
        s2_cols=list(member.s2_cols),
        s2_med=[float(member.s2_med[c]) for c in member.s2_cols],
        s2_std=[float(member.s2_std[c]) for c in member.s2_cols],
        et_models=[_export_lgb(m, is_clf=True) for m in member.et_models],
        cb_models=[_export_cb(m, is_clf=True) for m in member.cb_models],
        hgb_models=[_export_hgb(m) for m in member.hgb_models],
        reg_et_models=[_export_lgb(m, is_clf=False) for m in member.reg_et_models],
        reg_cb_models=[_export_cb(m, is_clf=False) for m in member.reg_cb_models],
        reg_platt=[float(member.reg_platt[0]), float(member.reg_platt[1])],
        train_row_count=int(member.train_row_count),
    )


def export_portable_v7(
    ensembles_by_horizon: dict[int, Any],
    *,
    task: str = V7_TASK_2000,
    cutoff_label: str = '20:00',
    metadata: dict | None = None,
) -> dict:
    """Serialize fitted V7PyramidEnsemble objects per horizon into zero-pickle pure JSON."""
    horizons_out: dict[str, dict] = {}
    for h, ens in sorted(ensembles_by_horizon.items()):
        weights = [float(w) for w in ens.member_weights]
        if not weights or sum(weights) <= 0.0:
            raise ValueError(f'Invalid member_weights for horizon {h}')
        horizons_out[str(int(h))] = dict(
            horizon=int(h),
            as_of=str(pd.Timestamp(ens.as_of).date()),
            threshold=0.5,
            member_weights=weights,
            members=[_export_v7_member(m) for m in ens.members],
        )
    return dict(
        schema_version=V7_PORTABLE_SCHEMA_VERSION,
        task=str(task),
        cutoff_label=str(cutoff_label),
        trained_on=list(TRAINING_TICKERS),
        metadata=dict(metadata or {}),
        horizons=horizons_out,
    )


def save_portable_v7(doc: dict, path: Path) -> Path:
    """Write portable V7 JSON (gzipped if path ends with `.gz`)."""
    raw = json.dumps(doc, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    if str(path).endswith('.gz'):
        data = gzip.compress(raw, compresslevel=6, mtime=0)
    else:
        data = raw
    path.write_bytes(data)
    return path


def load_portable_v7(path: Path) -> dict:
    """Load portable V7 JSON (transparently decompressing `.gz`)."""
    raw = path.read_bytes()
    if str(path).endswith('.gz') or raw[:2] == b'\x1f\x8b':
        raw = gzip.decompress(raw)
    return json.loads(raw)


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Tree Evaluators & Exact V7 Inference (Zero ML-Lib Dependency)
# ---------------------------------------------------------------------------

def _eval_lgb(doc: dict, X: np.ndarray) -> np.ndarray:
    n = len(X)
    raw = np.zeros(n, dtype=float)
    for tree in doc['trees']:
        feat = np.asarray(tree['f'], dtype=np.int64)
        thresh = np.asarray(tree['t'], dtype=float)
        le = np.asarray(tree['le'], dtype=np.int8)
        left = np.asarray(tree['l'], dtype=np.int64)
        right = np.asarray(tree['r'], dtype=np.int64)
        val = np.asarray(tree['v'], dtype=float)
        nid = np.zeros(n, dtype=np.int64)
        while True:
            f_cur = feat[nid]
            active = f_cur >= 0
            if not np.any(active):
                break
            idx = np.nonzero(active)[0]
            ni = nid[idx]
            xv = X[idx, f_cur[idx]]
            tv = thresh[ni]
            go_left = np.where(le[ni] == 1, xv <= tv, xv < tv)
            nid[idx] = np.where(go_left, left[ni], right[ni])
        raw += val[nid]
    return expit(raw) if doc.get('is_clf') else raw


def _eval_cb(doc: dict, X: np.ndarray) -> np.ndarray:
    n = len(X)
    acc = np.zeros(n, dtype=float)
    for tree in doc['trees']:
        idx = np.zeros(n, dtype=np.int64)
        for bit_i, (fi, border) in enumerate(zip(tree['f'], tree['b'], strict=True)):
            idx |= (X[:, int(fi)] > float(border)).astype(np.int64) << bit_i
        leaves = np.asarray(tree['v'], dtype=float)
        acc += leaves[idx]
    raw = acc * float(doc['scale']) + float(doc['bias'])
    return expit(raw) if doc.get('is_clf') else raw


def _eval_hgb(doc: dict, X: np.ndarray) -> np.ndarray:
    n = len(X)
    raw = np.full(n, float(doc['baseline']), dtype=float)
    for tree in doc['trees']:
        feat = np.asarray(tree['f'], dtype=np.int64)
        thresh = np.asarray(tree['t'], dtype=float)
        left = np.asarray(tree['l'], dtype=np.int64)
        right = np.asarray(tree['r'], dtype=np.int64)
        val = np.asarray(tree['v'], dtype=float)
        nid = np.zeros(n, dtype=np.int64)
        while True:
            f_cur = feat[nid]
            active = f_cur >= 0
            if not np.any(active):
                break
            idx = np.nonzero(active)[0]
            ni = nid[idx]
            go_left = X[idx, f_cur[idx]] <= thresh[ni]
            nid[idx] = np.where(go_left, left[ni], right[ni])
        raw += val[nid]
    return expit(raw)


def _standardize_df(df: pd.DataFrame, cols: list[str], med_list: list[float], std_list: list[float]) -> np.ndarray:
    med = pd.Series(med_list, index=cols, dtype=float)
    std = pd.Series(std_list, index=cols, dtype=float).replace(0.0, 1.0)
    sub = df.reindex(columns=cols)
    return ((sub.fillna(med) - med) / std).fillna(0.0).clip(-4.0, 4.0).to_numpy(dtype=float)


def _predict_portable_guide(guide_doc: dict, df: pd.DataFrame) -> np.ndarray:
    Xe = _standardize_df(df, guide_doc['cols'], guide_doc['med'], guide_doc['std'])
    w_cb = float(guide_doc['s1_cb_weight'])
    p = (1.0 - w_cb) * _eval_lgb(guide_doc['lgb'], Xe) + w_cb * _eval_cb(guide_doc['cb'], Xe)
    return logit(np.clip(p, 0.05, 0.95))


def _build_portable_stage2_frame(cfg: dict, df: pd.DataFrame, guide_vals: dict[str, np.ndarray]) -> pd.DataFrame:
    h = int(cfg['horizon'])
    h_col = cfg.get('hurdle_col') or f'f_stat_hurdle_{h}'
    sig0 = np.maximum(horizon_vol_scale(df, h), 1e-4)

    if h == 1:
        present = [c for c in T1_DIRECT_COLS if c in df.columns]
        out = df[present].copy()
        out['_zh'] = (df[h_col].fillna(0.0).to_numpy(dtype=float) if h_col in df.columns else np.zeros(len(df))) / sig0
        out['_zt'] = (df['f_tick_pct'].fillna(0.002).to_numpy(dtype=float) if 'f_tick_pct' in df.columns else np.full(len(df), 0.002)) / sig0
        fut = (
            df['f_fut_evening_open'].fillna(0.0).to_numpy(dtype=float)
            if 'f_fut_evening_open' in df.columns
            else np.zeros(len(df))
        ) + (
            df['f_fut_day_lead'].fillna(0.0).to_numpy(dtype=float)
            if 'f_fut_day_lead' in df.columns
            else np.zeros(len(df))
        )
        beta_ov = df['f_beta_overnight'].fillna(1.0).clip(0.2, 2.5).to_numpy(dtype=float) if 'f_beta_overnight' in df.columns else np.ones(len(df))
        out['_beta_x_fut'] = beta_ov * fut
        return out

    present_stk = [c for c in STK_PURE_FLOW_COLS if c in df.columns and (h == 30 or c != 'f_causal_exdiv_season30')]
    out = df[present_stk].copy()
    out['_zh'] = (df[h_col].fillna(0.0).to_numpy(dtype=float) if h_col in df.columns else np.zeros(len(df))) / sig0
    out['_zt'] = (df['f_tick_pct'].fillna(0.002).to_numpy(dtype=float) if 'f_tick_pct' in df.columns else np.full(len(df), 0.002)) / sig0

    for k, v in guide_vals.items():
        out[k] = v

    pm_key = f'_p_mkt_h{h}' if f'_p_mkt_h{h}' in guide_vals else '_p_mkt_h30'
    pb_key = f'_p_brd50_h{h}' if f'_p_brd50_h{h}' in guide_vals else '_p_brd50_h30'
    zm = (0.5 * guide_vals[pm_key] + 0.5 * guide_vals[pb_key]) if (cfg.get('use_zeff') and pb_key in guide_vals) else guide_vals[pm_key]

    beta_s = df['f_beta_shrunk'].fillna(1.0).clip(0.2, 2.2).to_numpy(dtype=float) if 'f_beta_shrunk' in df.columns else np.ones(len(df))
    beta_d = df['f_beta_dn'].fillna(1.0).clip(0.2, 2.5).to_numpy(dtype=float) if 'f_beta_dn' in df.columns else np.ones(len(df))
    beta_o = df['f_beta_overnight'].fillna(1.0).clip(0.2, 2.5).to_numpy(dtype=float) if 'f_beta_overnight' in df.columns else np.ones(len(df))
    vol60 = df['f_volatility_60'].fillna(0.02).clip(0.005, 0.08).to_numpy(dtype=float) if 'f_volatility_60' in df.columns else np.full(len(df), 0.02)

    out['_beta_x_pmkt'] = beta_s * zm
    out['_betadn_x_pmkt'] = beta_d * zm
    out['_betaov_x_pmkt'] = beta_o * zm
    out['_vol60_x_pmkt'] = (vol60 / 0.02) * zm

    if 'f_emb_aff_techfin' in df.columns:
        out['_techfin_x_pmkt'] = df['f_emb_aff_techfin'].fillna(0.0).clip(-2.0, 2.0).to_numpy(dtype=float) * zm
    if 'f_intraday_vol_20' in df.columns:
        out['_ivol20_x_pmkt'] = (df['f_intraday_vol_20'].fillna(0.02).clip(0.005, 0.08).to_numpy(dtype=float) / 0.02) * zm
    if 'f_overnight_vol_60' in df.columns:
        out['_ovol60_x_pmkt'] = (df['f_overnight_vol_60'].fillna(0.015).clip(0.003, 0.06).to_numpy(dtype=float) / 0.015) * zm

    neg_zm = np.maximum(0.0, -zm)
    dy_z = df['f_xsz_v7_dy_t1'].fillna(0.0).to_numpy(dtype=float) if 'f_xsz_v7_dy_t1' in df.columns else np.zeros(len(df))
    pbr_z = df['f_xsz_v7_pbr_t1'].fillna(0.0).to_numpy(dtype=float) if 'f_xsz_v7_pbr_t1' in df.columns else np.zeros(len(df))
    fshr_z = df['f_xsz_v7_fshr_t1'].fillna(0.0).to_numpy(dtype=float) if 'f_xsz_v7_fshr_t1' in df.columns else np.zeros(len(df))
    val_def = 0.45 * dy_z - 0.35 * pbr_z - 0.20 * fshr_z
    out['_val_bear_vuln'] = -np.maximum(0.0, -val_def) * neg_zm

    def _col(c: str) -> np.ndarray:
        return df[c].fillna(0.0).to_numpy(dtype=float) if c in df.columns else np.zeros(len(df))

    out['_flow_composite'] = (
        0.35 * _col('f_xsz_inst_foreign_60d')
        + 0.15 * _col('f_xsz_inst_foreign_20d')
        + 0.20 * _col('f_xsz_inst_total_20d')
        + 0.10 * _col('f_xsz_inst_trust_20d')
        - 0.10 * _col('f_xsz_inst_dealer_20d')
        - 0.10 * _col('f_xsz_sbl_net_flow_5d')
    )
    return out


def _predict_portable_member(member_doc: dict, df: pd.DataFrame) -> np.ndarray:
    cfg = member_doc['config']
    ev_guides = {k: _predict_portable_guide(g_doc, df) for k, g_doc in member_doc['guides'].items()}
    Xev_df = _build_portable_stage2_frame(cfg, df, ev_guides)
    Xe = _standardize_df(Xev_df, member_doc['s2_cols'], member_doc['s2_med'], member_doc['s2_std'])

    comp: dict[str, np.ndarray] = {}
    if member_doc.get('et_models'):
        comp['et'] = np.clip(np.mean([_eval_lgb(m, Xe) for m in member_doc['et_models']], axis=0), 1e-5, 1.0 - 1e-5)
    if member_doc.get('cb_models'):
        comp['cb'] = np.clip(np.mean([_eval_cb(m, Xe) for m in member_doc['cb_models']], axis=0), 1e-5, 1.0 - 1e-5)
    if member_doc.get('hgb_models'):
        comp['hgb'] = np.clip(np.mean([_eval_hgb(m, Xe) for m in member_doc['hgb_models']], axis=0), 1e-5, 1.0 - 1e-5)
    if member_doc.get('reg_et_models') and member_doc.get('reg_cb_models'):
        mu = (
            0.70 * np.mean([_eval_lgb(m, Xe) for m in member_doc['reg_et_models']], axis=0)
            + 0.30 * np.mean([_eval_cb(m, Xe) for m in member_doc['reg_cb_models']], axis=0)
        )
        b0, b1 = member_doc['reg_platt']
        comp['reg'] = np.clip(expit(float(b0) + float(b1) * mu), 1e-5, 1.0 - 1e-5)

    engines = list(cfg['engines'])
    weights = list(cfg.get('engine_weights', []))
    if len(weights) != len(engines):
        weights = [1.0 / max(len(engines), 1)] * len(engines)

    z = np.zeros(len(df), dtype=float)
    w_sum = 0.0
    for e, w in zip(engines, weights, strict=True):
        if e in comp:
            z += float(w) * logit(comp[e])
            w_sum += float(w)
    if w_sum <= 0.0:
        return np.full(len(df), 0.5, dtype=float)
    return np.clip(expit(z / w_sum), 1e-5, 1.0 - 1e-5)


def predict_portable_v7(
    portable_doc: dict,
    rows: pd.DataFrame,
    *,
    horizons: Sequence[int] | None = None,
    cash_yields: dict[tuple[pd.Timestamp, str, int], float] | None = None,
) -> pd.DataFrame:
    """Predict exact V7 Pyramid probabilities using ONLY pure NumPy + SciPy."""
    if rows.empty:
        return pd.DataFrame(columns=['date', 'ticker', 'horizon', 'probability_up', 'threshold'])
    work = rows.copy().reset_index(drop=True)
    work['date'] = pd.to_datetime(work['date']).astype('datetime64[ns]')
    work['ticker'] = work['ticker'].astype(str).str.strip()

    avail_h = [int(k) for k in portable_doc['horizons'].keys()]
    req_h = [int(h) for h in (horizons if horizons is not None else sorted(avail_h))]

    parts: list[pd.DataFrame] = []
    for h in req_h:
        hs = str(h)
        if hs not in portable_doc['horizons']:
            continue
        h_doc = portable_doc['horizons'][hs]
        df_h = work
        if cash_yields:
            h_col = f'f_stat_hurdle_{h}'
            df_h = work.copy()
            base_h = df_h[h_col].fillna(0.0).to_numpy(dtype=float) if h_col in df_h.columns else np.zeros(len(df_h), dtype=float)
            for idx, (dt, tk) in enumerate(zip(df_h['date'], df_h['ticker'], strict=True)):
                yval = cash_yields.get((dt, tk, h))
                if yval is not None and np.isfinite(yval) and yval > 0.0:
                    base_h[idx] = max(base_h[idx], float(yval))
            df_h[h_col] = base_h

        z = np.zeros(len(df_h), dtype=float)
        w_sum = 0.0
        for m_doc, w in zip(h_doc['members'], h_doc['member_weights'], strict=True):
            pm = _predict_portable_member(m_doc, df_h)
            z += float(w) * logit(np.clip(pm, 1e-5, 1.0 - 1e-5))
            w_sum += float(w)
        probs = np.clip(expit(z / max(w_sum, 1e-8)), 1e-5, 1.0 - 1e-5)
        parts.append(
            pd.DataFrame(
                dict(
                    date=df_h['date'],
                    ticker=df_h['ticker'],
                    horizon=int(h),
                    probability_up=probs,
                    threshold=float(h_doc.get('threshold', 0.5)),
                )
            )
        )
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['date', 'ticker', 'horizon', 'probability_up', 'threshold'])


# ---------------------------------------------------------------------------
# 3. Live Official Public Feed Parsers (TWSE BWIBBU_d, MI_QFIIS, TWT93U, Yahoo)
# ---------------------------------------------------------------------------

def _to_float_tw(val: Any) -> float:
    s = str(val).strip().replace(',', '').replace('--', '').replace('-', '').replace('N/A', '')
    if not s:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_twse_bwibbu(raw_bytes: bytes, day: str) -> pd.DataFrame:
    """Parse official TWSE BWIBBU_d JSON into (date, ticker, dividend_yield, PBR)."""
    doc = json.loads(raw_bytes)
    if doc.get('stat') != 'OK' or not doc.get('data'):
        return pd.DataFrame(columns=['date', 'ticker', 'dividend_yield', 'PBR'])
    fields = [str(f).strip() for f in doc.get('fields', [])]
    i_tk = next((i for i, f in enumerate(fields) if '代號' in f), 0)
    i_dy = next((i for i, f in enumerate(fields) if '殖利率' in f), 2)
    i_pb = next((i for i, f in enumerate(fields) if '淨值比' in f), 5)
    dt = pd.Timestamp(day)
    rows = []
    for rec in doc['data']:
        if len(rec) <= max(i_tk, i_dy, i_pb):
            continue
        tk = str(rec[i_tk]).strip()
        if not tk:
            continue
        rows.append(dict(date=dt, ticker=tk, dividend_yield=_to_float_tw(rec[i_dy]), PBR=_to_float_tw(rec[i_pb])))
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=['date', 'ticker', 'dividend_yield', 'PBR'])


def parse_twse_qfiis(raw_bytes: bytes, day: str) -> pd.DataFrame:
    """Parse official TWSE MI_QFIIS JSON into (date, ticker, foreign_ratio)."""
    doc = json.loads(raw_bytes)
    if doc.get('stat') != 'OK' or not doc.get('data'):
        return pd.DataFrame(columns=['date', 'ticker', 'foreign_ratio'])
    fields = [str(f).strip() for f in doc.get('fields', [])]
    i_tk = next((i for i, f in enumerate(fields) if '代號' in f), 0)
    i_rt = next((i for i, f in enumerate(fields) if '持股比率' in f and '尚可' not in f and '上限' not in f), 7)
    dt = pd.Timestamp(day)
    rows = []
    for rec in doc['data']:
        if len(rec) <= max(i_tk, i_rt):
            continue
        tk = str(rec[i_tk]).strip()
        if not tk:
            continue
        rows.append(dict(date=dt, ticker=tk, foreign_ratio=_to_float_tw(rec[i_rt])))
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=['date', 'ticker', 'foreign_ratio'])


def parse_twse_twt93u(raw_bytes: bytes, day: str) -> pd.DataFrame:
    """Parse official TWSE TWT93U JSON into `build_sbl_features`-compatible columns."""
    cols = [
        'date', 'stock_id',
        'SBLShortSalesShortSales', 'SBLShortSalesReturns', 'SBLShortSalesShortCovering',
        'SBLShortSalesCurrentDayBalance', 'SBLShortSalesQuota',
    ]
    doc = json.loads(raw_bytes)
    if doc.get('stat') != 'OK' or not doc.get('data'):
        return pd.DataFrame(columns=cols)
    dt = pd.Timestamp(day)
    rows = []
    for rec in doc['data']:
        if len(rec) < 13:
            continue
        tk = str(rec[0]).strip()
        if not tk:
            continue
        bal = _to_float_tw(rec[11])
        if not np.isfinite(bal):
            continue
        rows.append(
            dict(
                date=dt,
                stock_id=tk,
                SBLShortSalesShortSales=_to_float_tw(rec[8]),
                SBLShortSalesReturns=_to_float_tw(rec[9]),
                SBLShortSalesShortCovering=0.0,
                SBLShortSalesCurrentDayBalance=bal,
                SBLShortSalesQuota=_to_float_tw(rec[12]),
            )
        )
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def parse_yahoo_domain_bars(
    raw_map: dict[str, bytes],
    *,
    as_of_utc: datetime,
) -> pd.DataFrame:
    """Convert live Yahoo Finance chart JSON payloads into PIT `(symbol, available_utc, close, adj_close)` rows.

    Every completed daily bar is timestamped at its exchange regular-market close UTC (never earlier
    than `regularMarketTime` for the current bar) and strictly filtered by `available_utc <= as_of_utc`.
    """
    cutoff = pd.Timestamp(as_of_utc)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize('UTC')
    else:
        cutoff = cutoff.tz_convert('UTC')

    rows: list[dict] = []
    for sym, raw in raw_map.items():
        try:
            doc = json.loads(raw)
            res = (doc.get('chart', {}).get('result') or [None])[0]
            if not res:
                continue
            meta = res.get('meta', {})
            ts_list = res.get('timestamp') or []
            quotes = (res.get('indicators', {}).get('quote') or [{}])[0]
            closes = quotes.get('close') or []
            adj_list = ((res.get('indicators', {}).get('adjclose') or [{}])[0]).get('adjclose') or closes
            reg_time = meta.get('regularMarketTime')
            tz_name = str(meta.get('exchangeTimezoneName', 'America/New_York'))
            is_fx = sym.endswith('=X')
            for i, (ts, c_val) in enumerate(zip(ts_list, closes)):
                if c_val is None or not np.isfinite(float(c_val)):
                    continue
                adj_v = adj_list[i] if i < len(adj_list) and adj_list[i] is not None else c_val
                bar_utc = pd.Timestamp(int(ts), unit='s', tz='UTC')
                if is_fx:
                    # FX bar closes at 22:00 UTC on the trade date; for the latest bar use reg_time
                    avail = bar_utc + pd.Timedelta(hours=22)
                    if i == len(ts_list) - 1 and reg_time is not None:
                        avail = min(avail, pd.Timestamp(int(reg_time), unit='s', tz='UTC'))
                else:
                    # US equity / yield bar: regular cash close is 16:00 America/New_York (or 15:00/16:00)
                    bar_local = bar_utc.tz_convert(tz_name)
                    close_local = bar_local.normalize() + pd.Timedelta(hours=16, minutes=15)
                    avail = close_local.tz_convert('UTC')
                    if i == len(ts_list) - 1 and reg_time is not None:
                        reg_utc = pd.Timestamp(int(reg_time), unit='s', tz='UTC')
                        if reg_utc < avail:
                            # Session is still open (intraday quote) -> do NOT treat as completed close!
                            continue
                if avail <= cutoff:
                    rows.append(
                        dict(
                            symbol=str(sym),
                            available_utc=avail,
                            close=float(c_val),
                            adj_close=float(adj_v),
                        )
                    )
        except Exception:
            continue
    if not rows:
        return pd.DataFrame(columns=['symbol', 'available_utc', 'close', 'adj_close'])
    out = pd.DataFrame(rows)
    out['available_utc'] = pd.to_datetime(out['available_utc'], utc=True).astype('datetime64[ns, UTC]')
    return out.sort_values(['symbol', 'available_utc']).drop_duplicates(['symbol', 'available_utc'], keep='last')


def parse_taifex_mis_night_full(raw_bytes: bytes, cid: str, ref_price: float, day: str) -> dict | None:
    """Parse TAIFEX MIS night quote extracting BOTH 15:00 open return and latest/05:00 close return + drift."""
    base = parse_taifex_mis_night(raw_bytes, cid, ref_price, day)
    if base is None:
        return None
    # Compute intraday night drift (latest / open - 1) safely from ref-relative returns
    op_ret = base.get('evening_open_ret')
    lt_ret = base.get('latest_ret')
    if op_ret is not None and lt_ret is not None and np.isfinite(op_ret) and np.isfinite(lt_ret):
        drift = float((1.0 + lt_ret) / max(1.0 + op_ret, 1e-6) - 1.0)
    else:
        drift = np.nan
    return {**base, 'night_drift_ret': float(np.clip(drift, -0.10, 0.10)) if np.isfinite(drift) else np.nan}


# ---------------------------------------------------------------------------
# 4. Lightweight Pure-Pandas Live V7 Feature Builder (Zero ML-Lib Dependency)
# ---------------------------------------------------------------------------

def _build_v7_global_spreads_light(
    global_macro_df: pd.DataFrame | None,
    dates: pd.DatetimeIndex,
    cutoff_minutes_before_2000: int = 10,
) -> pd.DataFrame:
    cal = pd.DatetimeIndex(pd.to_datetime(dates).astype('datetime64[ns]')).unique().sort_values()
    out = pd.DataFrame({'date': cal})
    if global_macro_df is None or global_macro_df.empty:
        out['f_dom_yc_30_10'] = np.nan
        out['f_dom_yc_10_5'] = np.nan
        out['f_macro_term_spread'] = np.nan
        return out
    g = global_macro_df.copy()
    g['avail'] = pd.to_datetime(g['available_utc'], utc=True).astype('datetime64[ns, UTC]')
    cut_utc = pd.DataFrame({
        'date': cal,
        'cut_utc': (
            cal.tz_localize('Asia/Taipei')
            + pd.Timedelta(hours=20)
            - pd.Timedelta(minutes=cutoff_minutes_before_2000)
        ).tz_convert('UTC').astype('datetime64[ns, UTC]'),
    }).sort_values('cut_utc')
    piv: dict[str, pd.Series] = {}
    for sym in ('^IRX', '^FVX', '^TNX', '^TYX'):
        s_g = g.loc[g['symbol'] == sym, ['avail', 'close']].dropna().sort_values('avail')
        if s_g.empty:
            piv[sym] = pd.Series(np.nan, index=cal)
        else:
            m = pd.merge_asof(
                cut_utc, s_g, left_on='cut_utc', right_on='avail',
                direction='backward', allow_exact_matches=True, tolerance=pd.Timedelta(days=10),
            )
            piv[sym] = pd.Series(m['close'].to_numpy(dtype=float), index=cal)
    P = pd.DataFrame(piv, index=cal)
    out['f_dom_yc_30_10'] = (P['^TYX'] - P['^TNX']).to_numpy(dtype=float)
    out['f_dom_yc_10_5'] = (P['^TNX'] - P['^FVX']).to_numpy(dtype=float)
    out['f_macro_term_spread'] = (P['^TNX'] - P['^IRX']).clip(-3.0, 5.0).to_numpy(dtype=float)
    return out


def _build_v7_t1_val_fshr_light(
    valuation_df: pd.DataFrame | None,
    shareholding_df: pd.DataFrame | None,
    dates: pd.DatetimeIndex,
    tickers: Sequence[str],
) -> pd.DataFrame:
    cal = pd.DatetimeIndex(pd.to_datetime(dates).astype('datetime64[ns]')).unique().sort_values()
    date_grid = pd.DataFrame({'date': cal})
    tks = [str(t).strip() for t in tickers]

    v_parts = []
    if valuation_df is not None and not valuation_df.empty:
        val = valuation_df.copy()
        val['date'] = pd.to_datetime(val['date']).astype('datetime64[ns]')
        tk_col = 'stock_id' if 'stock_id' in val.columns else 'ticker'
        val['ticker'] = val[tk_col].astype(str).str.strip()
        val = val.loc[val['ticker'].isin(tks)].sort_values(['ticker', 'date']).drop_duplicates(['ticker', 'date'], keep='last')
        for tk, grp in val.groupby('ticker', sort=True):
            g = grp.copy()
            g['f_v7_dy_t1'] = pd.to_numeric(g['dividend_yield'], errors='coerce').shift(1).clip(0.0, 20.0)
            g['f_v7_pbr_t1'] = np.log1p(pd.to_numeric(g['PBR'], errors='coerce').shift(1).clip(0.0, 50.0))
            j = pd.merge_asof(
                date_grid, g[['date', 'f_v7_dy_t1', 'f_v7_pbr_t1']].sort_values('date'),
                on='date', direction='backward', tolerance=pd.Timedelta(days=10),
            )
            j['ticker'] = tk
            v_parts.append(j)
    v_all = pd.concat(v_parts, ignore_index=True) if v_parts else pd.DataFrame(columns=['date', 'ticker', 'f_v7_dy_t1', 'f_v7_pbr_t1'])

    f_parts = []
    if shareholding_df is not None and not shareholding_df.empty:
        fsh = shareholding_df.copy()
        fsh['date'] = pd.to_datetime(fsh['date']).astype('datetime64[ns]')
        tk_col = 'stock_id' if 'stock_id' in fsh.columns else 'ticker'
        fsh['ticker'] = fsh[tk_col].astype(str).str.strip()
        fsh = fsh.loc[fsh['ticker'].isin(tks)].sort_values(['ticker', 'date']).drop_duplicates(['ticker', 'date'], keep='last')
        ratio_col = 'ForeignInvestmentSharesRatio' if 'ForeignInvestmentSharesRatio' in fsh.columns else 'foreign_ratio'
        for tk, grp in fsh.groupby('ticker', sort=True):
            g = grp.copy()
            r = pd.to_numeric(g[ratio_col], errors='coerce').shift(1)
            g['f_v7_fshr_t1'] = r.clip(0.0, 100.0)
            g['f_v7_fshr_chg60'] = (r - r.shift(60)).clip(-25.0, 25.0)
            j = pd.merge_asof(
                date_grid, g[['date', 'f_v7_fshr_t1', 'f_v7_fshr_chg60']].sort_values('date'),
                on='date', direction='backward', tolerance=pd.Timedelta(days=10),
            )
            j['ticker'] = tk
            f_parts.append(j)
    f_all = pd.concat(f_parts, ignore_index=True) if f_parts else pd.DataFrame(columns=['date', 'ticker', 'f_v7_fshr_t1', 'f_v7_fshr_chg60'])

    if v_all.empty and f_all.empty:
        return pd.DataFrame(columns=['date', 'ticker', 'f_v7_dy_t1', 'f_v7_pbr_t1', 'f_v7_fshr_t1', 'f_v7_fshr_chg60'])
    return v_all.merge(f_all, on=['date', 'ticker'], how='outer')


def _compute_causal_exdiv_season_light(
    df: pd.DataFrame,
    actions_df: pd.DataFrame | None,
    window_calendar_days: int = 44,
    lookback_years: int = 3,
) -> np.ndarray:
    n = len(df)
    exp_drop = np.zeros(n, dtype=float)
    if actions_df is None or actions_df.empty or n == 0:
        return exp_drop
    act = actions_df.copy()
    act['ex_date'] = pd.to_datetime(act['ex_date']).astype('datetime64[ns]')
    act['ticker'] = act['ticker'].astype(str).str.strip()
    act['doy'] = act['ex_date'].dt.day_of_year.to_numpy(dtype=float)
    act['yr'] = act['ex_date'].dt.year.to_numpy(dtype=float)
    act['drop_ratio'] = pd.to_numeric(act['drop_ratio'], errors='coerce').fillna(0.0)
    by_tk = {tk: grp[['yr', 'doy', 'drop_ratio']].to_numpy(dtype=float) for tk, grp in act.groupby('ticker')}
    d_arr = pd.to_datetime(df['date'])
    doy_arr = d_arr.dt.day_of_year.to_numpy(dtype=float)
    yr_arr = d_arr.dt.year.to_numpy(dtype=float)
    tks = df['ticker'].astype(str).str.strip().to_numpy()
    for i in range(n):
        arr = by_tk.get(tks[i])
        if arr is None:
            continue
        my = (arr[:, 0] >= yr_arr[i] - lookback_years) & (arr[:, 0] < yr_arr[i])
        if not my.any():
            continue
        sub_a = arr[my]
        diff = (sub_a[:, 1] - doy_arr[i]) % 365.0
        hit = (diff > 0.0) & (diff <= float(window_calendar_days))
        if hit.any():
            exp_drop[i] = float(np.sum(sub_a[hit, 2]) / float(lookback_years))
    return np.clip(exp_drop, 0.0, 0.15)


def _tx_term_spread_from_taifex(taifex_df: pd.DataFrame | None, cal: pd.DatetimeIndex) -> pd.Series:
    if taifex_df is None or taifex_df.empty:
        return pd.Series(np.nan, index=cal)
    df = taifex_df.copy()
    df['trade_date'] = pd.to_datetime(df['trade_date'], errors='coerce').astype('datetime64[ns]')
    df['contract'] = df['contract'].astype(str).str.strip()
    df['expiry'] = df['expiry'].astype(str).str.strip()
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    reg = df.loc[
        df['session'].eq('regular')
        & df['contract'].eq('TX')
        & df['close'].gt(0)
        & df['expiry'].str.fullmatch(r'[0-9]{6}', na=False)
        & df['expiry'].ge(df['trade_date'].dt.strftime('%Y%m'))
    ].drop_duplicates(['trade_date', 'expiry'], keep='last').sort_values(['trade_date', 'expiry'])
    if reg.empty:
        return pd.Series(np.nan, index=cal)
    reg['rank'] = reg.groupby('trade_date').cumcount()
    front = reg.loc[reg['rank'].eq(0)].set_index('trade_date').reindex(cal)
    nxt = reg.loc[reg['rank'].eq(1)].set_index('trade_date').reindex(cal)
    return ((nxt['close'] - front['close']) / front['close']).clip(-0.06, 0.06)


def build_live_v7_frame(
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    global_macro_df: pd.DataFrame | None = None,
    taifex_df: pd.DataFrame | None = None,
    inst_df: pd.DataFrame | None = None,
    sbl_df: pd.DataFrame | None = None,
    valuation_df: pd.DataFrame | None = None,
    shareholding_df: pd.DataFrame | None = None,
    actions_df: pd.DataFrame | None = None,
    m2_yoy_df: pd.DataFrame | None = None,
    txo_skew_df: pd.DataFrame | None = None,
    live_evening: pd.DataFrame | None = None,
    cutoff_minutes_before_2000: int = 10,
) -> pd.DataFrame:
    """Build strictly causal V7 feature panel for live inference (ZERO lightgbm/catboost imports).

    Fixed-10 isolation is strictly enforced: market returns, downside betas, and cross-sectional
    z-scores (`f_xsz_*`) are computed exclusively from `TRAINING_TICKERS`.
    """
    cal = pd.DatetimeIndex(pd.to_datetime(calendar).astype('datetime64[ns]')).unique().sort_values()
    p = prices.copy()
    p['date'] = pd.to_datetime(p['date']).astype('datetime64[ns]')
    p['ticker'] = p['ticker'].astype(str).str.strip()
    p = p.sort_values(['date', 'ticker']).drop_duplicates(['date', 'ticker'], keep='last')
    if 'adj_close' not in p.columns:
        p['adj_close'] = p['close']
    if 'available_at' not in p.columns:
        p['available_at'] = p['date'].dt.tz_localize('Asia/Taipei') + pd.Timedelta(hours=16, minutes=30)

    # 1. Base structural & CAPM features (gives f_beta_shrunk, f_beta_overnight, f_volatility_60,
    #    f_intraday_vol_20, f_overnight_vol_60, f_tick_pct, f_return_1, f_sector_tf_return_1, etc.)
    panel = add_combo_features(p, cal, evening=live_evening)
    panel['date'] = pd.to_datetime(panel['date']).astype('datetime64[ns]')
    panel['ticker'] = panel['ticker'].astype(str).str.strip()

    # 2. Downside beta (`f_beta_dn`), tech/fin affinity (`f_emb_aff_techfin`), and T+1 direct price cols
    core = p.loc[p['ticker'].isin(TRAINING_TICKERS)]
    c_mat = core.pivot(index='date', columns='ticker', values='close').reindex(index=cal, columns=TRAINING_TICKERS)
    r_mat = c_mat.pct_change(1, fill_method=None)
    f10_mkt = r_mat.mean(axis=1).where(r_mat.notna().all(axis=1))
    mkt_dn_mask = f10_mkt < 0.0
    mkt_dn_r = f10_mkt.where(mkt_dn_mask)

    daily_tf = panel.drop_duplicates('date').set_index('date').reindex(cal)
    tf_ret1 = daily_tf['f_sector_tf_return_1'] if 'f_sector_tf_return_1' in daily_tf.columns else pd.Series(np.nan, index=cal)

    all_tks = sorted(panel['ticker'].unique())
    stk_extra = []
    for tk in all_tks:
        sp = p.loc[p['ticker'].eq(tk)].set_index('date').reindex(cal)
        close = sp['close'].where(sp['close'].gt(0))
        open_ = sp['open'].where(sp['open'].gt(0))
        high = sp['high'].where(sp['high'].gt(0))
        low = sp['low'].where(sp['low'].gt(0))
        ret1 = close.pct_change(1, fill_method=None)
        r_dn = ret1.where(mkt_dn_mask)
        cov_dn = r_dn.rolling(90, min_periods=15).cov(mkt_dn_r)
        var_dn = mkt_dn_r.rolling(90, min_periods=15).var().replace(0.0, np.nan)
        b_dn = (0.55 * (cov_dn / var_dn).clip(-0.5, 2.5).fillna(1.0) + 0.45 * 1.0).clip(0.1, 2.0)
        aff_tf = ret1.rolling(60, min_periods=25).corr(tf_ret1).clip(-0.9, 0.9)
        hl = (high - low).where(high > low)
        close_pos = ((close - low) / hl).clip(0.0, 1.0)
        overnight_1d = (open_ / close.shift(1) - 1.0).clip(-0.12, 0.12)
        stk_extra.append(
            pd.DataFrame(
                dict(
                    date=cal,
                    ticker=tk,
                    f_beta_dn=b_dn.to_numpy(dtype=float),
                    f_emb_aff_techfin=aff_tf.to_numpy(dtype=float),
                    f_close_pos=close_pos.to_numpy(dtype=float),
                    f_ret_1d=ret1.clip(-0.15, 0.15).to_numpy(dtype=float),
                    f_overnight_1d=overnight_1d.to_numpy(dtype=float),
                )
            )
        )
    panel = panel.drop(columns=[c for c in ('f_beta_dn', 'f_emb_aff_techfin', 'f_close_pos', 'f_ret_1d', 'f_overnight_1d') if c in panel.columns])
    panel = panel.merge(pd.concat(stk_extra, ignore_index=True), on=['date', 'ticker'], how='left', validate='one_to_one')

    # 3. Strictly T-1 institutional flows (5/10/20/60/120d + pos20 + total_20d)
    if inst_df is not None and not inst_df.empty:
        id_c = inst_df.copy()
        id_c['date'] = pd.to_datetime(id_c['date']).astype('datetime64[ns]')
        id_c['ticker'] = id_c['ticker'].astype(str).str.strip()
        if 'party' in id_c.columns and 'net' in id_c.columns:
            piv_inst = id_c.groupby(['date', 'ticker', 'party'])['net'].sum().unstack(fill_value=0.0).reset_index()
        else:
            # The timed collector appends eligible official receipts after the warmup.
            piv_inst = id_c.drop_duplicates(['date', 'ticker'], keep='last').rename(
                columns=dict(foreign_net='foreign', trust_net='trust', dealer_net='dealer'),
            )
    else:
        piv_inst = pd.DataFrame(columns=['date', 'ticker', 'foreign', 'trust', 'dealer'])

    inst_parts = []
    for tk in all_tks:
        sp = p.loc[p['ticker'].eq(tk)].set_index('date').reindex(cal)
        v20 = sp['volume'].rolling(20, min_periods=5).mean().clip(lower=1e4)
        d = pd.DataFrame({'date': cal, 'ticker': tk})
        si = piv_inst.loc[piv_inst['ticker'].eq(tk)].set_index('date').reindex(cal)
        has_i = si.notna().any(axis=1)
        for party in ('foreign', 'trust', 'dealer'):
            raw_s = si[party].fillna(0.0).where(has_i).shift(1) if party in si.columns else pd.Series(np.nan, index=cal)
            for w in (5, 10, 20, 60, 120):
                if party != 'foreign' and w in (5, 10, 60, 120):
                    continue
                d[f'f_inst_{party}_{w}d'] = (
                    raw_s.rolling(w, min_periods=max(3, w // 2)).sum() / (v20.shift(1) * float(w))
                ).clip(-0.5, 0.5).to_numpy(dtype=float)
            if party == 'foreign':
                d['f_inst_foreign_pos20'] = (
                    (raw_s > 0.0).where(raw_s.notna()).rolling(20, min_periods=10).mean().to_numpy(dtype=float)
                )
        d['f_inst_total_20d'] = (d['f_inst_foreign_20d'] + d['f_inst_trust_20d']).clip(-0.6, 0.6)
        inst_parts.append(d)
    inst_feat = pd.concat(inst_parts, ignore_index=True)
    drop_i = [c for c in inst_feat.columns if c.startswith('f_') and c in panel.columns]
    panel = panel.drop(columns=drop_i).merge(inst_feat, on=['date', 'ticker'], how='left', validate='one_to_one')

    # 4. SBL T-1 stock features
    if sbl_df is not None and not sbl_df.empty:
        _, sbs = build_sbl_features(sbl_df, p, cal)
        if not sbs.empty and 'f_sbl_net_flow_5d' in sbs.columns:
            panel = panel.drop(columns=[c for c in ('f_sbl_net_flow_5d',) if c in panel.columns]).merge(
                sbs[['date', 'ticker', 'f_sbl_net_flow_5d']], on=['date', 'ticker'], how='left', validate='one_to_one'
            )
    if 'f_sbl_net_flow_5d' not in panel.columns:
        panel['f_sbl_net_flow_5d'] = np.nan

    # 5. Global domain macro + yield-curve spreads + M2 YoY + TX term spread + TXO skew + 504d rolling z-scores
    dom_df = build_global_domain_macro_features(
        global_macro_df, cal, cutoff_minutes_before_2000=cutoff_minutes_before_2000
    ).set_index('date').reindex(cal)
    spr_df = _build_v7_global_spreads_light(
        global_macro_df, cal, cutoff_minutes_before_2000=cutoff_minutes_before_2000
    ).set_index('date').reindex(cal)

    dall = pd.DataFrame(index=cal)
    for c in ('f_dom_yc_30_5', 'f_dom_us5y_lvl', 'f_dom_us10y_lvl', 'f_dom_usdtwd_ma60', 'f_dom_avgo_ma60'):
        dall[c] = dom_df[c] if c in dom_df.columns else np.nan
    dall['f_dom_yc_30_10'] = spr_df['f_dom_yc_30_10']
    dall['f_dom_yc_10_5'] = spr_df['f_dom_yc_10_5']
    dall['f_macro_term_spread'] = spr_df['f_macro_term_spread']
    dall['f_tx_term_spread'] = _tx_term_spread_from_taifex(taifex_df, cal)

    # M2 YoY (slow monthly macro series, backward merge_asof)
    if m2_yoy_df is not None and not m2_yoy_df.empty:
        m2 = m2_yoy_df.copy()
        m2['date'] = pd.to_datetime(m2['date']).astype('datetime64[ns]')
        m2 = m2.dropna(subset=['date', 'f_macro_m2_yoy']).sort_values('date').drop_duplicates('date', keep='last')
        j_m2 = pd.merge_asof(pd.DataFrame({'date': cal}), m2[['date', 'f_macro_m2_yoy']], on='date', direction='backward')
        dall['f_macro_m2_yoy'] = j_m2['f_macro_m2_yoy'].to_numpy(dtype=float)
    else:
        dall['f_macro_m2_yoy'] = np.nan

    # TXO 10d skew (carried forward up to 10 trading days if unavailable on day T)
    if txo_skew_df is not None and not txo_skew_df.empty:
        txo = txo_skew_df.copy()
        txo['date'] = pd.to_datetime(txo['date']).astype('datetime64[ns]')
        txo = txo.dropna(subset=['date', 'f_txo_skew_10d']).sort_values('date').drop_duplicates('date', keep='last')
        j_txo = pd.merge_asof(
            pd.DataFrame({'date': cal}), txo[['date', 'f_txo_skew_10d']],
            on='date', direction='backward', tolerance=pd.Timedelta(days=14),
        )
        dall['f_txo_skew_10d'] = j_txo['f_txo_skew_10d'].to_numpy(dtype=float)
    else:
        dall['f_txo_skew_10d'] = np.nan

    m_new: dict[str, pd.Series] = {
        'f_dom_yc_30_10': dall['f_dom_yc_30_10'].astype(float),
        'f_dom_yc_10_5': dall['f_dom_yc_10_5'].astype(float),
        'f_dom_yc_30_5': dall['f_dom_yc_30_5'].astype(float),
        'f_macro_term_spread': dall['f_macro_term_spread'].astype(float),
        'f_macro_m2_yoy': dall['f_macro_m2_yoy'].astype(float),
        'f_tx_term_spread': dall['f_tx_term_spread'].astype(float),
        'f_txo_skew_10d': dall['f_txo_skew_10d'].astype(float),
    }
    for c in [*MACRO_ROLL_COLS, 'f_dom_yc_30_10', 'f_dom_yc_10_5']:
        s = dall[c].astype(float)
        rm = s.rolling(504, min_periods=126).mean()
        rs = s.rolling(504, min_periods=126).std().clip(lower=1e-4)
        m_new[f'{c}_rz504'] = ((s - rm) / rs).clip(-3.5, 3.5)
        m_new[f'{c}_d60'] = (s - s.shift(60)).clip(-5.0, 5.0)
    mdf = pd.DataFrame(m_new, index=cal).reset_index().rename(columns={'index': 'date'})
    panel = panel.drop(columns=[c for c in m_new if c in panel.columns]).merge(mdf, on='date', how='left', validate='many_to_one')

    # Also attach T+1 US/futures direct columns if present in dom_df / live_evening
    if global_macro_df is not None and not global_macro_df.empty:
        g_us = global_macro_df.copy()
        g_us['avail'] = pd.to_datetime(g_us['available_utc'], utc=True).astype('datetime64[ns, UTC]')
        cut_utc = pd.DataFrame({
            'date': cal,
            'cut_utc': (
                cal.tz_localize('Asia/Taipei') + pd.Timedelta(hours=20) - pd.Timedelta(minutes=cutoff_minutes_before_2000)
            ).tz_convert('UTC').astype('datetime64[ns, UTC]'),
        }).sort_values('cut_utc')
        us_t1 = pd.DataFrame({'date': cal})
        for sym, cname, is_diff in (('SMH', 'f_us_smh_ret', False), ('TSM', 'f_us_tsm_ret', False), ('SPY', 'f_us_spy_ret', False), ('^VIX', 'f_us_vix_chg', False)):
            s_g = g_us.loc[g_us['symbol'].eq(sym), ['avail', 'close']].dropna().sort_values('avail')
            if not s_g.empty:
                m = pd.merge_asof(cut_utc, s_g, left_on='cut_utc', right_on='avail', direction='backward', allow_exact_matches=True, tolerance=pd.Timedelta(days=10))
                ser = pd.Series(m['close'].to_numpy(dtype=float), index=cal)
                us_t1[cname] = (ser.diff(1) if is_diff else ser.pct_change(1, fill_method=None)).clip(-0.20, 0.20).to_numpy(dtype=float)
            else:
                us_t1[cname] = np.nan
        panel = panel.drop(columns=[c for c in us_t1.columns if c != 'date' and c in panel.columns]).merge(us_t1, on='date', how='left', validate='many_to_one')

    if live_evening is not None and not live_evening.empty and 'f_evening_tx_open' in live_evening.columns:
        ev = live_evening.copy()
        ev['date'] = pd.to_datetime(ev['date']).astype('datetime64[ns]')
        if 'f_fut_evening_open' not in ev.columns:
            ev['f_fut_evening_open'] = ev['f_evening_tx_open']
        if 'f_fut_te_minus_tx' not in ev.columns and 'f_evening_te_minus_tx' in ev.columns:
            ev['f_fut_te_minus_tx'] = ev['f_evening_te_minus_tx']
        ev_keep = [c for c in ('f_fut_evening_open', 'f_fut_te_minus_tx') if c in ev.columns]
        if ev_keep:
            panel = panel.drop(columns=[c for c in ev_keep if c in panel.columns]).merge(
                ev[['date', *ev_keep]].drop_duplicates('date', keep='last'), on='date', how='left', validate='many_to_one'
            )

    # 6. Full-55 strictly T-1 valuation & foreign shareholding + causal prior-3-year ex-div seasonality
    v7_stk = _build_v7_t1_val_fshr_light(valuation_df, shareholding_df, cal, all_tks)
    for c in ('f_v7_dy_t1', 'f_v7_pbr_t1', 'f_v7_fshr_t1', 'f_v7_fshr_chg60'):
        if c not in v7_stk.columns:
            v7_stk[c] = np.nan
    panel = panel.drop(columns=[c for c in ('f_v7_dy_t1', 'f_v7_pbr_t1', 'f_v7_fshr_t1', 'f_v7_fshr_chg60') if c in panel.columns])
    panel = panel.merge(v7_stk[['date', 'ticker', 'f_v7_dy_t1', 'f_v7_pbr_t1', 'f_v7_fshr_t1', 'f_v7_fshr_chg60']], on=['date', 'ticker'], how='left', validate='one_to_one')
    panel['f_causal_exdiv_season30'] = _compute_causal_exdiv_season_light(panel, actions_df)

    # 7. Fixed-10 ONLY Cross-Sectional Standardization (`f_xsz_*`)
    xsz_present = [c for c in XSZ_SOURCE_COLS if c in panel.columns]
    if xsz_present:
        f10_rows = panel.loc[panel['ticker'].isin(TRAINING_TICKERS), ['date', 'ticker', *xsz_present]]
        if not f10_rows.empty:
            st_m = {f'__m_{c}': f10_rows.groupby('date')[c].mean() for c in xsz_present}
            st_m.update({f'__s_{c}': f10_rows.groupby('date')[c].std().clip(lower=1e-4) for c in xsz_present})
            st_df = pd.DataFrame(st_m).reset_index()
            panel = panel.merge(st_df, on='date', how='left', validate='many_to_one')
            nx = {
                f'f_xsz_{c[2:]}': ((panel[c] - panel[f'__m_{c}']) / panel[f'__s_{c}']).clip(-3.5, 3.5)
                for c in xsz_present
            }
            drop_cols = [c for c in panel.columns if c.startswith(('__m_', '__s_')) or c in nx]
            panel = pd.concat([panel.drop(columns=drop_cols), pd.DataFrame(nx, index=panel.index)], axis=1)

    return panel.replace([np.inf, -np.inf], np.nan)
