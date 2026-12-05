"""TDD tests for the standalone parallel V3 VM operations script."""

from datetime import datetime, timedelta
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from scripts import opening_delivery, opening_membership
from scripts import parallel_horizon_paper_v3 as v3
from tests.test_horizon_structural_combo import _synthetic_full_market
from twquant.horizon_next.receipts import digest, encoded, immutable_write
from twquant.horizon_paper import LOCAL, TARGETS, cutoff_ns, schedules
from twquant.horizon_structural_combo import ComboConfig, add_combo_features, fit_combo_suite
from twquant.horizon_v3 import export_portable_v3
from twquant.opening_gap import _sha
from twquant.opening_horizons import HORIZONS, build_targets
from twquant.universe import TRAINING_TICKERS


def _build_mock_vm_env(tmp_path: Path):
    """Create a realistic isolated V1 reference runtime + portable V3 model."""
    prices, cal, evening, fut, sm, ss = _synthetic_full_market(days=310, seed=707)
    panel = add_combo_features(prices, cal, evening=evening, futures_struct=fut, slow_market=sm, slow_stock=ss)
    targets = build_targets(prices, cal, sorted(prices['ticker'].unique()))
    frame = targets.merge(panel, on=['date', 'ticker'], how='left', validate='one_to_one', suffixes=('', '_p'))
    frame = frame.drop(columns=[c for c in frame.columns if c.endswith('_p')])

    cfg = ComboConfig(
        use_futures_struct=True, formulation='student_t_hurdle', fit_mu_shift=False,
        reconciliation='path_reconciled', training_days=120, calibration_days=40,
    )
    suite = fit_combo_suite(frame, cal, cal[260], cfg)
    members = {h: [('ST__B', suite, 1.0)] for h in HORIZONS}
    portable = export_portable_v3(members, metadata={'source': 'mock_test'})
    portable['code_sha256'] = v3.fingerprint()
    portable_path = tmp_path / 'v3_portable.json'
    portable_path.write_bytes(encoded(portable))

    # Build a synthetic V1 reference runtime with 160 future calendar sessions
    ref_dir = tmp_path / 'v1_runtime'
    (ref_dir / 'market').mkdir(parents=True)
    (ref_dir / 'membership').mkdir(parents=True)

    # Warmup history covering 90 sessions ending on 2026-12-04
    warm_dates = pd.bdate_range('2026-07-31', periods=91)
    future_dates = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=170)
    full_cal = [str(d.date()) for d in warm_dates.append(future_dates)]
    start = str(future_dates[0].date())
    anchors_v1 = [str(warm_dates[-1].date()), *full_cal[len(warm_dates):len(warm_dates) + 125]]

    tickers50 = list(TRAINING_TICKERS) + [f'{2000 + i}' for i in range(40)]
    rng = np.random.default_rng(123)
    warm_rows = []
    for tk in (*tickers50, '0050'):
        px = 100.0 + float(rng.uniform(-20, 80))
        for d in warm_dates[:-1]:
            op = round(px * float(1.0 + rng.normal(0, 0.008)), 2)
            cl = round(op * float(1.0 + rng.normal(0, 0.012)), 2)
            hi = round(max(op, cl) * 1.01, 2)
            lo = round(min(op, cl) * 0.99, 2)
            warm_rows.append(
                dict(
                    date=d,
                    ticker=tk,
                    open=op,
                    high=hi,
                    low=lo,
                    close=cl,
                    adj_close=cl,
                    volume=5_000_000.0,
                    available_at=pd.Timestamp(d, tz=LOCAL) + pd.Timedelta(hours=14),
                    retrieved_at=pd.Timestamp(d, tz=LOCAL) + pd.Timedelta(hours=14),
                )
            )
            px = cl
    warm_df = pd.DataFrame(warm_rows)
    warm_df.to_parquet(ref_dir / 'warmup-history.parquet', index=False)

    # Create valid V1 protocol.json
    model_dummy = ref_dir / 'models.joblib'
    model_dummy.write_bytes(b'dummy-v1-model')
    v1_proto = dict(
        task='2000_future_open_above_anchor_close_v1',
        trained_on=list(TRAINING_TICKERS),
        frozen_at='2026-12-03T14:00:00+08:00',
        market_calendar=full_cal,
        anchors=anchors_v1,
        targets=schedules(full_cal, anchors_v1),
        choices={str(h): {'model': 'price_linear', 'threshold': 0.5} for h in HORIZONS},
        model_sha256=_sha(model_dummy),
        research_sha256='0' * 64,
    )
    immutable_write(ref_dir / 'protocol.json', encoded(v1_proto))

    # Write official TWSE bar files for warm_dates[-1] and start (future_dates[0])
    def _write_twse_bar(day_ts, received_iso):
        dstr = day_ts.strftime('%Y%m%d')
        data_rows = [[tk, '5,000,000', '100.5', '102.0', '99.5', '101.0'] for tk in tickers50]
        doc = dict(
            url=f'https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={dstr}&type=ALLBUT0999&response=json',
            received_at=received_iso,
            data=dict(
                stat='OK',
                date=dstr,
                tables=[dict(fields=['證券代號', '成交股數', '開盤價', '最高價', '最低價', '收盤價'], data=data_rows)],
            ),
        )
        immutable_write(ref_dir / 'market' / f'{dstr}.json', encoded(doc))

    _write_twse_bar(warm_dates[-1], f'{warm_dates[-1].date()}T16:00:00+08:00')
    _write_twse_bar(future_dates[0], f'{future_dates[0].date()}T16:05:00+08:00')

    # Write verified 50-stock Yuanta PCF membership receipt for start
    prior_day = str(warm_dates[-1].date())
    comp = ','.join(f'{{stkcd:"{t}"}}' for t in tickers50)
    wts = ','.join(f'{{code:"{t}"}}' for t in tickers50)
    preview_html = ''.join(f'股票代碼</span><span>{t}</span>' for t in tickers50[:5])
    html = (
        f'公告日期：<span>{start.replace("-", "/")}</span>'
        f'上傳時間：<span>{prior_day} 21:00:00</span>'
        f'股票實物申贖</h3>交易日期:<br>{prior_day.replace("-", "/")}<br>{preview_html}'
        f'<script>window.__NUXT__=(function(a){{return {{routePath:a,FundComposition:[{comp}],StockWeights:[{wts}]}}}}("/tradeInfo/pcf/0050"));</script>'
    )
    opening_membership.preserve(ref_dir / 'membership', html.encode('utf-8'), f'{start}T08:30:00+08:00', sessions=full_cal)

    return ref_dir, portable_path, start, tickers50, future_dates


def test_v3_stage_check_units_and_strict_fingerprint_pinning(tmp_path):
    ref_dir, portable_path, start, _, _ = _build_mock_vm_env(tmp_path)
    v3_root = tmp_path / 'v3_runtime'
    now = datetime(2026, 12, 5, 13, 30, tzinfo=LOCAL)

    staged = v3.stage(v3_root, ref_dir, portable_path, start, now)
    assert staged['state'] == 'frozen'
    assert staged['start'] == start
    assert staged['anchors'] == 126
    assert (v3_root / 'protocol.json').is_file()
    assert (v3_root / 'v3_model.json').is_file()

    pin, proto, model, v1_proto = v3.load(v3_root, ref_dir)
    assert len(pin) == 64
    assert proto['anchors'][0] == start
    assert len(proto['anchors']) == 126
    assert set(model['horizons']) == {'1', '5', '10', '30'}

    # Generate hardened systemd units & timers
    files = v3.units(v3_root, ref_dir, Path('/opt/v3/app'), Path('/opt/venv/bin/python'), proto, v1_proto)
    expected_names = {
        f'twquant-horizon-v3-{name}.{ext}'
        for name in ('roster', 'aux', 'night', 'forecast', 'settle')
        for ext in ('service', 'timer')
    }
    assert set(files) == expected_names
    assert 'ProtectSystem=strict' in files['twquant-horizon-v3-forecast.service']
    assert 'NoNewPrivileges=true' in files['twquant-horizon-v3-forecast.service']
    assert '19:52:00' in files['twquant-horizon-v3-forecast.timer']

    # Tampering with v3_model.json MUST fail strict pin check!
    (v3_root / 'v3_model.json').chmod(0o600)
    (v3_root / 'v3_model.json').write_text('{}')
    with pytest.raises(ValueError):
        v3.load(v3_root, ref_dir)


def test_v3_issue_idempotent_and_settle_three_way_comparison(tmp_path):
    ref_dir, portable_path, start, tickers50, future_dates = _build_mock_vm_env(tmp_path)
    v3_root = tmp_path / 'v3_runtime'
    now_stage = datetime(2026, 12, 5, 13, 30, tzinfo=LOCAL)
    v3.stage(v3_root, ref_dir, portable_path, start, now_stage)
    pin, proto, model, v1_proto = v3.load(v3_root, ref_dir)

    # Sync roster and market from reference into V3 root
    v3.sync_sources(v3_root, ref_dir, start)
    v3.sync_market(v3_root, ref_dir, v3.inputs(proto, start), future_dates[0].date())

    # Simulate issuance at 19:52:00 on anchor date `start` (strictly before 20:00!)
    t_issue = cutoff_ns(start) - 480 * 10**9
    with patch.object(opening_delivery, 'now_ns', return_value=t_issue):
        batch1 = v3.issue(v3_root, proto, model, pin, start, ref_dir / 'warmup-history.parquet')
        # Retry must return the EXACT same first batch without overwriting!
        batch2 = v3.issue(v3_root, proto, model, pin, start, ref_dir / 'warmup-history.parquet')

    assert batch1['observed_ns'] == batch2['observed_ns']
    assert batch1['observed_ns'] < cutoff_ns(start)
    assert len(batch1['rows']) == 50
    for tk in tickers50:
        for h in TARGETS:
            p = batch1['rows'][tk][h]
            assert 1e-6 <= p <= 1.0 - 1e-6
    assert batch1['details']['sources']['night'] in ('missing', 'taifex_mis')

    # Rehearsal mode must NOT touch deliveries.sqlite!
    rehearsal = v3.rehearse(v3_root, proto, model, start, ref_dir / 'warmup-history.parquet', as_of=datetime.fromisoformat(f'{start}T19:49:59+08:00'))
    assert rehearsal['slots'] == 200
    assert rehearsal['timely_ready'] is True

    # Settle after T+1 target date arrives
    t1_date = proto['targets'][start]['1']
    t1_compact = t1_date.replace('-', '')
    t1_rows = [[tk, '5,000,000', '103.0', '104.0', '102.0', '103.5'] for tk in tickers50]
    immutable_write(
        v3_root / 'market' / f'{t1_compact}.json',
        encoded(
            dict(
                url=f'https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={t1_compact}&type=ALLBUT0999&response=json',
                received_at=f'{t1_date}T16:10:00+08:00',
                data=dict(stat='OK', date=t1_compact, tables=[dict(fields=['證券代號', '成交股數', '開盤價', '最高價', '最低價', '收盤價'], data=t1_rows)]),
            )
        ),
    )
    settle_now = datetime.fromisoformat(f'{t1_date}T16:31:00+08:00')
    eval_doc, rows_public = v3.settle_report(v3_root, ref_dir, None, proto, v1_proto, pin, settle_now)
    assert eval_doc['evidence'] == 'paper_delivery'
    assert eval_doc['v3']['1']['matured_days'] == 1
    assert eval_doc['v3']['1']['expected'] == 50
    assert eval_doc['v3']['1']['known'] == 50
    assert any(r['strategy'] == 'v3' and r['date'] == start and r['target'] == '1' and r['matured'] for r in rows_public)
