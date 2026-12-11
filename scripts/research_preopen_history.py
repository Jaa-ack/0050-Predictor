"""Reconstruct the active pre-open strategy on the official 175-anchor panel."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts.operate_preopen_paper import MODELS
from scripts.operate_top3_paper import historical_overnight
from scripts.research_top3_transfers import END, KEYS, SHORT_END, START, load_bundles, score_window
from twquant.horizon_paper import LOCAL
from twquant.horizon_v3 import predict_portable_v3
from twquant.horizon_v7_portable import predict_portable_v7
from twquant.opening_gap import _sha, _write_json
from twquant.opening_horizons import HORIZONS
from twquant.universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS


def horizon_metrics(rows: pd.DataFrame) -> dict:
    windows = {'126': rows.loc[rows['date'].le(SHORT_END)], '175': rows}
    return {
        days: {str(horizon): score_window(group) for horizon, group in window.groupby('horizon')}
        for days, window in windows.items()
    }


def evaluate(release: Path, research: Path, out: Path) -> int:
    from scripts.run_v7_optimization import _attach_v7_joint, _build_full_panels, _paired_block_bootstrap

    models, digests = load_bundles(release, names=MODELS)
    history, extended, calendar, cal_ext, constituents, _, macro, valuation, ownership, actions = _build_full_panels(research)
    dates = cal_ext[(cal_ext >= START) & (cal_ext <= END)]
    if len(dates) != 175 or sum(dates <= SHORT_END) != 126 or len(set(constituents)) != 50:
        raise ValueError('Unexpected exchange calendar or constituent roster')
    symbols = sorted(set(constituents) | set(DEFAULT_EVALUATION_TICKERS))
    grid = pd.MultiIndex.from_product([dates, symbols], names=['date', 'ticker'])
    rows = extended.set_index(['date', 'ticker']).reindex(grid).reset_index()
    eligible = rows['reference_close'].gt(0)
    _, apply_overnight = historical_overnight(calendar, cal_ext, macro)
    short = predict_portable_v3(models[MODELS[0]], apply_overnight(rows.loc[eligible]))
    print('Completed frozen short model on the shared official grid', flush=True)

    # Match the research-time input alignment used to export the frozen pre-open model.
    preopen_macro = macro.assign(
        available_utc=pd.to_datetime(macro['available_utc'], utc=True) - pd.Timedelta(hours=12, minutes=30),
    )
    _, preopen = _attach_v7_joint(history, extended, preopen_macro, valuation, ownership, actions)
    long_rows = preopen.set_index(['date', 'ticker']).reindex(grid).reset_index().loc[eligible]
    long = predict_portable_v7(models[MODELS[1]], long_rows, horizons=(5, 10, 30))
    forecast = pd.concat([short.loc[short['horizon'].eq(1)], long], ignore_index=True)
    if (
        len(forecast) != int(eligible.sum()) * len(HORIZONS)
        or forecast.duplicated(KEYS).any()
        or not forecast['probability_up'].between(0, 1).all()
    ):
        raise ValueError('Unexpected frozen predictions')
    targets = pd.concat([
        rows[['date', 'ticker', f'target_date_{h}', f'return_{h}']].rename(
            columns={f'target_date_{h}': 'target_date', f'return_{h}': 'actual_return'},
        ).assign(horizon=h)
        for h in HORIZONS
    ], ignore_index=True)
    scored = targets.merge(forecast, on=KEYS, how='left', validate='one_to_one')
    primary = scored.loc[scored['ticker'].isin(constituents)]
    if len(primary) != 175 * 50 * len(HORIZONS):
        raise ValueError('Incomplete historical grid')
    weakest = {}
    paired = {}
    for h, slots in primary.groupby('horizon'):
        by_stock = {ticker: score_window(group)['accuracy'] for ticker, group in slots.groupby('ticker')}
        weakest[str(h)] = sorted(
            ((ticker, accuracy) for ticker, accuracy in by_stock.items() if accuracy is not None),
            key=lambda pair: (pair[1], pair[0]),
        )[:5]
        known = slots.loc[slots['actual_return'].notna()]
        up = known['actual_return'].gt(0)
        hit = known['probability_up'].notna() & known['probability_up'].ge(known['threshold']).eq(up)
        paired[str(h)] = _paired_block_bootstrap(
            known['date'].to_numpy(), hit.to_numpy(), up.to_numpy(), block_len=h,
        )

    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    predictions_path = out / 'predictions.parquet'
    scored.to_parquet(predictions_path, index=False)
    roster_source = Path('artifacts/horizon-next/history-acquisition-20261207/roster/yuanta-pcf.html')
    report = dict(
        evidence_kind='historical_reconstruction', actual_issue_days=0, generated_at=datetime.now(LOCAL).isoformat(),
        start=str(START.date()), short_end=str(SHORT_END.date()), end=str(END.date()),
        model_sha256=digests, training_universe=TRAINING_TICKERS, roster_sha256=_sha(roster_source),
        constituents=horizon_metrics(primary), weakest_five_175d=weakest, paired_175d_vs_always_up=paired,
        transfers={ticker: horizon_metrics(scored.loc[scored['ticker'].eq(ticker)]) for ticker in DEFAULT_EVALUATION_TICKERS},
        predictions_sha256=_sha(predictions_path), source_runner_sha256=_sha(Path(__file__)),
    )
    _write_json(out / 'report.json', report)
    return len(scored)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, default=Path('artifacts/horizon-next/top3-release-20261209'))
    parser.add_argument('--research', type=Path, default=Path('artifacts/horizon-next/v7-pyramid-20261209'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(f'Completed {evaluate(args.release, args.research, args.out)} distinct historical slots', flush=True)


if __name__ == '__main__':
    main()
