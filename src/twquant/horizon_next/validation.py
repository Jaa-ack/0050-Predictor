"""Fixed-ten time splits, paired full-grid scoring, and private experiment registry."""

from contextlib import contextmanager, closing
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from ..opening_horizons import HORIZONS, decision_time
from ..universe import TRAINING_TICKERS
from .receipts import encoded


KEYS = ['date', 'ticker', 'horizon']
SEED = 20261203


def uniqueness(rows, calendar):
    """One market exposure per anchor in (T, target], shared by its stocks."""
    calendar = pd.DatetimeIndex(calendar)
    dates = rows[['date', 'target_date']].drop_duplicates()
    if dates.date.duplicated().any():
        raise ValueError('An anchor must have a single market endpoint')
    left = calendar.get_indexer(dates.date) + 1
    right = calendar.get_indexer(dates.target_date) + 1
    if np.any(left == 0) or np.any(right < left):
        raise ValueError('Exposure requires a positive interval on the exchange calendar')
    changes = np.zeros(len(calendar)+1)
    np.add.at(changes, left, 1)
    np.add.at(changes, right, -1)
    concurrent = changes.cumsum()
    reciprocal = np.divide(1., concurrent, out=np.zeros_like(concurrent), where=concurrent > 0)
    cumulative = np.r_[0., reciprocal.cumsum()]
    weights = (cumulative[right] - cumulative[left]) / (right-left)
    return rows.date.map(pd.Series(weights, index=dates.date)).to_numpy()


def fixed_rows(rows):
    core = rows.loc[rows.ticker.isin(TRAINING_TICKERS)].copy()
    if set(core.ticker) != set(TRAINING_TICKERS):
        raise ValueError('Expected mature outcomes for each of the fixed ten stocks')
    return core


def mature_before(rows, start):
    return (rows.target_date.lt(start) & pd.to_datetime(rows.label_available_at, utc=True).lt(decision_time(start))
            & rows.actual_return.notna())


def split(rows, calendar, test_start, horizon, *, training_days=756, calibration_days=252, selection_days=126):
    calendar = pd.DatetimeIndex(calendar)
    position = calendar.get_loc(pd.Timestamp(test_start))
    core = fixed_rows(rows)

    def before(boundary, count):
        stop = boundary - horizon
        start = stop - count
        if start < 0:
            raise ValueError('Insufficient exchange history for a purged split')
        eligible = fixed_rows(core.loc[core.date.isin(calendar[start:stop]) & mature_before(core, calendar[boundary])])
        return start, eligible

    selection_start, selection = before(position, selection_days)
    calibration_start, calibration = before(selection_start, calibration_days)
    _, train = before(calibration_start, training_days)
    return train, calibration, selection


def grid(rosters):
    records = []
    for day, tickers in sorted(rosters.items()):
        tickers = list(tickers)
        if tickers and (len(tickers) != 50 or len(set(tickers)) != 50):
            raise ValueError('Expected a verified 50-stock roster or unknown slots')
        names = tickers or [f'unknown_{i+1:02d}' for i in range(50)]
        records.extend((pd.Timestamp(day), symbol, h) for symbol in names for h in HORIZONS)
    return pd.DataFrame(records, columns=KEYS)


def _returns_and_hits(rows, name):
    known = rows.actual_return.notna()
    actual = rows.actual_return.gt(0)
    probability = rows[name]
    timely = rows.get(name+'_timely', pd.Series(True, index=rows.index)).fillna(False).astype(bool)
    valid = probability.between(0, 1) & timely
    cutoff = rows.get(name+'_threshold', .5)
    return known, actual, valid, known & valid & probability.ge(cutoff).eq(actual)


def _probability_scores(y, p):
    if not len(y):
        return dict(brier=None, log_loss=None)
    bounded = np.clip(p, 1e-9, 1-1e-9)
    return dict(brier=float(np.mean((p-y)**2)),
                log_loss=float(np.mean(-y*np.log(bounded)-(1-y)*np.log1p(-bounded))))


def _risk_coverage(group, correct, answered, candidate):
    name = candidate+'_confidence' if candidate+'_confidence' in group else 'confidence'
    if name not in group:
        return []
    by_confidence = (group.loc[answered & group[name].notna()].assign(correct=correct)
                     .sort_values([name,'date','ticker'],ascending=[False,True,True]))
    curve = []
    for fraction in (.25,.5,.75,1.):
        retained = by_confidence.iloc[:int(np.ceil(len(by_confidence)*fraction))]
        if len(retained):
            curve.append(dict(coverage=len(retained)/len(group), errors=int((~retained.correct).sum()),
                              error_rate=float((~retained.correct).mean())))
    return curve


def _interval(delta, length, draws, seed, engine):
    n = len(delta)
    if n < 2:
        return dict(length=length, lower=None, upper=None, approximate_nonoverlap_windows=n/length)
    if engine == 'arch':
        from arch.bootstrap import CircularBlockBootstrap

        dist = np.array([values[0][0].mean() for values in CircularBlockBootstrap(length, delta, seed=seed).bootstrap(draws)])
    else:
        starts = np.random.default_rng(seed).integers(n, size=(draws, (n+length-1)//length, 1))
        indices = ((starts + np.arange(length)) % n).reshape(draws, -1)[:, :n]
        dist = delta[indices].mean(axis=1)
    low, high = np.quantile(dist, [.025, .975])
    return dict(length=length, lower=float(low), upper=float(high), approximate_nonoverlap_windows=n/length,
                p_one_sided=float((1+np.count_nonzero(dist-delta.mean() >= delta.mean()))/(draws+1)))


def paired_scores(rows, candidate='candidate', reference='reference', *, draws=2500, engine='numpy'):
    if rows.empty or rows.duplicated(KEYS).any() or engine not in {'numpy', 'arch'}:
        raise ValueError('Expected unique evaluation keys and a supported bootstrap')
    report = {}
    for horizon, group in rows.groupby('horizon', sort=True):
        known, actual, answered, hit = _returns_and_hits(group, candidate)
        _, _, baseline_answered, baseline_hit = _returns_and_hits(group, reference)
        common = known & answered & baseline_answered
        score = _probability_scores(actual[common].astype(float).to_numpy(), group.loc[common, candidate].to_numpy())
        baseline_score = _probability_scores(actual[common].astype(float).to_numpy(), group.loc[common, reference].to_numpy())
        stocks = (group.loc[~group.ticker.str.startswith('unknown_')].assign(hit=hit)
                  .groupby('ticker').hit.agg(['sum', 'size', 'mean']).sort_index().sort_values('mean', kind='stable'))
        delta = hit.astype(int)-baseline_hit.astype(int)
        daily = delta.groupby(group.date, sort=True).mean().to_numpy()
        block = max(5, int(horizon))
        offsets = [float(daily[i::horizon].mean()) for i in range(min(horizon, len(daily)))]
        recall = {name: float(hit[mask].mean()) if mask.any() else None for name, mask in
                  [('up', known & actual), ('not_up', known & ~actual)]}
        weak = stocks.head()
        rank_ics = []
        for _, day in group.loc[known & answered].groupby('date'):
            if day[candidate].nunique() > 1 and day.actual_return.nunique() > 1:
                rank_ics.append(float(day[candidate].corr(day.actual_return, method='spearman')))
        baseline_brier = baseline_score['brier']
        report[str(horizon)] = dict(expected=len(group), known=int(known.sum()), answered=int(answered.sum()),
            correct=int(hit.sum()), accuracy=float(hit.mean()), baseline_accuracy=float(baseline_hit.mean()),
            fixed_up_accuracy=float((known & actual).mean()), fixed_not_up_accuracy=float((known & ~actual).mean()),
            coverage=float(answered.mean()), unknown_roster_slots=int(group.ticker.str.startswith('unknown_').sum()),
            probability_common=int(common.sum()), probability_coverage=float(common.mean()), **score,
            baseline_brier=baseline_brier, baseline_log_loss=baseline_score['log_loss'],
            brier_skill=1-score['brier']/baseline_brier if baseline_brier else None, recall=recall,
            balanced_accuracy=float(np.mean(list(recall.values()))) if None not in recall.values() else None,
            weakest=weak.index.tolist(), weakest_mean=float(weak['mean'].mean()) if len(weak) else None,
            minimum_stock_accuracy=float(stocks['mean'].iloc[0]) if len(stocks) else None,
            by_stock={ticker: dict(correct=int(row.sum), expected=int(row.size)) for ticker, row in
                      zip(stocks.index, stocks[['sum','size']].itertuples(index=False), strict=True)},
            rank_ic=float(np.mean(rank_ics)) if rank_ics else None, rank_ic_days=len(rank_ics),
            rescued=int((hit & ~baseline_hit).sum()), added_errors=int((~hit & baseline_hit).sum()),
            risk_coverage=_risk_coverage(group,hit,answered,candidate),
            date_delta=float(daily.mean()), interval=_interval(daily, block, draws, SEED, engine),
            sensitivity=_interval(daily, block*2, draws, SEED, engine), nonoverlap_offsets=offsets)
    return report


def acceptance(report, mature_days, timely_days):
    p_values = []
    gates = {}
    for h, metrics in report.items():
        required = 300 if h == '30' else 126
        enrolled = mature_days[h] >= required
        gates[h] = dict(confirmed_window=enrolled, passed=False)
        p = metrics['interval'].get('p_one_sided') if enrolled else None
        if p is not None:
            p_values.append((p, h))
    # Keep all four prespecified comparisons in the family even before T+30 matures.
    keep_rejecting = True
    for index, (p, h) in enumerate(sorted(p_values)):
        keep_rejecting = keep_rejecting and p <= .05/(len(HORIZONS)-index)
        m = report[h]
        gates[h]['passed'] = bool(keep_rejecting and timely_days[h] >= (300 if h == '30' else 126)
            and m['expected'] == m['known'] == m['answered'] and not m['unknown_roster_slots']
            and m['minimum_stock_accuracy'] is not None and m['minimum_stock_accuracy'] >= .75
            and m['balanced_accuracy'] is not None and m['balanced_accuracy'] > .5
            and all(x > 0 for x in m['recall'].values())
            and m['accuracy'] > max(m['fixed_up_accuracy'], m['fixed_not_up_accuracy'])
            and m['interval']['lower'] > 0
            and m['brier'] is not None and m['brier'] <= m['baseline_brier'])
    return gates


@contextmanager
def trial(root, hypothesis, inputs):
    root = Path(root)
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    file = root/'trials.sqlite'
    os.close(os.open(file, os.O_CREAT | os.O_RDWR, 0o600))
    with closing(sqlite3.connect(file)) as db:
        with db:
            db.execute('''CREATE TABLE IF NOT EXISTS trials (
                id INTEGER PRIMARY KEY AUTOINCREMENT, started TEXT NOT NULL, hypothesis TEXT NOT NULL,
                inputs BLOB NOT NULL, status TEXT NOT NULL, result BLOB)''')
            ident = db.execute('INSERT INTO trials(started,hypothesis,inputs,status) VALUES (?,?,?,?)',
                               (datetime.now(timezone.utc).isoformat(), hypothesis, encoded(inputs), 'running')).lastrowid
        result = {}
        try:
            yield ident, result
        except BaseException as exc:
            with db:
                db.execute('UPDATE trials SET status=?,result=? WHERE id=?',
                           ('failed', encoded({'error': type(exc).__name__}), ident))
            raise
        else:
            with db:
                db.execute('UPDATE trials SET status=?,result=? WHERE id=?', ('complete', encoded(result), ident))
