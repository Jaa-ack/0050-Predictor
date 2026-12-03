"""Freeze and operate the isolated shadow protocol with independent receipts."""

from contextlib import closing, contextmanager
from datetime import date, datetime, time, timezone
import fcntl
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from scripts import opening_delivery, opening_membership
from scripts.operate_opening_horizons import forecast_frame, observed_bars, verified_sessions
from scripts.prepare_paper_operations import timer
from scripts.research_opening_book import bar_receipts
from ..horizon_paper import LOCAL, SETTLEMENT, cutoff_ns, is_price, make_predictions, schedules, summaries
from ..opening_gap import _sha
from ..opening_horizons import HORIZONS, GROUPS
from ..universe import DEFAULT_EVALUATION_TICKERS, TRAINING_TICKERS
from .features import build_panel
from .actions import economic_return, hurdle
from .receipts import ReceiptStore, clock, cutoff, digest, encoded, immutable_write, select_snapshot
from .validation import acceptance, grid, paired_scores


VARIANTS = ('baseline', 'wired', 'main', 'night')
TASK = 'horizon_next_shadow_2000_v1'
LEGACY_COLUMNS = tuple(c for group, names in GROUPS.items() if group != 'price' for c in names)
RUNTIME = Path(__file__).resolve().parents[3]/'artifacts'/'horizon-next'


def trusted_root(path):
    root = path.resolve()
    if root == RUNTIME or not root.is_relative_to(RUNTIME):
        raise ValueError('Select a private run below artifacts/horizon-next')
    return root


def source_sha():
    base = Path(__file__).resolve().parent
    files = [*base.glob('*.py'), *(base.parent / f'{name}.py' for name in
             ('features', 'horizon_paper', 'opening_horizons', 'opening_gap', 'universe'))]
    repository = base.parents[2]
    files.extend(repository/'scripts'/f'{name}.py' for name in
                 ('operate_opening_horizons', 'opening_delivery', 'opening_membership',
                  'research_opening_book', 'observe_horizon_factors'))
    return digest(encoded({str(path.relative_to(repository)): _sha(path) for path in sorted(files)}))


def runtime_versions():
    versions = {}
    for name in ('numpy','pandas','scipy','scikit-learn','joblib','lightgbm','catboost','ngboost','tabpfn','torch'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _schedule(sessions, start):
    index = sessions.index(start)
    if index == 0:
        raise ValueError('Frozen calendar needs a preceding exchange session')
    anchors = sessions[index:min(index+300,len(sessions)-max(HORIZONS))]
    if len(anchors) < 126:
        raise ValueError('Expected at least 126 future anchors with all maturities declared')
    return anchors, schedules(sessions, anchors)


def freeze(root, start, calendars, research, legacy, now):
    start = date.fromisoformat(start).isoformat()
    if start <= now.astimezone(LOCAL).date().isoformat() or root.exists():
        raise ValueError('Use a future anchor date and a new protocol directory')
    sessions = verified_sessions(calendars)
    anchors, _ = _schedule(sessions, start)
    report = json.loads((research/'report.json').read_bytes())
    legacy_protocol = json.loads((legacy/'protocol.json').read_bytes())
    versions = runtime_versions()
    if (tuple(report['training_tickers']) != TRAINING_TICKERS or report['evidence'] not in
            {'historical_proxy', 'observed_replay'} or report['code_sha256'] != source_sha()
            or report['evidence_inputs']['versions'] != versions
            or report['evidence_inputs']['receipt_evidence'] != 'observed' or report['evidence_inputs']['minute'] != 50
            or set(report['use_adjusted_prices']) != {str(h) for h in HORIZONS}
            or report['model_sha256'] != _sha(research/'models.joblib')
            or date.fromisoformat(report['training_as_of']) > now.astimezone(LOCAL).date()
            or tuple(legacy_protocol['trained_on']) != TRAINING_TICKERS
            or legacy_protocol['task'] != '2000_future_open_above_anchor_close_v1'
            or legacy_protocol['model_sha256'] != _sha(legacy/'models.joblib')):
        raise ValueError('Unexpected candidate or legacy artifact provenance')
    protocol = dict(task=TASK, frozen_at=now.isoformat(), start=start, market_calendar=sessions,
                    fixed_ten=TRAINING_TICKERS, horizons=HORIZONS, max_anchors=300,
                    code_sha256=source_sha(), runtime_versions=versions,
                    model_sha256=report['model_sha256'], research_sha256=_sha(research/'report.json'),
                    legacy_sha256=legacy_protocol['model_sha256'], legacy_choices=legacy_protocol['choices'],
                    legacy_protocol_sha256=_sha(legacy/'protocol.json'), initial_anchors=len(anchors),
                    use_adjusted_prices=report['use_adjusted_prices'],
                    primary_variant='main', cutoffs={'main':50,'night':55},
                    initial_calendar_fingerprints=[_sha(path) for path in calendars])
    root.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as workspace:
        stage = Path(workspace)/'protocol'
        stage.mkdir(mode=0o700)
        for source, target in [(research/'models.joblib', 'models.joblib'), (legacy/'models.joblib', 'legacy.joblib')]:
            shutil.copyfile(source, stage/target)
        (stage/'protocol.json').write_bytes(encoded(protocol))
        stage.rename(root)
    return _sha(root/'protocol.json')


def load(root, pin):
    path = root/'protocol.json'
    protocol = json.loads(path.read_bytes())
    if (_sha(path) != pin or protocol['task'] != TASK or tuple(protocol['fixed_ten']) != TRAINING_TICKERS
            or protocol['code_sha256'] != source_sha() or protocol['runtime_versions'] != runtime_versions()):
        raise ValueError('Protocol, code, or runtime fingerprint mismatch')
    sessions = protocol['market_calendar']
    previous = pin
    for file in sorted((root/'calendar-extensions').glob('*.json')):
        body = file.read_bytes()
        update = json.loads(body)
        if update['parent'] != previous or not file.name.endswith('-'+digest(body)+'.json'):
            raise ValueError('Calendar extension chain mismatch')
        sessions = [*sessions, *update['append']]
        previous = digest(body)
    protocol['market_calendar'] = sessions
    protocol['anchors'], protocol['targets'] = _schedule(sessions, protocol['start'])
    protocol['calendar_pin'] = previous
    return protocol


def extend(root, pin, calendars, now):
    protocol = load(root,pin)
    prior = protocol['market_calendar']
    requested = verified_sessions(calendars)
    append = [day for day in requested if day > prior[-1]]
    if (not append or int(append[0][:4]) != int(prior[-1][:4])+1
            or append[0] <= now.astimezone(LOCAL).date().isoformat()
            or [day for day in requested if day <= prior[-1]] != [day for day in prior if day[:4] in {s[:4] for s in requested}]):
        raise ValueError('Calendar extension must append future official years')
    body = encoded(dict(parent=protocol['calendar_pin'], append=append, source=[_sha(p) for p in calendars]))
    immutable_write(root/'calendar-extensions'/(append[0]+'-'+digest(body)+'.json'), body)
    return digest(body)


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root/'runner.lock').open('a') as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def _variant_id(pin, variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown shadow variant')
    return digest(encoded([pin,variant]))


def read(root, pin, variant, day):
    return opening_delivery.read_day(root/'shadow.sqlite', _variant_id(pin,variant), day)


def recover_committed(root, pin, variant, day):
    ledger = root/'shadow.sqlite'
    if not ledger.is_file():
        return None
    identity = _variant_id(pin,variant)
    with closing(opening_delivery._open(ledger)) as db:
        committed = opening_delivery._batch(db,identity,day)
    return opening_delivery._acknowledge(ledger,identity,day) if committed else None


def deliver(root, pin, variant, day, rows, start_ns, roster_sha, details, *, thresholds=None):
    ledger = root/'shadow.sqlite'
    identity = _variant_id(pin,variant)
    with closing(opening_delivery._open(ledger)) as db:
        existing = opening_delivery._batch(db,identity,day)
        if existing is None:
            stop = cutoff_ns(day)
            sent = opening_delivery.now_ns()
            if (not stop-900*10**9 <= start_ns < stop or sent < start_ns or len(rows) != 50
                    or any(set(values) != {str(h) for h in HORIZONS} or not all(
                        np.isfinite(p) and 0 <= p <= 1 for p in values.values()) for values in rows.values())):
                raise ValueError('Unexpected shadow clock or prediction grid')
            chosen = thresholds if thresholds is not None else {str(h): .5 for h in HORIZONS}
            if (set(chosen) != {str(h) for h in HORIZONS} or not all(0 < value < 1 for value in chosen.values())
                    or not all(re.fullmatch(r'[1-9][0-9]{3}', symbol) for symbol in rows)):
                raise ValueError('Invalid thresholds or constituent symbols')
            payload = encoded(dict(protocol=identity, parent_protocol=pin, session=day,
                evidence_kind='private_local_delivery', experiment='shadow', variant=variant, sent_ns=sent,
                cutoff_ns=stop, input_cutoff_ns=start_ns, rows=rows, thresholds=chosen,
                roster_sha256=roster_sha, details=details))
            with db:
                db.execute('INSERT OR IGNORE INTO batches VALUES (?,?,?,?)', (identity,day,payload,digest(payload)))
    return opening_delivery._acknowledge(ledger,identity,day)


def _verified_model(path, expected):
    if _sha(path) != expected:
        raise ValueError('Unexpected frozen model fingerprint')
    return joblib.load(path)


def _legacy_wired(frame, snapshot):
    events = snapshot.features()
    events = events.loc[events.feature.isin(LEGACY_COLUMNS) & events.effective_date.eq(snapshot.day)]
    for column, observations in events.groupby('feature',sort=True):
        by_ticker = observations.set_index('ticker').value
        frame[column] = frame.ticker.map(by_ticker)
        if '*' in by_ticker and column in (*GROUPS['us'],*GROUPS['night'],*GROUPS['fx']):
            frame[column] = frame[column].fillna(by_ticker['*'])
    return frame


def _bar_snapshot(path, market, symbols, day, sessions):
    columns = ['date','ticker','open','high','low','close','volume','available_at']
    history = pd.read_parquet(path, columns=[*columns,'retrieved_at'],
                             filters=[('ticker','in',sorted(symbols))])
    as_of = cutoff(day,50)
    timestamps = pd.to_datetime(history.retrieved_at, utc=True)
    history = history.loc[timestamps.le(as_of) & history.date.lt(pd.Timestamp(day)), columns]
    history = history.assign(warmup=True)
    official = []
    for path in sorted(market.glob('????????.json')):
        if path.stem > day.replace('-',''):
            continue
        doc = json.loads(path.read_bytes())
        received = clock(doc['received_at'])
        if received <= as_of:
            official.extend(dict(row, available_at=received) for row in observed_bars(
                path,symbols,as_of.tz_convert(LOCAL).to_pydatetime()))
    actual = pd.DataFrame(official, columns=columns).assign(warmup=False)
    # A first-hand bar acquired late must remain late when it replaces a warmed row.
    observed = (pd.concat([history,actual],ignore_index=True).drop_duplicates(['date','ticker'],keep='last')
                if not actual.empty else history)
    dates = pd.DatetimeIndex([value for value in sessions if observed.date.min() <= pd.Timestamp(value) <= pd.Timestamp(day)])
    return observed.loc[observed.date.isin(dates)], dates


def targets_with_actions(rows, snapshot):
    data = rows.copy()
    data['economic_return'] = np.nan
    data['f_mechanical_hurdle'] = np.nan
    if snapshot is None:
        return data
    actions = snapshot.actions()
    for row in data.itertuples():
        if not is_price(row.reference_close) or pd.isna(row.target_date):
            continue
        target = pd.Timestamp(row.target_date).date().isoformat()
        if not snapshot.action_known(row.ticker,target):
            continue
        a,b = hurdle(actions,row.ticker,snapshot.day,target)
        actual = getattr(row, 'actual_return', np.nan)
        opening = row.reference_close*(1+actual)
        adjusted, threshold = economic_return(opening,row.reference_close,a,b)
        data.loc[row.Index,['economic_return','f_mechanical_hurdle']] = (adjusted, threshold)
    return data


def issue(root, pin, variant, history, market, membership):
    with locked(root):
        protocol = load(root,pin)
        start = opening_delivery.now_ns()
        now = datetime.fromtimestamp(start//10**9,LOCAL)
        day = now.date().isoformat()
        if day not in protocol['targets']:
            raise ValueError('Today is outside the declared shadow calendar')
        existing = recover_committed(root,pin,variant,day)
        if existing is not None:
            return existing
        minute = 50 if variant == 'main' else 55
        if not cutoff(day,minute).value <= start < cutoff_ns(day):
            raise ValueError('Run after the frozen input snapshot and before 20:00')
        store = ReceiptStore(root/'receipts')
        receipts = store.history(day,'observed')
        selected = select_snapshot(receipts,day,55 if variant == 'night' else 50,'observed')
        immutable_write(root/'snapshots'/day/(selected.fingerprint+'.json'), encoded(selected.payload()))
        calendar = protocol['market_calendar']
        previous = calendar[calendar.index(day)-1]
        roster = opening_membership.for_session(membership, date.fromisoformat(day), date.fromisoformat(previous),
                                               as_of=cutoff(day,50).to_pydatetime())
        if not roster:
            raise ValueError('No verified constituent roster')
        symbols = sorted(roster['tickers'])
        details = dict(snapshot_sha256=selected.fingerprint, calendar_sha256=protocol['calendar_pin'],
                       snapshot_cutoff_ns=cutoff(day,selected.minute).value, maturity=protocol['targets'][day])
        if variant in {'baseline','wired'}:
            legacy = _verified_model(root/'legacy.joblib',protocol['legacy_sha256'])
            base = forecast_frame(history, market, symbols, day, now, None, calendar)
            if variant == 'wired':
                base = _legacy_wired(base,selected)
            rows, thresholds = make_predictions(base,symbols,legacy,protocol['legacy_choices'])
            details['available_features'] = {key:int(base[key].notna().sum()) for key in LEGACY_COLUMNS}
        else:
            models = _verified_model(root/'models.joblib',protocol['model_sha256'])
            all_symbols = set((*symbols,*TRAINING_TICKERS,*DEFAULT_EVALUATION_TICKERS))
            prices, dates = _bar_snapshot(history,market,all_symbols,day,calendar)
            prior_days = {doc['day'] for _,doc in receipts if doc['day'] < day and pd.Timestamp(doc['day']) in dates}
            snapshots = {prior:select_snapshot(receipts,prior,selected.minute,'observed') for prior in prior_days}
            snapshots[day] = selected
            # Price/action-history dates use the same receipt windows as training.
            if prices.empty:
                frame = pd.DataFrame(index=pd.Index(sorted(all_symbols), name='ticker')).reset_index()
                frame['reference_close'] = np.nan
                panels = {True:frame, False:frame}
            else:
                panels = {}
                for adjusted in set(protocol['use_adjusted_prices'].values()):
                    frame = build_panel(prices,dates,snapshots,adjusted=adjusted)
                    panels[adjusted] = (frame.loc[frame.date.eq(pd.Timestamp(day))].set_index('ticker')
                                        .reindex(sorted(all_symbols)).reset_index())
            thresholds = {str(h): .5 for h in HORIZONS}
            rows = {symbol:{} for symbol in symbols}
            details['forecasts'] = {}
            for h in HORIZONS:
                frame = panels[protocol['use_adjusted_prices'][str(h)]]
                data = targets_with_actions(frame.assign(target_date=pd.Timestamp(protocol['targets'][day][str(h)])),selected)
                result = models[h].predict_details(data)
                values = result.astype(object).where(result.notna(),None)
                for ticker, explanation in zip(data.ticker,values.to_dict('records'),strict=True):
                    details['forecasts'].setdefault(ticker,{})[str(h)] = explanation
                    if ticker in rows:
                        rows[ticker][str(h)] = explanation['probability_up']
        return deliver(root,pin,variant,day,rows,start,roster['receipt_sha256'],details,thresholds=thresholds)


def settle(root, pin, market, membership, now):
    protocol = load(root,pin)
    now = now.astimezone(LOCAL)
    target_grid = {d: t for d,t in protocol['targets'].items() if d <= now.date().isoformat()}
    ready = {date.fromisoformat(value) for value in set(target_grid) |
             {target for endpoints in target_grid.values() for target in endpoints.values()}
             if datetime.combine(date.fromisoformat(value),SETTLEMENT,LOCAL) <= now}
    prices, metadata = bar_receipts(market, sorted(ready))
    ready_sessions = {str(day) for day in ready}
    markets = {str(day): value for day,value in prices.items() if clock(metadata[day]['received_at']) <= now}
    batches = {variant:{d:read(root,pin,variant,d) for d in target_grid} for variant in VARIANTS}
    roster = {}
    calendar = protocol['market_calendar']
    for day in target_grid:
        previous = calendar[calendar.index(day)-1]
        verified = opening_membership.for_session(membership,date.fromisoformat(day),date.fromisoformat(previous),
                                                   as_of=cutoff(day,50).to_pydatetime())
        roster[day] = verified['tickers'] if verified else []
        for branch in batches.values():
            if branch[day] and (not verified or branch[day]['roster_sha256'] != verified['receipt_sha256']
                                or set(branch[day]['rows']) != set(roster[day])):
                branch[day] = None
    panel = grid(roster)
    eligible = []
    for row in panel.itertuples(index=False):
        day = row.date.date().isoformat()
        target = target_grid[day][str(row.horizon)]
        if target not in ready_sessions:
            continue
        opened = markets.get(target,{}).get(row.ticker,(None,None))[0]
        close = markets.get(day,{}).get(row.ticker,(None,None))[1]
        record = dict(date=row.date,ticker=row.ticker,horizon=row.horizon,
                      actual_return=opened/close-1 if is_price(opened) and is_price(close) else np.nan)
        for variant, branch in batches.items():
            batch = branch[day]
            record[variant] = batch['rows'][row.ticker][str(row.horizon)] if batch else np.nan
            record[variant+'_timely'] = bool(batch and batch['observed_ns'] < cutoff_ns(day))
            record[variant+'_threshold'] = batch['thresholds'][str(row.horizon)] if batch else .5
            forecasts = batch['details'].get('forecasts',{}) if batch else {}
            values = forecasts.get(row.ticker,{}).get(str(row.horizon),{})
            record[variant+'_confidence'] = values.get('confidence')
        eligible.append(record)
    comparisons, gates = {}, {}
    if eligible:
        panel = pd.DataFrame(eligible)
        mature = {str(h): panel.loc[panel.horizon.eq(h),'date'].nunique() for h in HORIZONS}
        for candidate, reference in [('wired','baseline'),('main','baseline'),('night','main')]:
            comparisons[candidate] = paired_scores(panel,candidate,reference)
            if candidate == 'main':
                timely = {str(h):panel.loc[panel.horizon.eq(h)].groupby('date').main_timely.all().sum() for h in HORIZONS}
                gates = acceptance(comparisons[candidate],mature,timely)
    return dict(evidence='shadow_delivery', protocol=pin, calendar_sha256=protocol['calendar_pin'],
        as_of=now.isoformat(), comparisons=comparisons, acceptance=gates,
        delivery={variant:summaries(target_grid,branch,markets,now,rosters=roster) for variant,branch in batches.items()})


def export_units(root, pin, workspace, python, history, market, membership, receipts):
    protocol = load(root,pin)
    for path in (root,workspace,python,history,market,membership,receipts):
        if not re.fullmatch(r'/[A-Za-z0-9._/-]+',str(path)):
            raise ValueError('Systemd paths must be absolute and unambiguous')
    common = f'{python} -m twquant.horizon_next --root {root}'
    commands = {'import': (f'{common} collect-features --official {receipts}', ['19:48:00','19:54:00']),
                'forecast': (f'{common} forecast --pin {pin} --history {history} --market {market} --membership {membership}',
                             ['19:51:00','19:55:01','19:58:00']),
                'settle': (f'{common} settle --pin {pin} --market {market} --membership {membership}', ['20:08:00'])}
    result = {}
    for kind,(command,times) in commands.items():
        unit = 'twquant-horizon-next-'+kind
        dates = protocol['anchors'] if kind != 'settle' else sorted(set(protocol['anchors']) |
                {target for xs in protocol['targets'].values() for target in xs.values()})
        result[unit+'.timer'] = timer('shadow '+kind,dates,times)
        result[unit+'.service'] = f'''[Unit]
Description=0050 isolated horizon shadow {kind}
[Service]
Type=oneshot
User=twquant-pilot
WorkingDirectory={workspace}
UMask=0077
Environment=PYTHONPATH={workspace}:{workspace}/src
Environment=OMP_NUM_THREADS=1
Environment=OPENBLAS_NUM_THREADS=1
PrivateNetwork=true
PrivateTmp=true
ProtectHome=true
ProtectSystem=strict
NoNewPrivileges=true
ReadWritePaths={root}
TimeoutStartSec=145
ExecStart={command}
'''
    return result
