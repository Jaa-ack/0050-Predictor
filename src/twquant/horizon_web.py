"""Serve the current four-horizon showcase and local aggregate settlements."""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse


TASK_STRATEGY = {
    '2000_future_open_above_anchor_close_v1': 'v1',
    '2000_future_open_above_anchor_close_v2': 'v2',
    '2000_future_open_above_anchor_close_v3': 'v3',
}

PREOPEN_FIELDS = frozenset(('date', 'target', 'target_date', 'matured', 'state', 'issued_at',
                           'constituents', 'transfers'))


def _strategy_label(directory: Path, snapshot: dict) -> str:
    explicit = snapshot.get('strategy')
    if explicit in ('v1', 'v2', 'v3'):
        return explicit
    try:
        protocol = json.loads((directory / 'protocol.json').read_bytes())
    except (OSError, ValueError):
        protocol = {}
    return TASK_STRATEGY.get(protocol.get('task'), 'v1')


def _read_root_results(directory: Path, *, all_strategies: bool) -> list[dict]:
    try:
        snapshot = json.loads((directory / 'results.json').read_bytes())
    except FileNotFoundError:
        return []
    except ValueError as error:
        raise HTTPException(503, 'Paper aggregate is unavailable') from error
    if snapshot.get('evidence') != 'paper_delivery' or not isinstance(snapshot.get('results'), list):
        raise HTTPException(503, 'Paper aggregate is unavailable')
    rows = snapshot['results']
    if not all_strategies:
        return rows
    label = _strategy_label(directory, snapshot)
    return [dict(row, strategy=row.get('strategy') or label) for row in rows]


def create_horizon_app(root: Path, site: Path, extra_roots: tuple[Path, ...] | list[Path] = ()):
    app = FastAPI(title='0050 Predict', docs_url=None, redoc_url=None, openapi_url=None)
    if not (site / 'index.html').is_file():
        raise FileNotFoundError('Specify the current showcase source directory')
    roots = [Path(root), *(Path(p) for p in extra_roots)]

    @app.get('/')
    def index():
        return FileResponse(site / 'index.html')

    @app.get('/showcase.css')
    def stylesheet():
        return FileResponse(site / 'showcase.css')

    @app.get('/showcase.js')
    def javascript():
        return FileResponse(site / 'showcase.js')

    @app.get('/api/preopen-results')
    def preopen_results():
        path = roots[0] / 'preopen-public-results.json'
        try:
            snapshot = json.loads(path.read_bytes())
            if snapshot.get('evidence') != 'paper_delivery' or not isinstance(snapshot.get('results'), list):
                raise ValueError('Invalid evidence')
            for row in snapshot['results']:
                if set(row) != PREOPEN_FIELDS or any(
                    not isinstance(cell, list) or len(cell) != 3 or not isinstance(cell[0], str)
                    or not all(value is None or isinstance(value, bool) for value in cell[1:])
                    for scope in ('constituents', 'transfers') for cell in row[scope]
                ):
                    raise ValueError('Invalid direction data')
        except FileNotFoundError:
            return {'results': []}
        except (OSError, ValueError, TypeError, AttributeError) as error:
            raise HTTPException(503, 'Paper directions are unavailable') from error
        return {'results': snapshot['results']}

    @app.get('/api/results')
    def results(strategies: str = ''):
        all_strategies = strategies == 'all'
        if not all_strategies:
            return {'results': _read_root_results(roots[0], all_strategies=False)}
        merged = {}
        for directory in roots:
            for row in _read_root_results(directory, all_strategies=True):
                key = (row.get('strategy', 'v1'), str(row.get('date', '')), str(row.get('target', '')))
                merged[key] = row
        ordered = sorted(
            merged.values(),
            key=lambda r: (str(r.get('date', '')), int(r.get('target', 0)), str(r.get('strategy', 'v1'))),
        )
        return {'results': ordered}

    return app
