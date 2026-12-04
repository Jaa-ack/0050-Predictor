"""Serve the current four-horizon showcase and local aggregate settlements."""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse


def create_horizon_app(root: Path, site: Path):
    app = FastAPI(title='0050 Predict',docs_url=None,redoc_url=None,openapi_url=None)
    if not (site/'index.html').is_file():
        raise FileNotFoundError('Specify the current showcase source directory')

    @app.get('/')
    def index():
        return FileResponse(site/'index.html')

    @app.get('/showcase.css')
    def stylesheet():
        return FileResponse(site/'showcase.css')

    @app.get('/showcase.js')
    def javascript():
        return FileResponse(site/'showcase.js')

    @app.get('/api/results')
    def results(strategies: str = ''):
        try:
            snapshot = json.loads((root/'results.json').read_bytes())
        except FileNotFoundError:
            return {'results':[]}
        except ValueError as error:
            raise HTTPException(503,'Paper aggregate is unavailable') from error
        if snapshot.get('evidence') != 'paper_delivery' or not isinstance(snapshot.get('results'),list):
            raise HTTPException(503,'Paper aggregate is unavailable')
        if strategies == 'all':
            try:
                protocol = json.loads((root/'protocol.json').read_bytes())
            except (OSError, ValueError):
                protocol = {}
            label = 'v2' if protocol.get('task') == '2000_future_open_above_anchor_close_v2' else 'v1'
            return {'results': [dict(row, strategy=label) for row in snapshot['results']]}
        return {'results':snapshot['results']}

    return app
