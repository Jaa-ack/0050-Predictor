"""Loopback-only inspection of the shadow ledger, with fixed read routes."""

from datetime import date, datetime
from html import escape
from typing import Literal

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..horizon_paper import LOCAL
from ..opening_horizons import HORIZONS
from .operations import read


STYLE = """
body{background:#f5f6f3;color:#1a2925;font:16px system-ui;margin:0}
main{max-width:1050px;margin:auto;padding:48px 24px}
h1{font-size:clamp(25px,4vw,38px);margin:0 0 20px}
form{display:flex;gap:12px;flex-wrap:wrap;align-items:end;margin:24px 0}
label{display:grid;gap:5px}input,select,button{font:inherit;padding:8px;border:1px solid #899890;border-radius:5px}
button{background:#234a3d;color:#fff}table{border-collapse:collapse;width:100%;white-space:nowrap}
th,td{padding:12px 9px;text-align:right;border-bottom:1px solid #cdd8d0}
th:first-child,td:first-child{text-align:left}.table{overflow-x:auto}small{color:#435d51}
"""


def pct(value):
    return '—' if value is None else f'{value:.2%}'


def create_app(root, pin):
    app = FastAPI(title='0050 影子預測',docs_url=None,redoc_url=None,openapi_url=None)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','[::1]'])

    @app.get('/',response_class=HTMLResponse)
    def page(day: date | None = None, ticker: str = Query('2330',pattern=r'(?:[0-9]{4,6}|IX0001)'),
             variant: Literal['main','night'] = 'main'):
        session = str(day or datetime.now(LOCAL).date())
        delivery = read(root,pin,variant,session)
        forecasts = delivery['details']['forecasts'].get(ticker) if delivery else None
        if not delivery:
            content = '<p>尚無影子發報</p>'
        elif not forecasts:
            content = '<p>這個標的在本批次沒有預測</p>'
        else:
            header = ('期限','上漲機率','經濟報酬','波動','機械門檻','信心','狀態','價量／籌碼／跨市場／公告／機械權重')
            cells = ''.join(f'<th scope="col">{escape(label)}</th>' for label in header)
            output = []
            states = {'stress':'高波動','heated':'過熱','quiet':'盤整','event':'事件'}
            for horizon in HORIZONS:
                evidence = forecasts[str(horizon)]
                metrics = [pct(evidence[k]) for k in ('probability_up','economic_mean','economic_sigma','hurdle','confidence')]
                state = max(states, key=lambda s:evidence.get('state_'+s,0))
                weights = ' / '.join(pct(evidence.get('weight_'+k)) for k in
                                     ('price','flow','cross_market','events','mechanical_prior'))
                label = '方向回退' if evidence['direction_fallback'] else states[state]
                content_cells = ''.join(f'<td>{escape(value)}</td>' for value in [*metrics,label,weights])
                output.append(f'<tr><th scope="row">T+{horizon}</th>{content_cells}</tr>')
            timely = '準時' if delivery['observed_ns'] < delivery['cutoff_ns'] else '遲報'
            content = (f'<p>影子發報 · {timely}</p><div class="table"><table><thead><tr>{cells}</tr>'
                       f'</thead><tbody>{"".join(output)}</tbody></table></div>')
        options = ''.join(f'<option value="{value}"{" selected" if value == variant else ""}>{label}</option>'
                          for value,label in [('main','19:50 主版'),('night','19:55 夜盤版')])
        return HTMLResponse(f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>0050 影子預測</title>
<style>{STYLE}</style></head><body><main><h1>0050 影子預測</h1>
<form method="get"><label>錨點日<input type="date" name="day" value="{escape(session)}" required></label>
<label>標的<input name="ticker" value="{escape(ticker)}" required></label>
<label>收件窗口<select name="variant">{options}</select></label><button type="submit">查詢</button></form>
{content}</main></body></html>""",headers={'Cache-Control':'no-store',
    'Content-Security-Policy':"default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'"})

    return app
