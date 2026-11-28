"""Read the dated 0050 in-kind basket and stock holdings from Yuanta's published PCF page."""
import hashlib
import json
import os
from datetime import date, datetime, time, timezone
from pathlib import Path
import re
import requests
import ssl
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

URL = 'https://www.yuantaetfs.com/tradeInfo/pcf/0050'
LOCAL = ZoneInfo('Asia/Taipei')
MAX_BYTES = 4_000_000


def _one(pattern, text):
    matches = re.findall(pattern, text)
    if len(matches) != 1:
        raise ValueError('Missing or ambiguous Yuanta basket field')
    return matches[0]


def parse(body, received_at):
    if len(body) > MAX_BYTES:
        raise ValueError('Unexpected Yuanta page size')
    page = body.decode('utf-8')
    html, marker, state = page.partition('window.__NUXT__=(function(')
    if not marker or marker in state:
        raise ValueError('Missing or ambiguous issuer state')
    state, end, _ = state.partition('));</script>')
    source, separator, arguments = state.rpartition('}(')
    if not end or not separator:
        raise ValueError('Incomplete issuer page state')
    names = source.partition(')')[0].split(',')
    # Read literal bindings without evaluating JavaScript. Other values are unused placeholders.
    tokens = re.findall(r'"(?:[^"\\]|\\.)*"|[^,]+', arguments)
    if (','.join(tokens) != arguments or len(set(names)) != len(names)
            or any(not re.fullmatch(r'"(?:[^"\\]|\\.)*"|null|true|false|-?[\d.]+|\{\}|Array\(\d+\)', t)
                   for t in tokens)):
        raise ValueError('Unsupported issuer bindings')
    bindings = dict(zip(names, tokens, strict=True))

    def literal(token):
        return json.loads(bindings.get(token, token))

    if literal(_one(r'routePath:([^},]+)', source)) != '/tradeInfo/pcf/0050':
        raise ValueError('Unexpected fund identity')

    def stocks(field, code):
        rows = _one(field+r':\[([^\]]*)\]', source)
        entries = re.findall(r'\{[^{}]+\}', rows)
        if ','.join(entries) != rows:
            raise ValueError('Unrecognized stock row')
        result = [literal(_one(r'(?:\{|,)'+code+r':([^,}]+)', entry)) for entry in entries]
        if len(result) != 50 or len(set(result)) != 50 or not all(
                isinstance(s,str) and re.fullmatch(r'[1-9][0-9]{3}',s) for s in result):
            raise ValueError('Expected fifty distinct stock codes')
        return result

    basket = stocks('FundComposition','stkcd')
    holdings = stocks('StockWeights','code')
    if html.count('股票實物申贖</h3>') != 1:
        raise ValueError('Missing or ambiguous in-kind basket section')
    visible = html.split('股票實物申贖</h3>', 1)[1]
    preview = re.findall(r'股票代碼</span>\s*<span[^>]*>([0-9]{4})</span>', visible)
    if preview not in (basket[:5], basket):
        raise ValueError('Displayed basket does not match embedded stock data')
    applies = date.fromisoformat(_one(r'公告日期：\s*<span[^>]*>([0-9/]{10})</span>',html).replace('/','-'))
    trading = date.fromisoformat(_one(r'交易日期:\s*<br[^>]*>([0-9/]{10})<',visible).replace('/','-'))
    posted = datetime.fromisoformat(_one(r'上傳時間：\s*<span[^>]*>([0-9 :\-]{19})</span>',html)).replace(tzinfo=LOCAL)
    received = datetime.fromisoformat(received_at)
    if received.tzinfo is None or posted > received or posted.date() < trading or trading >= applies:
        raise ValueError('Invalid issuer calendar or receipt time')
    return dict(effective_date=str(applies), trade_date=str(trading), posted_at=posted.isoformat(),
                received_at=received_at, tickers=basket, holdings=holdings, page_sha256=hashlib.sha256(body).hexdigest())


def preserve(root, body, received_at, *, sessions=None):
    info = parse(body, received_at)
    if sessions is not None and info['effective_date'] not in sessions:
        raise ValueError('Published basket is outside the frozen calendar')
    folder = root / info['effective_date']
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    record = json.dumps(dict(source=URL, received_at=received_at, html=body.decode('utf-8')),
                        ensure_ascii=False).encode()
    dest = folder / (hashlib.sha256(record).hexdigest()+'.json')
    with NamedTemporaryFile(dir=folder, delete=False) as fp:
        name = Path(fp.name)
        try:
            fp.write(record)
            fp.flush()
            os.fsync(fp.fileno())
            try:
                os.link(name,dest)
            except FileExistsError:
                pass
        finally:
            name.unlink(missing_ok=True)
    return info


def fetch(root, sessions):
    # Use the host's trusted CA chain when available.
    cafile = ssl.get_default_verify_paths().cafile
    with requests.get(URL, timeout=(8,25), stream=True, verify=cafile or True, allow_redirects=False) as response:
        if response.status_code != 200:
            raise ValueError('Yuanta basket unavailable')
        body = bytearray()
        for chunk in response.iter_content(65536):
            body.extend(chunk)
            if len(body) > MAX_BYTES:
                raise ValueError('Oversized issuer basket page')
        received = datetime.now(timezone.utc).isoformat()
    return preserve(root, bytes(body), received, sessions=sessions)


def for_session(root, day, prior):
    stop = datetime.combine(day,time(8,59),LOCAL)
    eligible = []
    for path in sorted((root / str(day)).glob('*.json')):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != path.stem:
            raise ValueError('Basket receipt fingerprint mismatch')
        record = json.loads(raw)
        if record['source'] != URL:
            raise ValueError('Unexpected issuer source')
        received = datetime.fromisoformat(record['received_at'])
        if received >= stop:
            continue
        data = parse(record['html'].encode(),record['received_at'])
        if data['effective_date'] != str(day):
            raise ValueError('Basket stored under wrong session')
        data['receipt_sha256'] = path.stem
        eligible.append((datetime.fromisoformat(data['posted_at']), received, data))
    if not eligible:
        return None
    latest = max(e[0] for e in eligible)
    versions = [(receipt,data) for posted,receipt,data in eligible if posted == latest]
    if len({(d['trade_date'],tuple(sorted(d['tickers'])),tuple(sorted(d['holdings']))) for _,d in versions}) != 1:
        raise ValueError('Conflicting issuer baskets with the same publication time')
    chosen = min(versions, key=lambda v:v[0])[1]
    return chosen if chosen['trade_date'] == str(prior) else None
