"""Read the dated 0050 in-kind basket and stock holdings from Yuanta's published PCF page."""
import hashlib
import json
import os
from datetime import date, datetime, time, timezone
from pathlib import Path
import re
import shutil
import ssl
from tempfile import NamedTemporaryFile, TemporaryDirectory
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
    import requests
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


def for_session(root, day, prior, *, as_of=None):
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
        if received >= stop or (as_of is not None and received > as_of):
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


DAILY = 'yuanta_0050_daily_pcf_v1'
PINNED = ('opening_membership.py','opening_delivery.py','opening_forward.py','audit_opening_delivery.py')


def _rule():
    if __package__:
        from . import opening_trial_rule
    else:
        import opening_trial_rule
    return opening_trial_rule


def freeze_daily(parent, parent_sha, output, prior):
    rule = _rule()
    fixed = rule.load(parent)
    if output.exists():
        raise FileExistsError(output)
    now = datetime.now(timezone.utc)
    first = date.fromisoformat(fixed['sessions'][0])
    if (rule.digest((parent/'protocol.json').read_bytes()) != parent_sha
            or first <= now.astimezone(LOCAL).date() or prior >= first):
        raise ValueError('Expected the pinned future study and its preceding session')
    files = {name: Path(__file__).with_name(name).read_bytes() for name in PINNED}
    protocol = dict(fixed,universe_policy=DAILY,parent_sha256=parent_sha,previous_session=str(prior),
                    frozen_at=now.isoformat(),implementation={k:rule.digest(v) for k,v in files.items()})
    body = json.dumps(protocol,indent=2,allow_nan=False).encode()
    output.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)/'study'
        stage.mkdir(mode=0o700)
        (stage/'parent').mkdir(mode=0o700)
        for name in ('protocol.json','protocol.sha256','rule.py'):
            shutil.copyfile(parent/name,stage/'parent'/name)
            (stage/'parent'/name).chmod(0o400)
        for name, data in {**files,'protocol.json':body,'protocol.sha256':rule.digest(body).encode()}.items():
            (stage/name).write_bytes(data)
            (stage/name).chmod(0o400)
        stage.rename(output)
    return rule.digest(body)


def load_protocol(bundle, rule):
    if not (bundle/'parent').is_dir():
        fixed = rule.load(bundle)
        if 'universe_policy' in fixed:
            raise ValueError('Unexpected membership policy in fixed protocol')
        return fixed
    body = (bundle/'protocol.json').read_bytes()
    doc = json.loads(body)
    parent = rule.load(bundle/'parent')
    if (rule.digest(body) != (bundle/'protocol.sha256').read_text() or doc['universe_policy'] != DAILY
            or doc['parent_sha256'] != rule.digest((bundle/'parent/protocol.json').read_bytes())
            or any(doc[k] != v for k,v in parent.items() if k != 'frozen_at')
            or set(doc['implementation']) != set(PINNED)):
        raise ValueError('Invalid daily membership protocol')
    for name in PINNED:
        pinned = doc['implementation'][name]
        if (rule.digest((bundle/name).read_bytes()) != pinned
                or rule.digest(Path(__file__).with_name(name).read_bytes()) != pinned):
            raise ValueError('Use the pinned daily membership implementation')
    return doc


def session_symbols(protocol, root, day, *, as_of=None):
    if protocol.get('universe_policy') != DAILY:
        return protocol['tickers'], None
    index = protocol['sessions'].index(str(day))
    prior = protocol['sessions'][index-1] if index else protocol['previous_session']
    receipt = for_session(root/'daily-membership',day,date.fromisoformat(prior),as_of=as_of)
    if receipt is None:
        return protocol['tickers'], None
    return sorted(receipt['tickers']), receipt['receipt_sha256']


def _receipt_files(root, day):
    result = []
    for path in sorted((root/'daily-membership'/str(day)).glob('*.json')):
        info = path.stat()
        result.append((path.name,info.st_dev,info.st_ino,info.st_size,info.st_ctime_ns,info.st_mtime_ns))
    return result


def prepare_symbols(protocol, root, day):
    # Take the identity before reading. A revision during parsing triggers a fresh read at the cutoff.
    return _receipt_files(root,day), session_symbols(protocol,root,day)


def confirm_symbols(protocol, root, day, prepared):
    identities, selected = prepared
    return selected if _receipt_files(root,day) == identities else session_symbols(protocol,root,day)


def audit_path(root, protocol, sha):
    if protocol.get('universe_policy') == DAILY:
        return root/f'delivery-audit-{sha}.json'
    return root/'delivery-audit.json'


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Freeze a separate daily-basket protocol before the first decision')
    for key in ('parent','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--parent-sha256',required=True)
    parser.add_argument('--previous-session',required=True,type=date.fromisoformat)
    args = parser.parse_args()
    print(freeze_daily(args.parent,args.parent_sha256,args.out,args.previous_session))
