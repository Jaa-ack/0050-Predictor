"""Standalone V3 paper-delivery aggregate publisher for the showcase site.

Kept strictly outside V3's frozen protocol hash and isolated from V2's active
site-publishing timer so live V1/V2 uploads are never disrupted. Enable on the
VM only after the showcase Worker and D1 migration 0003 are deployed.
"""
import argparse
import json
import os
from pathlib import Path
import re

from scripts.publish_paper_site import publish
from twquant.horizon_next.receipts import immutable_write

STRATEGY_FIELDS = frozenset((
    'strategy', 'date', 'target', 'target_date', 'matured', 'state',
    'expected', 'correct', 'answered', 'known',
    'predicted_up', 'changed_calls', 'night_input',
))
TARGETS = frozenset(('1', '5', '10', '30'))
STATES = frozenset(('pending', 'settled', 'missing_report', 'late', 'incomplete'))
V3_NIGHT_INPUTS = frozenset(('taifex_mis', 'missing'))


def load_v3_rows(root: Path) -> list[dict]:
    """Load and strictly validate aggregate-only V3 rows from root/results.json."""
    snapshot = json.loads((Path(root) / 'results.json').read_bytes())
    if snapshot.get('evidence') != 'paper_delivery' or not isinstance(snapshot.get('results'), list):
        raise ValueError('Expected paper_delivery aggregate results for V3')
    rows = []
    seen = set()
    for raw in snapshot['results']:
        if not isinstance(raw, dict) or set(raw) != STRATEGY_FIELDS:
            raise ValueError('V3 publish row must contain only the exact public aggregate fields')
        if raw['strategy'] != 'v3':
            raise ValueError('Standalone V3 publisher accepts only strategy="v3" rows')
        if raw['target'] not in TARGETS or raw['state'] not in STATES or raw['expected'] != 50:
            raise ValueError('Invalid V3 aggregate slot metadata')
        night = raw['night_input']
        if night is not None and (raw['target'] != '1' or night not in V3_NIGHT_INPUTS):
            raise ValueError('Invalid V3 night_input value')
        slot = (raw['date'], raw['target'])
        if slot in seen:
            raise ValueError('Duplicate V3 slot in results.json')
        seen.add(slot)
        rows.append(dict(raw))
    return sorted(rows, key=lambda r: (r['date'], int(r['target'])))


def _timer_text(dates: list[str], clocks: tuple[str, ...]) -> str:
    schedules = '\n'.join(f'OnCalendar={day} {clock} Asia/Taipei' for day in dates for clock in clocks)
    return f'''[Unit]
Description=0050 parallel V3 site publish schedule

[Timer]
{schedules}
Persistent=false
AccuracySec=20s

[Install]
WantedBy=timers.target
'''


def units(root: Path, app: Path, python: Path, credential: Path, formal: dict) -> dict[str, str]:
    """Generate hardened read-only systemd service & timer for V3 site sync."""
    for path in (root, app, python, credential):
        if not re.fullmatch(r'/[A-Za-z0-9._/-]+', str(path)):
            raise ValueError('Expected trusted absolute systemd paths')
    due = sorted({str(d) for d in formal['anchors']} | {str(t) for m in formal['targets'].values() for t in m.values()})
    service = f'''[Unit]
Description=0050 parallel V3 site publish
After=network-online.target time-sync.target

[Service]
Type=oneshot
User=twquant-pilot
UMask=0077
WorkingDirectory={app}
Environment=PYTHONPATH={app}:{app}/src
Environment=PYTHONDONTWRITEBYTECODE=1
Nice=10
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
LoadCredential=site:{credential}
ExecStart={python} -m scripts.publish_horizon_v3_site --root {root} publish
TimeoutStartSec=120
'''
    return {
        'twquant-horizon-v3-publish.service': service,
        'twquant-horizon-v3-publish.timer': _timer_text(due, ('16:45:00', '18:59:00', '20:32:00')),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    sub = parser.add_subparsers(dest='action', required=True)
    pub = sub.add_parser('publish')
    pub.add_argument('--dry-run', action='store_true')
    pub.add_argument('--probe', action='store_true')
    un = sub.add_parser('units')
    for key in ('app', 'python', 'credential', 'out'):
        un.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        if args.action == 'units':
            formal = json.loads((args.root / 'protocol.json').read_bytes())
            files = units(args.root, args.app, args.python, args.credential, formal)
            for name, text in files.items():
                immutable_write(args.out / name, text.encode('utf-8'))
            print(json.dumps(dict(ok=True, unit_files=len(files))))
            return 0
        rows = [] if args.probe else load_v3_rows(args.root)
        if args.dry_run:
            print(json.dumps(dict(ok=True, dry_run=True, rows=len(rows))))
            return 0
        cred_dir = os.environ.get('CREDENTIALS_DIRECTORY')
        if cred_dir and (Path(cred_dir) / 'site').is_file():
            cfg = json.loads((Path(cred_dir) / 'site').read_bytes())
            key, token = cfg['key'], cfg.get('service_token')
        else:
            key = os.environ['PAPER_STRATEGY_WRITE_KEY']
            token = os.environ.get('PAPER_SITE_SERVICE_TOKEN')
        pushed = publish(rows, key, service_token=token, probe=args.probe, version=3)
        print(json.dumps(dict(ok=True, strategy='v3', updated=pushed, rows=len(rows))))
        return 0
    except Exception as error:
        print(json.dumps(dict(ok=False, error=type(error).__name__, http_status=getattr(error, 'code', None))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
