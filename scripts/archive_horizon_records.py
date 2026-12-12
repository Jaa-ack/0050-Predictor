"""Save private 20:00 execution records and export Site aggregates on demand."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess

from twquant.horizon_paper import LOCAL
from twquant.opening_compare import _save


SITE_FIELDS = ('date', 'target', 'target_date', 'matured', 'state',
               'expected', 'correct', 'answered', 'known')
SERVICES = ('collect-roster', 'forecast', 'settle')
STATUS_FIELDS = ('Result', 'ExecMainStartTimestamp', 'ExecMainExitTimestamp', 'ExecMainStatus')


def read_paper_snapshot(path):
    snapshot = json.loads(path.read_bytes())
    if not isinstance(snapshot, dict) or snapshot.get('evidence') != 'paper_delivery':
        raise ValueError('Expected paper delivery evidence')
    return snapshot


def site_payload(root):
    snapshot = read_paper_snapshot(root/'results.json')
    return dict(version=2, results=[{name: row[name] for name in SITE_FIELDS}
                                   for row in snapshot['results']])


def save_daily(root, now, services):
    if now.utcoffset() is None:
        raise ValueError('Expected an aware recording time')
    now = now.astimezone(LOCAL)
    directory = root/'records'
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory/f'{now.date()}.json'
    report = dict(as_of=now.isoformat(), services=services, site_payload=site_payload(root),
                  evaluation=read_paper_snapshot(root/'evaluation.json'))
    _save(path, report)
    return path


def service_status():
    status = {}
    for task in SERVICES:
        command = ['systemctl', 'show', '--property='+','.join(STATUS_FIELDS),
                   f'twquant-horizon-{task}.service']
        response = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
        values = dict(line.split('=', 1) for line in response.stdout.splitlines() if '=' in line)
        status[task] = {key: values.get(key) for key in STATUS_FIELDS}
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--export', action='store_true', help='Return only the Site v2 envelope')
    args = parser.parse_args()
    os.umask(0o077)
    if args.export:
        print(json.dumps(site_payload(args.root), separators=(',', ':')))
        return
    path = save_daily(args.root, datetime.now(LOCAL), service_status())
    print(json.dumps(dict(record_date=path.stem)))


if __name__ == '__main__':
    main()
