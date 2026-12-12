"""Generate bounded systemd units for the three prospective paper targets."""
from datetime import date
import re

PILOT = '/opt/twquant-pilot'
ROOT = '/opt/twquant-paper-202612'
PYTHON = PILOT + '/venv/bin/python'
USER = 'twquant-pilot'


def timer(name, days, clocks, *, persistent=False):
    entries = ''.join(f'OnCalendar={day} {clock} Asia/Taipei\n' for day in days for clock in clocks)
    return f'''[Unit]
Description=0050 paper research {name}

[Timer]
{entries}AccuracySec=1us
RandomizedDelaySec=0
Persistent={'true' if persistent else 'false'}

[Install]
WantedBy=timers.target
'''


def service(name, command, *, write='', tree='app', timeout=120, threaded=False):
    # Match the existing service user's credentials, SDK logs, and Python environment.
    lock = f'ReadWritePaths={write}\n' if write else ''
    return f'''[Unit]
Description=0050 paper research {name}
After=network-online.target time-sync.target
Wants=network-online.target

[Service]
Type={'simple' if threaded else 'oneshot'}
User={USER}
WorkingDirectory={PILOT}
UMask=0077
Environment=TZ=Asia/Taipei
Environment=PYTHONDONTWRITEBYTECODE=1
Environment=PYTHONPATH={ROOT}/{tree}:{ROOT}/{tree}/src
Environment=LOKY_MAX_CPU_COUNT=1
Environment=OPENBLAS_NUM_THREADS=1
Environment=OMP_NUM_THREADS=1
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
{lock}ExecStart={PYTHON} {command}
TimeoutStartSec={timeout}
{'Restart=on-failure' if threaded else ''}
{'RestartSec=5' if threaded else ''}
'''


def build_showcase_units(opening):
    name = 'site-publish'
    command = f'-m scripts.publish_paper_site --root {ROOT}'
    unit = service(name, command, timeout=360)
    unit = unit.replace('[Service]\n', f'[Service]\nEnvironmentFile={ROOT}/site-publisher.env\n')
    return {
        f'twquant-paper-{name}.service': unit,
        f'twquant-paper-{name}.timer': timer(
            name, opening, ['18:25:00', '19:10:00', '20:30:00'], persistent=True),
    }


def build_units(opening, intraday, pin):
    for schedule in (opening,intraday):
        if (not schedule or schedule != sorted(set(schedule))
                or any(date.fromisoformat(d).isoformat()!=d or date.fromisoformat(d).weekday()>=5 for d in schedule)):
            raise ValueError('Expected ordered ISO exchange-session dates')
    if len(intraday)>10 or not set(intraday)<=set(opening) or not re.fullmatch('[0-9a-f]{64}',pin):
        raise ValueError('Unexpected pilot schedule or opening pin')
    units = {}
    def add(name, command, days, clocks, **kwargs):
        key = 'twquant-paper-'+name
        units[key+'.service'] = service(name,command,**kwargs)
        units[key+'.timer'] = timer(name,days,clocks)

    opening_args = f'--root {ROOT}/opening --protocol {ROOT}/opening.json --pin {pin}'
    prepare = f'-m scripts.paper_opening {opening_args}'
    for name, mode, clocks, timeout in (
        ('membership','membership',['08:18:00','08:24:00'],60),
        ('opening-capture','collect',['08:28:01','08:28:45','08:29:30'],2800),
        ('opening-recover','recover',['13:35:00','13:50:00'],900),
        ('opening-settle','settle',['14:30:00','15:10:00','16:05:00'],300),
        ('opening-archive','archive',['17:30:00','18:30:00'],300)):
        write = f'{ROOT}/opening'+(f' {PILOT}/log' if mode in ('collect','recover') else '')
        add(name,f'{prepare} {mode}',opening,clocks,write=write,timeout=timeout)
    add('early-delivery', f'-m scripts.warm_paper_opening {opening_args} issue',
        opening, ['08:55:00'], write=f'{ROOT}/opening', timeout=245)

    rt = ROOT+'/intraday'
    src = PILOT+'/app/src/twquant'
    # The tested legacy collectors load the original model and receipt journal.
    # Existing code and units are kept under their original identity.
    for name, command, clocks, timeout in (
        ('trade-capture',f'{PILOT}/resource_guard.py --root {rt} --phase collect --cloud-runtime --receipt-journal',
         ['09:30:00','09:32:00','09:35:00'],3000),
        ('trade-forecast',f'{PILOT}/receipt_journal.py --root {rt} --source {src} --sessions --phase forecast',
         ['09:57:00'],240),
        ('trade-review',f'{PILOT}/pipeline.py --root {rt} --source {src} --phase report',
         ['10:20:00','11:25:00','13:40:00','15:15:00','17:00:00'],3600)):
        add(name,command,intraday,clocks,write=f'{rt} {PILOT}/log',timeout=timeout)
        key='twquant-paper-'+name+'.service'
        units[key] = units[key].replace(f'PYTHONPATH={ROOT}/app:{ROOT}/app/src',f'PYTHONPATH={PILOT}/app/src')
        units[key] = units[key].replace(f'User={USER}',f'User={USER}\nSlice=twquant-pilot.slice')
        if name=='trade-forecast':
            units[key] = units[key].replace('TimeoutStartSec=', 'CPUWeight=1000\nTimeoutStartSec=')
        elif name=='trade-capture':
            # A second scheduled start must not interrupt an existing capture.
            units[key] = units[key].replace('Type=oneshot','Type=simple')
            units[key] += 'RuntimeMaxSec=3000\nTimeoutStopSec=150\n'
    units['twquant-paper-web.service'] = service('dashboard',
        f'-m scripts.paper_dashboard --opening {ROOT}/opening --intraday {rt} --calendar {ROOT}/calendar.json --port 8710',
        timeout=30,threaded=True) + '\n[Install]\nWantedBy=multi-user.target\n'
    add('trade-record',
        f'-m scripts.paper_dashboard --opening {ROOT}/opening --intraday {rt} --calendar {ROOT}/calendar.json --record',
        intraday,['18:20:00'],write=rt)
    return units
