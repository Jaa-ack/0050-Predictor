"""Build and test the local application on this machine's OS."""

import argparse
from hashlib import sha256
from importlib.metadata import packages_distributions, distribution
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / 'src/open_preopen/public'
MODEL_FILES = ('manifest.json', 'v3_t1_0830_portable.json', 'v3_v7_0830_portable.json.gz')


def extract_models(archive, destination):
    declared = json.loads((ROOT / 'frozen-model.json').read_text(encoding='utf-8'))
    with ZipFile(archive) as source:
        if sorted(source.namelist()) != sorted(MODEL_FILES):
            raise ValueError('Unexpected paths in model archive')
        for name in MODEL_FILES:
            item = source.getinfo(name)
            if item.file_size > 5_000_000:
                raise ValueError('Unexpected model size')
            data = source.read(item)
            if sha256(data).hexdigest() != declared[name]:
                raise ValueError('Model archive checksum mismatch')
            (destination / name).write_bytes(data)


def smoke(executable, temp):
    output = temp / 'demo.json'
    subprocess.run([executable, 'demo', '--out', output], check=True, timeout=90, cwd=temp)
    result = json.loads(output.read_bytes())
    if result['evidence'] != 'synthetic_demo' or len(result['rows']) != 20:
        raise ValueError('The installed binary did not generate the full demo batch')
    if {row['horizon'] for row in result['rows']} != {1, 5, 10, 30}:
        raise ValueError('The installed binary lost a forecast horizon')
    if not all(0 <= row['probability_up'] <= 1 for row in result['rows']):
        raise ValueError('The installed binary produced an invalid probability')
    log = temp / 'server.txt'
    with log.open('w+', encoding='utf-8') as stream:
        with subprocess.Popen([executable, 'serve', '--result', output, '--port', '0', '--no-browser'],
                              stdout=stream, stderr=stream, cwd=temp) as server:
            deadline = time.monotonic() + 70
            try:
                while time.monotonic() < deadline and server.poll() is None:
                    stream.seek(0)
                    url = stream.readline().strip()
                    if url.startswith('http://127.0.0.1:'):
                        with urlopen(url, timeout=5) as reply:
                            page = reply.read().decode()
                            if '合成示範' not in page or 'T+30' not in page:
                                raise ValueError('Result page did not display the demo')
                        print('Verified executable inference and local website')
                        return
                    time.sleep(0.2)
            finally:
                if server.poll() is None:
                    if sys.platform == 'win32':
                        # PyInstaller's one-file child keeps the executable open after its
                        # bootloader exits. Stop our test process tree before cleaning up.
                        subprocess.run(['taskkill', '/PID', str(server.pid), '/T', '/F'],
                                       check=True, capture_output=True, timeout=15)
                    else:
                        server.terminate()
                    server.wait(timeout=15)
            raise ValueError('Local website did not open')


def license_files():
    mapping = packages_distributions()
    risk = ('numpy', 'scipy', 'pandas', 'sklearn', 'joblib', 'duckdb', 'threadpoolctl', 'requests',
            'certifi', 'charset_normalizer', 'idna', 'urllib3', 'dateutil', 'six', 'tzdata', 'PyInstaller')
    for package in sorted({dist for module in risk for dist in mapping.get(module, ())}):
        dist = distribution(package)
        for file in dist.files or ():
            posix = file.as_posix()
            if '.dist-info/' in posix and any(word in file.name.lower() for word in ('license', 'notice', 'copying')):
                yield dist.locate_file(file), f'licenses/{package}/{posix.split(".dist-info/", 1)[1]}'


def build(weights, name, output):
    platform_name = platform.system()
    win = platform_name == 'Windows'
    mac = platform_name == 'Darwin'
    suffix = '.exe' if win else ''
    with TemporaryDirectory(prefix='0050-build-') as folder:
        temp = Path(folder)
        models = temp / 'models'
        models.mkdir()
        extract_models(weights, models)
        entry = temp / 'launch.py'
        entry.write_text('from open_preopen.app import main\nmain()\n', encoding='utf-8')
        env = dict(os.environ, PYTHONHASHSEED='0', PYINSTALLER_CONFIG_DIR=str(temp / 'config'))
        subprocess.run(
            [sys.executable, '-m', 'PyInstaller', '--onefile', '--clean', '--noupx', '--name', '0050-preopen',
             '--distpath', str(temp / 'dist'), '--workpath', str(temp / 'work'), '--specpath', str(temp),
             '--paths', str(ROOT / 'src'), '--add-data', f'{PUBLIC}:open_preopen/public',
             '--add-data', f'{models}:open_preopen/public/models',
             '--hidden-import', 'tzdata', '--collect-data', 'tzdata', '--exclude-module', 'IPython',
             '--exclude-module', 'matplotlib', '--exclude-module', 'pytest', str(entry)],
            cwd=temp, env=env, check=True,
        )
        binary = temp / 'dist' / ('0050-preopen' + suffix)
        smoke(binary, temp)
        launch = temp / 'Open 0050.command'
        launch.write_text('#!/bin/sh\ncd -- "$(dirname -- "$0")" || exit 1\nexec ./0050-preopen "$@"\n', encoding='utf-8')
        launch.chmod(0o755)
        files = [(binary, binary.name), (ROOT / 'LICENSE', 'LICENSE'), (ROOT / 'README.md', 'README.md'),
                 (ROOT / 'frozen-model.json', 'frozen-model.json'), *license_files()]
        if mac:
            files.append((launch, launch.name))
        output.mkdir(parents=True, exist_ok=True)
        if mac:
            with tarfile.open(output / f'{name}.tar.gz', 'w:gz') as archive:
                for file, target in files:
                    archive.add(file, arcname=f'{name}/{target}', recursive=False)
        else:
            with ZipFile(output / f'{name}.zip', 'w', compression=ZIP_DEFLATED) as archive:
                for file, target in files:
                    archive.write(file, arcname=f'{name}/{target}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--out', type=Path, default=Path('dist'))
    args = parser.parse_args()
    build(args.weights.resolve(), args.name, args.out.resolve())
