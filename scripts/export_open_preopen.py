"""Build the audited source snapshot and a separate archive of frozen numeric parameters."""

import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from open_preopen.app import WEIGHTS, load_models
from twquant.credentials import load_credentials

ROOT = Path(__file__).resolve().parents[1]
ENGINE = (
    '__init__', 'comparison', 'data', 'diagnostics', 'direction_audit', 'features', 'holdout',
    'horizon_next/__init__', 'horizon_next/actions', 'horizon_next/receipts', 'horizon_next/validation',
    'horizon_paper', 'horizon_structural', 'horizon_structural_combo', 'horizon_v3', 'horizon_v4_lab',
    'horizon_v5_opt', 'horizon_v5_sources', 'horizon_v7', 'horizon_v7_portable', 'ledger',
    'opening_gap', 'opening_horizons', 'research', 'skill_screener', 'specialist_75', 'taifex_history',
    'universe', 'valuation', 'workflows',
)
LOCAL_MODULES = ('__init__.py', 'app.py', 'collect.py', 'inputs.py', 'train.py', 'public/history.json', 'public/style.css')
INTERNAL = re.compile(rb'/(?:Users|home)/[^/\s]+/|[a-zA-Z0-9_.+-]+@[a-zA-Z0-9.-]+\.[A-Za-z]{2,}|BEGIN (?:RSA |EC )?PRIVATE KEY')
PACKAGE = {
    'README.md': 'README.md',
    'LICENSE': 'LICENSE',
    'pyproject.toml': 'pyproject.toml',
    'gitignore': '.gitignore',
    'build_release.py': 'build_release.py',
    'release.yml': '.github/workflows/release.yml',
}


def audit(payload, private_values, name):
    if INTERNAL.search(payload) or any(value in payload for value in private_values):
        raise ValueError(f'Private value or identifying text in {name}')


def verify_parameter_strings(document):
    """Model payload text is limited to feature names, dates, codes and model identifiers."""
    def check(value):
        if isinstance(value, dict):
            for key, item in value.items():
                check(key)
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif isinstance(value, str) and not re.fullmatch(r'[A-Za-z0-9_ .:/+()\-]{0,140}', value):
            raise ValueError('Unexpected free text in model parameters')
    check(document)


def export(release, output):
    models = load_models(release, release / 'release_manifest.json')
    private_values = tuple(value.encode() for value in load_credentials(ROOT / '.env').secret_values() if len(value) >= 5)
    weights = {}
    for path, model in zip(WEIGHTS, models, strict=True):
        verify_parameter_strings(model)
        payload = (release / path).read_bytes()
        audit(gzip.decompress(payload) if path.endswith('.gz') else payload, private_values, path)
        weights[path] = payload
    manifest = {name: {'sha256': sha256(payload).hexdigest()} for name, payload in weights.items()}
    weights['manifest.json'] = (json.dumps({'files': manifest}, indent=2) + '\n').encode()
    published = {name: sha256(payload).hexdigest() for name, payload in weights.items()}
    paths = {f'distribution/preopen/{src}': dst for src, dst in PACKAGE.items()}
    paths.update({f'src/twquant/{m}.py': f'src/twquant/{m}.py' for m in ENGINE})
    paths.update({f'src/open_preopen/{m}': f'src/open_preopen/{m}' for m in LOCAL_MODULES})

    for relative in paths:
        src = ROOT / relative
        if src.is_symlink():
            raise ValueError(f'Symlink in release source: {relative}')
        audit(src.read_bytes(), private_values, relative)
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    source = output / 'source'
    for relative, target in paths.items():
        path = source / target
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, path)
    (source / 'frozen-model.json').write_text(json.dumps(published, indent=2) + '\n', encoding='utf-8')
    with ZipFile(output / 'model-weights.zip', 'x', compression=ZIP_DEFLATED) as archive:
        for name, payload in weights.items():
            archive.writestr(name, payload)
    print(f'Exported {len(paths) + 1} allowlisted files and {len(weights)} verified weight files')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    export(args.release, args.out)


if __name__ == '__main__':
    main()
