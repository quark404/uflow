"""Install or verify the pinned H20 runtime without replacing the base CUDA stack."""

from __future__ import annotations

import argparse
import json
import os
import site
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def runtime_requirements(project_file: Path) -> list[str]:
    project = tomllib.loads(project_file.read_text(encoding='utf-8'))['project']
    requirements = project['dependencies'] + project['optional-dependencies']['train']
    if not requirements or any(not isinstance(requirement, str) or not requirement for requirement in requirements):
        raise ValueError('Expected nonempty training dependencies in pyproject.toml.')
    return requirements


def runtime_versions(constraints_file: Path) -> dict[str, str]:
    versions = {}
    for line in constraints_file.read_text().splitlines():
        if not line.strip():
            continue
        name, separator, pinned = line.partition('==')
        if not separator or not name or not pinned or name in versions:
            raise ValueError(f'Expected unique exact runtime pins: {line}')
        versions[name] = pinned
    if not {'torch', 'torchvision', 'nvidia-nccl-cu12'} <= versions.keys():
        raise ValueError('Runtime constraints must protect the complete base CUDA stack.')
    return versions


def verify_versions(expected: dict[str, str]) -> dict[str, str]:
    actual = {name: version(name) for name in expected}
    mismatches = {name: {'expected': expected[name], 'actual': actual[name]}
                  for name in expected if actual[name] != expected[name]}
    if mismatches:
        raise RuntimeError(f'H20 runtime mismatch; use the documented image, do not replace CUDA packages: {mismatches}')
    return actual


def verify_imports() -> None:
    subprocess.run([sys.executable, '-c',
                    'import torch, torchvision, webdataset, lmdb; '
                    'from transformers import AutoTokenizer, SiglipVisionModel, T5EncoderModel'], check=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='verify the baked runtime without installing packages')
    args = parser.parse_args(argv)
    code_root = Path(__file__).resolve().parents[1]
    if os.environ.get('JUICE_CLUSTER_IO_CONFIRMED') != '1' or not os.environ.get('WORKING_PATH'):
        raise ValueError('Dependency installation is permitted only in the confirmed cluster job.')
    if Path(os.environ['WORKING_PATH']).resolve() != code_root:
        raise ValueError('WORKING_PATH must be the uploaded repository root.')
    constraints = code_root / 'training_submit/constraints-h20.txt'
    expected = runtime_versions(constraints)
    verify_versions({name: expected[name] for name in ('torch', 'torchvision', 'nvidia-nccl-cu12')})
    if not args.check_only:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '--disable-pip-version-check', '--no-cache-dir',
                        '--constraint', str(constraints), *[f'{name}=={pinned}' for name, pinned in expected.items()],
                        *runtime_requirements(code_root / 'pyproject.toml')], check=True)
    site.addsitedir(site.getusersitepackages())
    versions = verify_versions(expected)
    verify_imports()
    print(json.dumps({'cluster_runtime_packages': versions, 'juice_source': str(code_root / 'juice')}), flush=True)


if __name__ == '__main__':
    main()
