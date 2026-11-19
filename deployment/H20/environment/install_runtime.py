"""Build or verify the pinned H20 runtime while preserving the base PyTorch stack."""

from __future__ import annotations

import argparse
import json
import os
import site
import subprocess
import sys
from importlib import invalidate_caches
from importlib.metadata import version
from pathlib import Path


def runtime_requirements(project_file: Path) -> list[str]:
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    project = tomllib.loads(project_file.read_text(encoding='utf-8'))['project']
    requirements = list(dict.fromkeys(
        project['dependencies'] + project['optional-dependencies']['train']
        + project['optional-dependencies'].get('tensorboard', [])))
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


def verify_imports(require_tensorboard=False) -> None:
    tensorboard = 'from torch.utils.tensorboard import SummaryWriter; ' if require_tensorboard else ''
    subprocess.run([sys.executable, '-c',
                    'import torch, torchvision, webdataset, lmdb; '
                    + tensorboard
                    + 'from transformers import AutoTokenizer, SiglipVisionModel, T5EncoderModel'], check=True)


def export_build_script(code_root: Path, destination: Path) -> None:
    lines = ['#!/bin/sh', 'set -eu', 'export PYTHONUSERBASE=/opt/uflow-runtime',
             'export PYTHONDONTWRITEBYTECODE=1',
             'export PYTHONPATH=/opt/uflow-runtime/lib/python3.10/site-packages',
             'export PATH="/opt/uflow-runtime/bin:$PATH"',
             'mkdir -p /opt/uflow-build/deployment/H20/environment']
    for relative in ('pyproject.toml', 'deployment/H20/environment/constraints-h20.txt',
                     'deployment/H20/environment/install_runtime.py'):
        marker = 'UFLOW_' + relative.upper().replace('/', '_').replace('.', '_').replace('-', '_')
        content = (code_root / relative).read_text()
        if marker in content.splitlines():
            raise ValueError(f'Unexpected heredoc delimiter in {relative}')
        lines.extend([f"cat > /opt/uflow-build/{relative} <<'{marker}'", content.rstrip(), marker])
    lines.append('JUICE_CLUSTER_IO_CONFIRMED=1 WORKING_PATH=/opt/uflow-build '
                 'python /opt/uflow-build/deployment/H20/environment/install_runtime.py --bootstrap')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text('\n'.join(lines) + '\n')


def bootstrap_runtime(expected: dict[str, str]) -> None:
    user_site = Path(site.getusersitepackages())
    if sys.version_info[:2] != (3, 10) or user_site != Path('/opt/uflow-runtime/lib/python3.10/site-packages'):
        raise ValueError('Image bootstrap requires Python 3.10 and PYTHONUSERBASE=/opt/uflow-runtime.')
    verify_versions({name: expected[name] for name in ('torch', 'torchvision')})
    subprocess.run([sys.executable, '-c',
                    'import torch; assert torch.version.cuda == "12.8"; '
                    f'assert torch.cuda.nccl.version() == {tuple(map(int, expected["nvidia-nccl-cu12"].split(".")))}'],
                   check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '--disable-pip-version-check',
                    '--no-cache-dir', '--no-deps',
                    *[f'{name}=={expected[name]}' for name in ('tomli', 'nvidia-nccl-cu12')]], check=True)
    system_site = Path(next(path for path in site.getsitepackages() if path in sys.path))
    (system_site / 'uflow_runtime.pth').write_text(f'import sys; sys.path.insert(0, {str(user_site)!r})\n')
    site.addsitedir(site.getusersitepackages())
    invalidate_caches()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true', help='verify the baked runtime without installing packages')
    mode.add_argument('--bootstrap', action='store_true', help='prepare the pinned DLP base during image construction')
    mode.add_argument('--export-build-script', type=Path, help='export a self-contained web build script without installing')
    parser.add_argument('--require-tensorboard', action='store_true', help='also check TensorBoard imports')
    args = parser.parse_args(argv)
    code_root = Path(__file__).resolve().parents[3]
    if args.export_build_script:
        export_build_script(code_root, args.export_build_script)
        print(f'Web build script: {args.export_build_script}')
        return
    if os.environ.get('JUICE_CLUSTER_IO_CONFIRMED') != '1' or not os.environ.get('WORKING_PATH'):
        raise ValueError('Dependency installation is permitted only in the confirmed cluster job.')
    if Path(os.environ['WORKING_PATH']).resolve() != code_root:
        raise ValueError('WORKING_PATH must be the uploaded repository root.')
    constraints = code_root / 'deployment/H20/environment/constraints-h20.txt'
    expected = runtime_versions(constraints)
    if args.bootstrap:
        bootstrap_runtime(expected)
    verify_versions({name: expected[name] for name in ('torch', 'torchvision', 'nvidia-nccl-cu12')})
    if not args.check_only:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '--disable-pip-version-check', '--no-cache-dir',
                        '--constraint', str(constraints), *[f'{name}=={pinned}' for name, pinned in expected.items()],
                        *runtime_requirements(code_root / 'pyproject.toml')], check=True)
    site.addsitedir(site.getusersitepackages())
    invalidate_caches()
    versions = verify_versions(expected)
    verify_imports(require_tensorboard=args.require_tensorboard)
    print(json.dumps({'cluster_runtime_packages': versions, 'juice_source': str(code_root / 'juice')}), flush=True)


if __name__ == '__main__':
    main()
