"""Install declared training dependencies inside the cluster, without packaging JUICE."""

from __future__ import annotations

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


def main() -> None:
    code_root = Path(__file__).resolve().parents[1]
    if os.environ.get('JUICE_CLUSTER_IO_CONFIRMED') != '1' or not os.environ.get('WORKING_PATH'):
        raise ValueError('Dependency installation is permitted only in the confirmed cluster job.')
    if Path(os.environ['WORKING_PATH']).resolve() != code_root:
        raise ValueError('WORKING_PATH must be the uploaded repository root.')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '--disable-pip-version-check', '--no-cache-dir',
                    *runtime_requirements(code_root / 'pyproject.toml')], check=True)
    site.addsitedir(site.getusersitepackages())
    versions = {name: version(name) for name in ('torch', 'torchvision', 'transformers', 'webdataset')}
    print(json.dumps({'cluster_runtime_packages': versions, 'juice_source': str(code_root / 'juice')}), flush=True)


if __name__ == '__main__':
    main()
