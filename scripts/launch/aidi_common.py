"""Run AIDI packaging and submission with a clean, short-lived environment."""

import argparse
from contextlib import contextmanager
import multiprocessing
import os
from pathlib import Path
import secrets
import subprocess
import tempfile


_PROXIES = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
_TEMP_VARS = ("TMPDIR", "TMP", "TEMP")


@contextmanager
def prepare_aidi_submit_env():
    """Wrap a synchronous submit in a proxy-free environment and private scratch."""
    previous_env = {name: os.environ[name] for name in (*_PROXIES, *_TEMP_VARS) if name in os.environ}
    previous_tempdir = tempfile.tempdir
    process_config = multiprocessing.current_process()._config
    previous_mp_tempdir = process_config.get("tempdir")
    with tempfile.TemporaryDirectory(prefix="ya-", dir="/tmp") as directory:
        if len(os.fsencode(directory)) >= 20:
            raise RuntimeError(f"AIDI temporary path must be shorter than 20 bytes: {directory}")
        try:
            for name in _PROXIES:
                os.environ.pop(name, None)
            os.environ.update(dict.fromkeys(_TEMP_VARS, directory))
            tempfile.tempdir = directory
            process_config["tempdir"] = directory
            yield Path(directory)
        finally:
            for name in (*_PROXIES, *_TEMP_VARS):
                os.environ.pop(name, None)
            os.environ.update(previous_env)
            tempfile.tempdir = previous_tempdir
            if previous_mp_tempdir is None:
                process_config.pop("tempdir", None)
            else:
                process_config["tempdir"] = previous_mp_tempdir


def submit_aidi_single_job(package_directory, **job_options):
    """Encrypt and submit one explicitly staged package; never follow upload symlinks."""
    package_directory = Path(package_directory).resolve(strict=True)
    if not package_directory.is_dir() or (package_directory / ".git").exists():
        raise ValueError("AIDI requires a staged package directory, not a Git checkout")
    with prepare_aidi_submit_env():
        from aidisdk import AIDIClient
        from aidisdk.compute.package_abstract import CodePackageConfig, LocalPackageItem

        package = LocalPackageItem(
            str(package_directory), encrypt_passwd=secrets.token_urlsafe(24), follow_softlink=False,
        ).set_as_startup_dir()
        api = AIDIClient().single_job
        job = api.new_job(code_package=CodePackageConfig(raw_package=package), **job_options)
        return api.submit_job(job)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    command = parser.parse_args(argv).command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("specify a submit command after --")
    with prepare_aidi_submit_env():
        return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
