"""Submit one smoke after an already-running checkpoint copy emits its verified receipt."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write_status(path, **values):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(values, indent=2) + '\n')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-pid', type=int, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--submission-directory', type=Path, required=True)
    parser.add_argument('--status', type=Path, required=True)
    args = parser.parse_args()
    deadline = time.monotonic() + 7200
    write_status(args.status, status='waiting_for_verified_checkpoint', stage_pid=args.stage_pid)
    while time.monotonic() < deadline:
        if args.receipt.is_file():
            try:
                receipt = json.loads(args.receipt.read_text())
                if receipt['source_sha256'] == receipt['target_sha256'] and receipt['bytes'] > 0:
                    break
            except (OSError, ValueError, KeyError):
                pass
        try:
            command = Path(f'/proc/{args.stage_pid}/cmdline').read_bytes().decode(errors='replace')
        except OSError:
            command = ''
        if 'stage_checkpoint.py' not in command:
            write_status(args.status, status='copy_failed_or_exited_without_verified_receipt')
            return 1
        time.sleep(20)
    else:
        write_status(args.status, status='timed_out_waiting_for_verified_checkpoint')
        return 1
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    for key in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        env.pop(key, None)
    command = [sys.executable, '-B', str(Path(__file__).with_name('submit_smoke.py')),
               '--directory', str(args.submission_directory), '--checkpoint-receipt', str(args.receipt)]
    write_status(args.status, status='submitting_single_episode')
    result = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode:
        # The SDK error text can contain sensitive operational data; do not persist it.
        write_status(args.status, status='submit_failed', exit_code=result.returncode,
                     note='Check platform for an existing job before retrying')
        return 1
    try:
        accepted = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        write_status(args.status, status='submit_response_unparsed',
                     note='Check platform for an existing job before retrying')
        return 1
    write_status(args.status, status='submitted', job_id=accepted['job_id'],
                 output=accepted['output'], submission_directory=str(args.submission_directory))
    return 0


if __name__ == '__main__':
    os.umask(0o077)
    sys.exit(main())
