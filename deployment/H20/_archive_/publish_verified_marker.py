"""Publish a new checkpoint verification receipt after the existing copy succeeds."""

import argparse
import json
import os
from pathlib import Path
import time

from probe import CHECKPOINT
from submit_after_copy import write_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-pid', type=int, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--marker', type=Path, required=True)
    parser.add_argument('--status', type=Path, required=True)
    args = parser.parse_args()
    root = Path('/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-training/robotwin2-cosine15k-20261116-1938')
    if args.marker != root / 'verified-publication.json' or args.marker.exists():
        raise ValueError('marker must be the new checkpoint-specific user-bucket object')
    write_status(args.status, status='waiting_for_verified_copy')
    deadline = time.monotonic() + 7200
    while time.monotonic() < deadline:
        try:
            record = json.loads(args.receipt.read_text())
            target = root / CHECKPOINT.name
            if (record['source'] != str(CHECKPOINT) or record['target'] != str(target)
                    or record['source_sha256'] != record['target_sha256'] or len(record['target_sha256']) != 64
                    or record['bytes'] != target.stat().st_size):
                raise ValueError('checkpoint copy receipt is invalid')
            break
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            try:
                command = Path(f'/proc/{args.stage_pid}/cmdline').read_bytes().decode(errors='replace')
            except OSError:
                command = ''
            if 'stage_checkpoint.py' not in command:
                write_status(args.status, status='copy_failed_or_exited_without_verified_receipt')
                return 1
            time.sleep(20)
    else:
        write_status(args.status, status='timed_out')
        return 1
    with args.marker.open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    write_status(args.status, status='published', marker=str(args.marker), sha256=record['target_sha256'])
    return 0


if __name__ == '__main__':
    os.umask(0o077)
    raise SystemExit(main())
