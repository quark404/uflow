"""Publish the historical checkpoint once to a new private user-bucket directory."""

import argparse
import hashlib
import json
from pathlib import Path
import os
import sys

from probe import CHECKPOINT

BUCKET = Path('/horizon-bucket/robot_lab/users/yaoting.huang-labs')
BLOCK = 16 * 1024 * 1024


def copy_and_verify(source, target):
    before = source.stat()
    source_hash = hashlib.sha256()
    copied = 0
    with source.open('rb') as src, target.open('xb') as dst:
        while True:
            block = src.read(BLOCK)
            if not block:
                break
            dst.write(block)
            source_hash.update(block)
            copied += len(block)
        dst.flush()
        os.fsync(dst.fileno())
    after = source.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise RuntimeError('source checkpoint changed during copy; destination must not be used')
    target_hash = hashlib.sha256()
    with target.open('rb') as stream:
        while True:
            block = stream.read(BLOCK)
            if not block:
                break
            target_hash.update(block)
    if copied != before.st_size or target.stat().st_size != copied or source_hash.digest() != target_hash.digest():
        raise RuntimeError('checkpoint readback mismatch; destination must not be used')
    return {'source': str(source), 'target': str(target), 'bytes': copied,
            'source_sha256': source_hash.hexdigest(), 'target_sha256': target_hash.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-directory', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True, help='new private receipt outside bucket')
    args = parser.parse_args()
    directory = args.new_directory.resolve()
    if not directory.is_relative_to(BUCKET.resolve()) or directory == BUCKET.resolve():
        parser.error('new directory must be under the yaoting.huang-labs robot_lab bucket')
    if args.receipt.resolve().is_relative_to(BUCKET.resolve()) or args.receipt.exists():
        parser.error('receipt must be new and outside the bucket')
    directory.mkdir(mode=0o700, parents=False, exist_ok=False)
    record = copy_and_verify(CHECKPOINT, directory / CHECKPOINT.name)
    with args.receipt.open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    sys.exit(main())
