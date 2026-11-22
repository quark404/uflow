"""Read ahead of the ongoing verified checkpoint readback; never write the checkpoint."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import os
from pathlib import Path
import time

BLOCK = 16 * 1024 * 1024
AHEAD = 256 * 1024 * 1024


def position(pid, checkpoint):
    fd_dir = Path(f'/proc/{pid}/fd')
    for link in fd_dir.iterdir():
        try:
            if link.resolve() == checkpoint:
                for line in (fd_dir.parent / 'fdinfo' / link.name).read_text().splitlines():
                    if line.startswith('pos:'):
                        return int(line.split()[1])
        except FileNotFoundError:
            continue
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-pid', type=int, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    allowed = Path('/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-training/robotwin2-cosine15k-20261116-1938/checkpoint_015000.pt')
    if checkpoint != allowed:
        parser.error('only the newly copied checkpoint may be prefetched')
    command = Path(f'/proc/{args.stage_pid}/cmdline').read_bytes().decode(errors='replace')
    if 'stage_checkpoint.py' not in command:
        parser.error('stage pid is not the expected verifier')
    fd = os.open(checkpoint, os.O_RDONLY)
    size = os.fstat(fd).st_size
    pending = set()
    next_offset = None
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            while True:
                try:
                    current = position(args.stage_pid, checkpoint)
                except FileNotFoundError:
                    break
                if current is None:
                    time.sleep(2)
                    continue
                if next_offset is None:
                    next_offset = ((current + BLOCK - 1) // BLOCK) * BLOCK
                next_offset = max(next_offset, ((current + BLOCK - 1) // BLOCK) * BLOCK)
                while len(pending) < 4 and next_offset < min(size, current + AHEAD):
                    pending.add(pool.submit(os.pread, fd, min(BLOCK, size - next_offset), next_offset))
                    next_offset += BLOCK
                if pending:
                    finished, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                    for future in finished:
                        future.result()
                elif next_offset >= size:
                    break
                else:
                    time.sleep(1)
    finally:
        os.close(fd)
    print('read-only prefetch finished', flush=True)


if __name__ == '__main__':
    main()
