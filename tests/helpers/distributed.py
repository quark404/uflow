"""Local Gloo rendezvous for cache regressions. Last modified: 2026-11-24."""

from contextlib import contextmanager
from datetime import timedelta
from unittest.mock import patch

import torch.distributed as dist

from juice.dataloader.common.preparation import collective_preparation


@contextmanager
def file_preparation(path, rank, world, **options):
    """Run one preparation phase with a fresh shared path in the test's temporary directory."""
    test_timeout = timedelta(seconds=30)

    def initialize(backend, *, timeout):
        store = dist.FileStore(str(path), world)
        store.set_timeout(test_timeout)
        dist.init_process_group(backend, store=store, rank=rank, world_size=world, timeout=test_timeout)

    with patch("juice.dataloader.common.preparation.init_process_group", initialize):
        with collective_preparation(rank, world, **options) as preparation:
            yield preparation
            dist.monitored_barrier(timeout=test_timeout, wait_all_ranks=True)
