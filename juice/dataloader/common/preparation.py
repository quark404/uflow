"""Bounded CPU-only cooperation during each fresh loader construction."""

from contextlib import contextmanager
from datetime import timedelta
from itertools import islice

import torch
import torch.distributed as dist

from juice.utils.distributed import init_process_group


def trajectory_chunks(lengths, nominal_size=32):
    if not len(lengths):
        return
    target = max(1, sum(int(length) for length in lengths) * nominal_size // len(lengths))
    start, work = 0, 0
    for index, length in enumerate(lengths):
        work += int(length)
        if work >= target or index + 1 - start >= nominal_size * 2:
            yield start, index + 1
            start, work = index + 1, 0
    if start < len(lengths):
        yield start, len(lengths)


class DataPreparation:
    def __init__(self, rank=0, world=1, group=None, io_threads=1, io_readahead=True, worker_ranks=None):
        if not 0 <= rank < world:
            raise ValueError("invalid data preparation rank/world")
        self.rank, self.world, self.group = rank, world, group
        self.worker_ranks = world if worker_ranks is None else worker_ranks
        if type(self.worker_ranks) is not int or not 1 <= self.worker_ranks <= world:
            raise ValueError("preparation worker_ranks must be between 1 and world")
        if type(io_threads) is not int or not 1 <= io_threads <= 16:
            raise ValueError("preparation I/O threads must be between 1 and 16")
        self.io_threads = io_threads
        if type(io_readahead) is not bool:
            raise ValueError("preparation readahead must be boolean")
        self.io_readahead = io_readahead

    def exchange(self, value):
        if self.world == 1:
            yield value
            return
        values = [None] * self.world
        dist.all_gather_object(values, value, group=self.group)
        yield from values

    def checked(self, function):
        if self.world == 1:
            return function()
        try:
            result, error = function(), None
        except TimeoutError:
            raise
        except Exception as exception:
            result, error = None, f"rank {self.rank}: {type(exception).__name__}: {exception}"
        failed = torch.tensor(int(error is not None), dtype=torch.int32, device="cpu")
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=self.group)
        if failed.item():
            errors = list(self.exchange(error))
            raise RuntimeError("data preparation failed: " + "; ".join(error for error in errors if error))
        return result

    def agree(self, value):
        values = list(self.exchange(value))
        if any(other != values[0] for other in values[1:]):
            raise ValueError("data preparation inputs differ across ranks")

    def map(self, function, jobs):
        iterator = iter(jobs)
        while batch := list(islice(iterator, self.worker_ranks)):
            result = self.checked(lambda: function(batch[self.rank]) if self.rank < len(batch) else None)
            for position, value in enumerate(self.exchange(result)):
                if position < len(batch):
                    yield batch[position], value


@contextmanager
def collective_preparation(rank, world, io_threads=1, io_readahead=True, worker_ranks=None):
    if not 0 <= rank < world:
        raise ValueError("invalid data preparation rank/world")
    if world == 1:
        yield DataPreparation(io_threads=io_threads, io_readahead=io_readahead, worker_ranks=worker_ranks)
        return
    initialized = dist.is_initialized()
    group = None
    try:
        if initialized:
            group = dist.new_group(backend="gloo", timeout=timedelta(minutes=30))
        else:
            init_process_group("gloo", timeout=timedelta(minutes=30))
        if (dist.get_rank(group), dist.get_world_size(group)) != (rank, world):
            raise ValueError("data preparation rank/world mismatch")
        yield DataPreparation(rank, world, group, io_threads=io_threads, io_readahead=io_readahead,
                              worker_ranks=worker_ranks)
    finally:
        if group is not None:
            dist.destroy_process_group(group)
        elif not initialized and dist.is_initialized():
            dist.destroy_process_group()
