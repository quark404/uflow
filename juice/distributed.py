"""Give each process-group lifetime its own keys in torchrun's persistent store."""

from datetime import timedelta
from itertools import count
import os

import torch.distributed as dist


_GROUP_GENERATIONS = count()


def init_process_group(backend, timeout=None):
    if dist.is_initialized():
        raise RuntimeError("A default process group is already initialized")
    timeout = timeout or timedelta(minutes=10 if backend == "nccl" else 30)
    rendezvous = dist.rendezvous("env://", timeout=timeout)
    store, rank, world = next(rendezvous)
    generation = next(_GROUP_GENERATIONS)
    attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
    isolated = dist.PrefixStore(f"uflow/{attempt}/{generation}/", store)
    dist.init_process_group(backend, store=isolated, rank=rank, world_size=world, timeout=timeout)
