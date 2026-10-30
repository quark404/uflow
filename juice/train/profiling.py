"""Opt-in asynchronous CUDA-event phase measurements, synchronized once per step."""

from collections import defaultdict
from contextlib import contextmanager
import math
import time

import torch


def check_cuda_headroom(device, minimum_gib):
    if not math.isfinite(minimum_gib) or minimum_gib < 0:
        raise ValueError("minimum free GPU memory must be finite and nonnegative")
    if minimum_gib == 0:
        return
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < minimum_gib * 1024 ** 3:
        raise RuntimeError(
            f"{device}: only {free_bytes / 1024 ** 3:.2f} GiB free after data preparation; "
            f"require {minimum_gib:.2f} GiB before model initialization. "
            "Check other GPU jobs; model and microbatch have not been reduced."
        )


class StepProfiler:
    def __init__(self, enabled, device):
        self.enabled, self.device = enabled, device
        self.cpu, self.events = defaultdict(float), defaultdict(list)

    def next_batch(self, iterator):
        if not self.enabled:
            return next(iterator)
        started = time.perf_counter()
        batch = next(iterator)
        seconds = time.perf_counter() - started
        self.cpu["data_wait"] += seconds
        if isinstance(batch, dict) and batch.get("domain") in ("vqa", "trajectory"):
            self.cpu[f"data_wait_{batch['domain']}"] += seconds
        return batch

    @contextmanager
    def phase(self, name, cuda=True):
        if not self.enabled:
            yield
            return
        started = time.perf_counter()
        if cuda and self.device.type == "cuda":
            first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            first.record()
        else:
            first = last = None
        try:
            yield
        finally:
            if last is not None:
                last.record()
                self.events[name].append((first, last))
            self.cpu[name] += time.perf_counter() - started

    def results(self):
        result = {f"cpu_{name}_seconds": value for name, value in self.cpu.items()}
        for name, pairs in self.events.items():
            result[f"cuda_{name}_seconds"] = sum(first.elapsed_time(last) for first, last in pairs) / 1000
        return result
