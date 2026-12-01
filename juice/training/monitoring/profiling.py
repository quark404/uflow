"""Opt-in asynchronous CUDA-event phase measurements, synchronized once per step."""

from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
import faulthandler
import gc
import json
import math
import threading
import time

import torch


def process_rss_gib() -> float:
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    raise RuntimeError("/proc/self/status did not report VmRSS")


class GCExperiment:
    def __init__(self, directory, rank, mode, census=False, synchronize=None, first_step=1):
        if type(first_step) is not int or first_step < 1:
            raise ValueError("first_step must be a positive integer")
        self.rank, self.mode, self.census = rank, mode, census
        self.first_step = first_step
        self.synchronize = synchronize or (lambda: None)
        self.frozen = False
        self.maintenance_seconds = 0.
        if gc.get_freeze_count():
            raise RuntimeError("GC experiments require an initially unfrozen process")
        self.stream = (directory / f"gc_experiment_rank{rank}.jsonl").open("a")

    def __enter__(self):
        try:
            self.snapshot("before_training", self.first_step - 1)
        except BaseException:
            self.stream.close()
            raise
        return self

    def __exit__(self, *exception):
        try:
            if self.frozen:
                gc.unfreeze()
                self.frozen = False
        finally:
            self.stream.close()

    def write(self, record):
        record.update(rank=self.rank, unix=time.time())
        self.stream.write(json.dumps(record) + "\n")
        self.stream.flush()
        print(json.dumps(record), flush=True)

    def snapshot(self, stage, step):
        if not self.census:
            return
        started = time.perf_counter()
        enabled = gc.isenabled()
        gc.disable()
        try:
            objects = gc.get_objects()
            counts = Counter(type(value) for value in objects)
            total = len(objects)
            del objects
            types = sorted(
                ({"type": f"{kind.__module__}.{kind.__qualname__}", "count": count}
                 for kind, count in counts.items()), key=lambda row: (-row["count"], row["type"]))
            self.write({"event": "gc_object_census", "stage": stage, "step": step,
                        "tracked_objects": total, "types": types,
                        "frozen_objects": gc.get_freeze_count(), "gc_stats": gc.get_stats(),
                        "seconds": time.perf_counter() - started, "diagnostic_only": True})
        finally:
            if enabled:
                gc.enable()

    def after_step(self, step, final=False):
        if step == self.first_step:
            self.snapshot("after_first_update_before_collection", step)
            if self.mode != "off":
                started = time.perf_counter()
                self.synchronize()
                collection_started = time.perf_counter()
                collected = gc.collect(2)
                collection_seconds = time.perf_counter() - collection_started
                if self.mode == "freeze":
                    gc.freeze()
                    self.frozen = True
                self.synchronize()
                self.maintenance_seconds = time.perf_counter() - started
                self.write({"event": "gc_maintenance", "step": step, "mode": self.mode,
                            "collected": collected, "collection_seconds": collection_seconds,
                            "seconds_including_synchronization": self.maintenance_seconds,
                            "frozen_objects": gc.get_freeze_count(), "gc_stats": gc.get_stats()})
                self.snapshot("after_first_update_after_collection", step)
        if step in (100, 500, 1000) or final:
            self.snapshot("training_progress", step)


class StepTraceWindow:
    def __init__(self, directory, rank, device, steps):
        self.directory, self.rank, self.device, self.steps = directory, rank, device, steps
        self.profiler = None
        self.active = False
        self.last_step = None

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.finish(exception)

    def begin_step(self, step):
        if step == 101:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if self.device.type == "cuda":
                if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
                    raise RuntimeError("CUDA profiler activity is unavailable; refusing a CPU-only GPU trace")
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            self.profiler = torch.profiler.profile(
                activities=activities, record_shapes=False, profile_memory=False, with_stack=False)
            self.profiler.__enter__()
            self.active = True
        if self.active:
            self.last_step = step

    def end_step(self, step):
        if self.active and step == 100 + self.steps:
            self.finish()

    def finish(self, exception=(None, None, None)):
        if not self.active:
            return
        self.active = False
        self.profiler.__exit__(*exception)
        destination = self.directory / f"trace_rank{self.rank}_steps101-{self.last_step}.json"
        self.profiler.export_chrome_trace(str(destination))
        cuda_events = sum(event.device_type == torch.autograd.DeviceType.CUDA for event in self.profiler.events())
        print(json.dumps({"event": "step_trace_saved", "rank": self.rank, "first_step": 101,
                          "last_step": self.last_step, "cuda_events": cuda_events,
                          "bytes": destination.stat().st_size, "file": destination.name}), flush=True)
        if self.device.type == "cuda" and not cuda_events:
            raise RuntimeError("Trace contains no CUDA events; GPU timeline was not captured")

    def scope(self, name):
        return torch.profiler.record_function("juice/" + name) if self.active else nullcontext()


class StepTailMonitor:
    def __init__(self, directory, rank):
        self.rank = rank
        self.stream = (directory / f"tail_rank{rank}.jsonl").open("a")
        try:
            self.stacks = (directory / f"tail_rank{rank}.stacks.log").open("a")
        except BaseException:
            self.stream.close()
            raise
        self.step = None
        self.phases = []
        self.microbatch = None
        self.pending = {}
        self.events = []
        self.main_thread = threading.get_ident()
        self.watchdog_armed = False

    def __enter__(self):
        gc.callbacks.append(self.gc_event)
        return self

    def __exit__(self, *exception):
        try:
            self.end_step()
        finally:
            gc.callbacks.remove(self.gc_event)
            self.stream.close()
            self.stacks.close()

    def gc_event(self, phase, info):
        if self.step is None:
            return
        thread = threading.get_ident()
        key = (thread, info["generation"])
        if phase == "start":
            self.pending[key] = {
                "event": "tail_gc", "rank": self.rank, "step": self.step,
                "microbatch": self.microbatch, "generation": info["generation"],
                "thread_id": thread, "main_thread": thread == self.main_thread,
                "phases": list(self.phases) if thread == self.main_thread else ["background_thread"],
                "unix": time.time(), "started": time.perf_counter(),
            }
        elif key in self.pending:
            event = self.pending.pop(key)
            event["seconds"] = time.perf_counter() - event.pop("started")
            event.update(collected=info["collected"], uncollectable=info["uncollectable"])
            self.events.append(event)

    def begin_step(self, step, watchdog=True):
        self.end_step()
        self.step, self.microbatch = step, None
        self.started = time.perf_counter()
        self.unix = time.time()
        self.counts = gc.get_count()
        self.stacks.write(f"\nrank={self.rank} step={step} unix={self.unix}\n")
        self.stacks.flush()
        if watchdog:
            faulthandler.dump_traceback_later(3, repeat=True, file=self.stacks)
            self.watchdog_armed = True

    def end_step(self):
        if self.step is None:
            return
        if self.watchdog_armed:
            faulthandler.cancel_dump_traceback_later()
            self.watchdog_armed = False
        record = {"event": "tail_step", "rank": self.rank, "step": self.step,
                  "unix": self.unix, "seconds_including_logging": time.perf_counter() - self.started,
                  "gc_counts_before": self.counts, "gc_counts_after": gc.get_count(),
                  "gc_threshold": gc.get_threshold(), "gc_enabled": gc.isenabled(),
                  "gc_events": len(self.events),
                  "gc_max_seconds": max((event["seconds"] for event in self.events), default=0.)}
        self.step = None
        self.pending.clear()
        events, self.events = self.events, []
        for event in events:
            self.stream.write(json.dumps(event) + "\n")
        self.stream.write(json.dumps(record) + "\n")
        self.stream.flush()
        if record["seconds_including_logging"] > 2 or record["gc_max_seconds"] > .1:
            print(json.dumps(record), flush=True)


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
    def __init__(self, enabled, device, tail_monitor=None, trace=None, *, track_data_wait=False):
        self.enabled, self.device = enabled, device
        self.tail_monitor = tail_monitor
        self.trace = trace
        self.cpu, self.events = defaultdict(float), defaultdict(list)
        self.data_samples = []
        self.track_data_wait = track_data_wait
        self.data_wait_s = 0.
        self.domain_wait_s = {"vqa": 0., "trajectory": 0.}

    def next_batch(self, iterator, *, mixed=False):
        if not self.enabled and not self.track_data_wait:
            return next(iterator)
        if not self.enabled or (self.tail_monitor is None and self.trace is None):
            started = time.perf_counter()
            batch = next(iterator)
            seconds = time.perf_counter() - started
        else:
            with self.tail_phase("data_wait"), self.trace.scope("data_wait") if self.trace else nullcontext():
                started = time.perf_counter()
                batch = next(iterator)
                seconds = time.perf_counter() - started
        self.data_wait_s += seconds
        if mixed:
            self.domain_wait_s[batch["domain"]] += seconds
        if not self.enabled:
            return batch
        self.cpu["data_wait"] += seconds
        if isinstance(batch, dict) and batch.get("domain") in ("vqa", "trajectory"):
            self.cpu[f"data_wait_{batch['domain']}"] += seconds
            for item in batch["items"]:
                if isinstance(item, dict) and "_data_profile" in item:
                    record = {"domain": batch["domain"], "source": item["source"],
                              "task": item["task"], **item["_data_profile"]}
                    if "produced_unix" in record:
                        record.update({key: item[key] for key in (
                            "sample_id", "episode_id", "anchor_step", "target_step") if key in item})
                        record["delivery_age_seconds"] = max(0., time.time() - record["produced_unix"])
                    self.data_samples.append(record)
        return batch

    @contextmanager
    def tail_phase(self, name):
        if self.tail_monitor is None:
            yield
            return
        self.tail_monitor.phases.append(name)
        try:
            yield
        finally:
            self.tail_monitor.phases.pop()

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
            with self.tail_phase(name), self.trace.scope(name) if self.trace else nullcontext():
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
