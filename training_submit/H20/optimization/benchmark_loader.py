"""Measure the production mixed loader without initializing CUDA or training a model."""

import argparse
from contextlib import ExitStack, closing, contextmanager
import json
import os
from pathlib import Path
import statistics
import threading
import time

import torch
import torch.distributed as dist

from juice.data.preparation import collective_preparation
from juice.distributed import init_process_group
from juice.representations import load_tokenizer
from juice.train.cli import parse_config_overrides
from juice.train.config import TrainConfig
from juice.train.mixed_data import make_mixed_loader, prepare_mixed_window
from juice.train.trainer import finish_mixed_preparation


def configure_abc_lmdb(max_open, image_readahead, reuse_transaction=False):
    from juice.data.profiling import data_phase
    from juice.data.trajectories import abc130k

    original_store = abc130k.ReadonlyStore

    class ExperimentalStore(original_store):
        def __init__(self):
            super().__init__(max_open=max_open)

        def _environment(self, path):
            if self.pid != os.getpid():
                raise RuntimeError("trajectory LMDB handles must be created inside the current worker")
            if str(path) in self.environments:
                self.environments.move_to_end(str(path))
                return self.environments[str(path)]
            path = str(Path(path).resolve())
            if path not in self.environments:
                self._trim(self.max_open - 1)
                readahead = ((self.readahead and Path(path).name == "meta")
                             or (image_readahead and Path(path).name == "image"))
                with data_phase("trajectory_lmdb_open"):
                    self.environments[path] = abc130k.acquire_environment(path, readahead)
            self.environments.move_to_end(path)
            return self.environments[path]

    class TransactionReuseStore(ExperimentalStore):
        def __init__(self):
            super().__init__()
            self.transactions = {}

        def _trim(self, limit):
            for key, environment in list(self.environments.items()):
                if len(self.environments) <= limit:
                    break
                if not self.active.get(environment):
                    self.environments.pop(key)
                    for transaction_key in [item for item in self.transactions if item[0] is environment]:
                        self.transactions.pop(transaction_key).abort()
                    abc130k.release_environment(key, environment)

        @contextmanager
        def transaction(self, path):
            with self.lock:
                with data_phase("trajectory_lmdb_environment"):
                    environment = self.environment(path)
                    self.active[environment] = self.active.get(environment, 0) + 1
                transaction_key = (environment, threading.get_ident())
                try:
                    if transaction_key not in self.transactions:
                        self.transactions[transaction_key] = environment.begin()
                    transaction = self.transactions[transaction_key]
                except BaseException:
                    self.active[environment] -= 1
                    if not self.active[environment]:
                        del self.active[environment]
                    self._trim(self.max_open)
                    raise
            try:
                yield transaction
            finally:
                with self.lock:
                    self.active[environment] -= 1
                    if not self.active[environment]:
                        del self.active[environment]
                    self._trim(self.max_open)

        def close(self):
            with self.lock:
                if self.active:
                    raise RuntimeError("cannot close trajectory LMDB while transactions are active")
                for transaction in self.transactions.values():
                    transaction.abort()
                self.transactions.clear()
                super().close()

    abc130k.ReadonlyStore = TransactionReuseStore if reuse_transaction else ExperimentalStore


def collect_steps(iterator, prepare, steps, sleep_seconds, world, profiles=None, sample_trace=False):
    results = []
    for step in range(1, steps + 1):
        started = time.monotonic()
        waits = {"vqa": 0.0, "trajectory": 0.0}
        batches = []
        for _ in range(2):
            before = time.monotonic()
            batch = next(iterator)
            waits[batch["domain"]] += time.monotonic() - before
            if profiles is not None:
                for item in batch["items"]:
                    if "_data_profile" in item:
                        record = dict(item["_data_profile"])
                        if sample_trace and batch["domain"] == "trajectory":
                            record["sample_identity"] = [item["source"], item["episode_id"], item["task"],
                                                         item["anchor_step"], item["target_step"]]
                        profiles[batch["domain"]].append(record)
            batches.append(batch)
        before = time.monotonic()
        prepare(batches)
        prepare_seconds = time.monotonic() - before
        if sleep_seconds:
            time.sleep(sleep_seconds)
        values = torch.tensor([waits["vqa"], waits["trajectory"], prepare_seconds,
                               time.monotonic() - started], dtype=torch.float64)
        if world > 1:
            dist.all_reduce(values, op=dist.ReduceOp.MAX)
        result = {"step": step, "vqa_wait": values[0].item(),
                  "trajectory_wait": values[1].item(), "prepare": values[2].item(),
                  "step_seconds": values[3].item()}
        results.append(result)
        if world == 1 or dist.get_rank() == 0:
            print(json.dumps({"event": "loader_step", **result}), flush=True)
    return results


def summarize_profiles(profiles):
    summary = {}
    for domain, records in profiles.items():
        metrics = {}
        for record in records:
            for name, value in record.items():
                if name.endswith("_seconds") and isinstance(value, (float, int)):
                    metrics.setdefault(name, []).append(value)
        summary[domain] = {}
        for name, values in metrics.items():
            values.sort()
            summary[domain][name] = {
                "count": len(values), "mean": statistics.mean(values),
                "median": statistics.median(values), "p95": values[int((len(values) - 1) * .95)],
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--simulate-step-seconds", type=float, default=0.0)
    parser.add_argument("--abc-lmdb-max-open", type=int, default=4)
    parser.add_argument("--abc-image-readahead", action="store_true")
    parser.add_argument("--abc-reuse-read-txn", action="store_true")
    parser.add_argument("--abc-io-experiment", choices=("none", "parallel", "batch"), default="none")
    parser.add_argument("--sample-trace", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    if args.steps < 1 or args.simulate_step_seconds < 0 or args.abc_lmdb_max_open < 1:
        parser.error("steps and ABC LMDB handle limit must be positive; simulated time must be nonnegative")
    cfg = TrainConfig.from_yaml(args.config, **parse_config_overrides(args.set))
    if not cfg.mixed_training or cfg.grad_accum_steps != 2 or cfg.mixed_domain_cycle != ["vqa", "trajectory"]:
        parser.error("benchmark requires the production VQA/trajectory cycle with accum=2")
    if args.abc_io_experiment != "none" and (cfg.profile_image_io or args.abc_reuse_read_txn
                                               or (args.abc_io_experiment == "batch" and cfg.data_profile_every)):
        parser.error("ABC IO experiments cannot use image profiling, transaction reuse, or batch sample profiling")
    rank = int(os.environ["RANK"])
    preparation_world = int(os.environ["WORLD_SIZE"])
    world = 2
    if preparation_world != cfg.data_preparation_ranks:
        parser.error("launched ranks must equal data_preparation_ranks")
    cfg.validate_batch_size(world)
    started = time.monotonic()
    with collective_preparation(rank, preparation_world, io_threads=cfg.data_preparation_threads,
                                io_readahead=cfg.data_preparation_readahead,
                                worker_ranks=cfg.data_preparation_ranks) as preparation:
        preparation.agree(cfg.to_dict())
        tokenizer = preparation.checked(lambda: load_tokenizer(canvas=cfg.text_canvas))
        loader = make_mixed_loader(cfg, min(rank, world - 1), world, tokenizer, preparation=preparation)
    if not finish_mixed_preparation(loader, rank, world):
        return
    preparation_seconds = time.monotonic() - started
    if args.abc_lmdb_max_open != 4 or args.abc_image_readahead or args.abc_reuse_read_txn:
        if torch.multiprocessing.get_start_method() != "fork":
            parser.error("ABC LMDB experiments require fork workers")
        configure_abc_lmdb(args.abc_lmdb_max_open, args.abc_image_readahead, args.abc_reuse_read_txn)
    if args.abc_io_experiment != "none":
        if torch.multiprocessing.get_start_method() != "fork":
            parser.error("ABC IO experiments require fork workers")
        from trajectory_io_experiments import configure_trajectory_io

        configure_trajectory_io(args.abc_io_experiment)
    with ExitStack() as resources:
        data = resources.enter_context(closing(iter(loader)))
        if loader.validation is not None:
            resources.callback(loader.validation.close)
            loader.validation.start()
        init_process_group("gloo")
        resources.callback(dist.destroy_process_group)
        dist.barrier()
        benchmark_started = time.monotonic()
        profiles = {"vqa": [], "trajectory": []}
        results = collect_steps(data, lambda batches: prepare_mixed_window(batches, cfg, tokenizer, "cpu"),
                                args.steps, args.simulate_step_seconds, world, profiles, args.sample_trace)
        benchmark_seconds = torch.tensor(time.monotonic() - benchmark_started, dtype=torch.float64)
        dist.all_reduce(benchmark_seconds, op=dist.ReduceOp.MAX)
        all_profiles = [None] * world
        dist.all_gather_object(all_profiles, profiles)
        if rank == 0:
            combined_profiles = {domain: [record for profile in all_profiles for record in profile[domain]]
                                 for domain in profiles}
            if args.sample_trace:
                print(json.dumps({"event": "sample_profile_records", "profiles": all_profiles}), flush=True)
            summary = {key: statistics.mean(row[key] for row in results)
                       for key in ("vqa_wait", "trajectory_wait", "prepare", "step_seconds")}
            print(json.dumps({"event": "loader_benchmark", "steps": args.steps,
                              "micro": cfg.micro_batch_size, "accum": cfg.grad_accum_steps,
                              "workers_per_domain_per_rank": cfg.num_workers, "prefetch": cfg.prefetch,
                              "abc_lmdb_max_open": args.abc_lmdb_max_open,
                              "abc_image_readahead": args.abc_image_readahead,
                              "abc_reuse_read_txn": args.abc_reuse_read_txn,
                              "abc_io_experiment": args.abc_io_experiment,
                              "simulated_compute_seconds": args.simulate_step_seconds,
                              "preparation_seconds": preparation_seconds, "mean_seconds": summary,
                              "benchmark_seconds": benchmark_seconds.item(),
                              "samples_per_second": cfg.batch_size * args.steps / benchmark_seconds.item(),
                              "sampled_worker_timings": summarize_profiles(combined_profiles),
                              "cuda_initialized": torch.cuda.is_initialized(),
                              "note": "component maxima can come from different ranks; not additive",
                              "steps_detail": results}), flush=True)


if __name__ == "__main__":
    main()
