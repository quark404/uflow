from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
import pickle
import subprocess
import tempfile
from threading import Barrier
import unittest
from unittest import mock

import lmdb
import torch.distributed as dist
import torch.multiprocessing as multiprocessing

from deployment.H20.optimization.benchmark_loader import collect_steps, configure_abc_lmdb, summarize_profiles


def distributed_loader_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        batches = iter({"domain": domain, "items": [rank]} for domain in ("vqa", "trajectory") * 2)
        results = collect_steps(batches, lambda items: None, steps=2, sleep_seconds=0, world=2)
        assert [result["step"] for result in results] == [1, 2]
    finally:
        dist.destroy_process_group()


class LoaderBenchmarkTest(unittest.TestCase):
    def test_default_experiment_output_uses_date_directory(self):
        helper = Path(__file__).resolve().parents[3] / "deployment/H20/optimization/run_paths.sh"
        with tempfile.TemporaryDirectory() as directory:
            output = subprocess.check_output(
                ["bash", "-c", 'source "$1"; h20_experiment_output loader_cpu', "_", str(helper)],
                env={**os.environ, "UFLOW_EXPERIMENT_ROOT": directory}, text=True).strip()
            path = Path(output)
            self.assertEqual(path.parent.parent, Path(directory))
            datetime.strptime(path.parent.name, "%Y-%m-%d")
            self.assertTrue(path.name.startswith("loader_cpu_"))
            self.assertFalse(path.exists())

    def test_consumes_two_domains_per_step_without_cuda(self):
        batches = [{"domain": domain, "items": [index]}
                   for index, domain in enumerate(("vqa", "trajectory") * 3)]
        prepare = mock.Mock()
        results = collect_steps(iter(batches), prepare, steps=3, sleep_seconds=0, world=1)
        self.assertEqual(len(results), 3)
        self.assertEqual(prepare.call_count, 3)
        for call in prepare.call_args_list:
            self.assertEqual([batch["domain"] for batch in call.args[0]], ["vqa", "trajectory"])
        for number, result in enumerate(results, start=1):
            self.assertEqual(result["step"], number)
            for key in ("vqa_wait", "trajectory_wait", "prepare", "step_seconds"):
                self.assertGreaterEqual(result[key], 0)

    def test_two_rank_gloo(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(distributed_loader_worker, args=(Path(directory) / "rendezvous",),
                                  nprocs=2, join=True)

    def test_summarize_worker_timings(self):
        summary = summarize_profiles({"vqa": [{"lmdb_get_seconds": 1.0}, {"lmdb_get_seconds": 3.0}],
                                      "trajectory": []})
        self.assertEqual(summary["vqa"]["lmdb_get_seconds"]["count"], 2)
        self.assertEqual(summary["vqa"]["lmdb_get_seconds"]["median"], 2.0)
        self.assertEqual(summary["trajectory"], {})

    def test_abc_lmdb_ablation_preserves_values_and_sets_options(self):
        from juice.dataloader.trajectory.abc130k import dataset as abc130k

        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / str(number) / name
                     for number, name in enumerate(("image", "meta", "image"))]
            for number, path in enumerate(paths):
                path.mkdir(parents=True)
                with lmdb.open(str(path), map_size=1024 * 1024) as env:
                    with env.begin(write=True) as txn:
                        txn.put(b"value", pickle.dumps(number))
            with mock.patch.object(abc130k, "ReadonlyStore", abc130k.ReadonlyStore):
                configure_abc_lmdb(2, True)
                store = abc130k.ReadonlyStore()
                try:
                    with mock.patch.object(lmdb, "open", wraps=lmdb.open) as opened:
                        self.assertEqual([store.get(path, "value") for path in paths], [0, 1, 2])
                    self.assertEqual(len(store.environments), 2)
                    self.assertEqual([call.kwargs["readahead"] for call in opened.call_args_list],
                                     [True, False, True])
                    self.assertEqual(store.get(paths[0], "value"), 0)
                finally:
                    store.close()

    def test_abc_lmdb_transaction_reuse_and_eviction(self):
        from juice.dataloader.trajectory.abc130k import dataset as abc130k

        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / str(number) for number in range(3)]
            for number, path in enumerate(paths):
                path.mkdir()
                with lmdb.open(str(path), map_size=1024 * 1024) as env:
                    with env.begin(write=True) as txn:
                        txn.put(b"value", pickle.dumps(number))
            with mock.patch.object(abc130k, "ReadonlyStore", abc130k.ReadonlyStore):
                configure_abc_lmdb(2, False, reuse_transaction=True)
                store = abc130k.ReadonlyStore()
                try:
                    with store.transaction(paths[0]) as first:
                        self.assertEqual(store.get(paths[0], "value", transaction=first), 0)
                    with store.transaction(paths[0]) as second:
                        self.assertIs(first, second)
                    self.assertEqual(store.get(paths[1], "value"), 1)
                    self.assertEqual(store.get(paths[2], "value"), 2)
                    self.assertEqual(len(store.transactions), 2)
                    with self.assertRaises(lmdb.Error):
                        first.get(b"value")
                    self.assertEqual(store.get(paths[0], "value"), 0)
                    with store.transaction(paths[0]):
                        with self.assertRaises(RuntimeError):
                            store.close()
                finally:
                    store.close()
                self.assertEqual(store.transactions, {})

    def test_reused_transactions_allow_concurrent_threads(self):
        from juice.dataloader.trajectory.abc130k import dataset as abc130k

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "meta"
            path.mkdir()
            with lmdb.open(str(path), map_size=1024 * 1024) as env:
                with env.begin(write=True) as txn:
                    txn.put(b"value", pickle.dumps(42))
            with mock.patch.object(abc130k, "ReadonlyStore", abc130k.ReadonlyStore):
                configure_abc_lmdb(2, False, reuse_transaction=True)
                store = abc130k.ReadonlyStore()
                barrier = Barrier(2, timeout=5)

                def read():
                    with store.transaction(path) as transaction:
                        barrier.wait()
                        return transaction, store.get(path, "value", transaction=transaction)

                try:
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        future = executor.submit(read)
                        first, value = read()
                        second, other_value = future.result()
                    self.assertIsNot(first, second)
                    self.assertEqual((value, other_value), (42, 42))
                    self.assertEqual(len(store.transactions), 2)
                finally:
                    store.close()


if __name__ == "__main__":
    unittest.main()
