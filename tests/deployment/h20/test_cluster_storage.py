"""Exercise node-local checkpoint recovery with CPU/Gloo. Last modified: 2026-11-19."""

from datetime import timedelta
import os
from pathlib import Path
import socket
import tempfile
import time
import unittest

from deployment.H20.submit.job_storage import distribute_checkpoint, job_output_root


def phase_checks(rank, world, port):
    import torch
    import torch.distributed as dist
    from juice.dataloader.common.preparation import collective_preparation
    from juice.utils.distributed import init_process_group
    from deployment.H20.submit.mixed_h20 import cpu_collective

    torch.set_num_threads(1)
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world),
                      TORCHELASTIC_USE_AGENT_STORE='True', TORCHELASTIC_RESTART_COUNT='0')
    check = unittest.TestCase()
    for phase in range(3):
        cpu_collective(lambda: dist.barrier())
        time.sleep(rank * 0.1)
        with collective_preparation(rank, world) as preparation:
            preparation.agree(phase)
            check.assertEqual(list(preparation.map(abs, [-1, -2, -3])), [(-1, 1), (-2, 2), (-3, 3)])
        time.sleep(rank * 0.1)
        init_process_group('gloo', timeout=timedelta(seconds=60))
        try:
            value = torch.tensor(rank)
            dist.all_reduce(value)
            check.assertEqual(value.item(), world * (world - 1) // 2)
        finally:
            dist.destroy_process_group()
    check.assertFalse(torch.cuda.is_initialized())


def transfer_checks(rank, world, port, temporary):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=world, timeout=timedelta(seconds=60))
    check = unittest.TestCase()
    node = rank // 2
    root = Path(temporary)
    try:
        for shared in (False, True):
            directory = root / ("shared" if shared else f"node_{node}")
            path = directory / "run" / "checkpoints" / "checkpoint_000100.pt"
            if rank == 0:
                path.parent.mkdir(parents=True)
                torch.save({"step": 100, "model": torch.arange(3000), "optimizer": {"step": 100},
                            "ema": torch.ones(4), "ema_fast": torch.zeros(4)}, path)
            dist.barrier()
            if not shared and node:
                check.assertFalse(path.exists())
            received = distribute_checkpoint(path, rank, local_world_size=2, chunk_bytes=4093)
            payload = torch.load(received, map_location="cpu", weights_only=True, mmap=True)
            check.assertEqual(payload["step"], 100)
            check.assertTrue(torch.equal(payload["model"], torch.arange(3000)))
            check.assertEqual(payload["optimizer"], {"step": 100})
            check.assertTrue(torch.equal(payload["ema"], torch.ones(4)))
            check.assertTrue(torch.equal(payload["ema_fast"], torch.zeros(4)))
            hashes = [None] * world
            import hashlib

            dist.all_gather_object(hashes, hashlib.sha256(received.read_bytes()).hexdigest())
            check.assertEqual(len(set(hashes)), 1)
            if node:
                check.assertEqual(received.parent.name, "node_1")
            with check.assertRaisesRegex(RuntimeError, "Refusing to overwrite"):
                distribute_checkpoint(path, rank, local_world_size=2, chunk_bytes=4093)
            check.assertEqual(hashlib.sha256(received.read_bytes()).hexdigest(), hashes[0])
        with check.assertRaisesRegex(RuntimeError, "FileNotFoundError"):
            distribute_checkpoint(root / "missing.pt", rank, local_world_size=2)
        if rank == 0:
            (root / "empty.pt").touch()
        dist.barrier()
        with check.assertRaisesRegex(ValueError, "empty checkpoint"):
            distribute_checkpoint(root / "empty.pt", rank, local_world_size=2)
        check.assertFalse(torch.cuda.is_initialized())
    finally:
        dist.destroy_process_group()


class ClusterStorageTests(unittest.TestCase):
    def test_reinitialization_uses_fresh_keys_in_persistent_agent_store(self):
        import torch.distributed as dist
        import torch.multiprocessing as multiprocessing

        store = dist.TCPStore('127.0.0.1', 0, world_size=5, is_master=True,
                              wait_for_workers=False, timeout=timedelta(seconds=60))
        multiprocessing.spawn(phase_checks, args=(4, store.port), nprocs=4, join=True)

    def test_output_is_job_data_not_bucket_or_jfs(self):
        self.assertEqual(job_output_root("/job_data/uflow"), Path("/job_data/uflow").resolve())
        for path in ("/horizon-bucket/output", "/jfs-public/output", "/home/output", "/job_data/../output"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                job_output_root(path)

    def test_node_local_and_shared_resume_on_cpu(self):
        import torch.multiprocessing as multiprocessing

        with tempfile.TemporaryDirectory() as temporary:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            multiprocessing.spawn(transfer_checks, args=(4, port, temporary), nprocs=4, join=True)


if __name__ == "__main__":
    unittest.main()
