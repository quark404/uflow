"""CPU preparation helpers exit before training. Last modified: 2026-11-22."""

import os
import socket
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing

from juice.dataloader.common.preparation import collective_preparation
from juice.utils.distributed import init_process_group
from juice.training.config import TrainConfig
from juice.training.engine import finish_mixed_preparation, train
from tests.helpers.vla import config


def handoff_worker(rank, port, preparation_world=4, training_world=2):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                      RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(preparation_world))
    torch.set_num_threads(1)
    with collective_preparation(rank, preparation_world, io_threads=16) as preparation:
        result = list(preparation.map(abs, range(-96, 0)))
        assert [value for job, value in result] == list(range(96, 0, -1))
        assert not torch.cuda.is_initialized()
    dataset = Mock()
    loader = SimpleNamespace(validation=Mock(), loaders={
        "trajectory": SimpleNamespace(dataset=SimpleNamespace(dataset=dataset))})
    if not finish_mixed_preparation(loader, rank, training_world):
        dataset.close.assert_called_once()
        loader.validation.close.assert_called_once()
        assert not torch.cuda.is_initialized()
        return
    init_process_group("gloo")
    try:
        assert dist.get_world_size() == training_world
        value = torch.tensor(rank + 1)
        dist.all_reduce(value)
        assert value.item() == training_world * (training_world + 1) // 2
        dataset.close.assert_not_called()
        assert not torch.cuda.is_initialized()
        print(f"handoff_training_ready rank={rank} world={training_world} cuda_initialized=False", flush=True)
    finally:
        dist.destroy_process_group()


class PreparationHandoffTests(unittest.TestCase):
    def test_trainer_helper_uses_training_partition_without_starting_workers_or_cuda(self):
        cfg = Mock(mixed_training=True, trajectory_config=None, posttrain_from=None, data_preparation_ranks=32,
                   data_preparation_threads=16, data_preparation_readahead=True, text_canvas=8)
        preparation = Mock()
        preparation.checked.side_effect = lambda function: function()
        context = Mock()
        context.__enter__ = Mock(return_value=preparation)
        context.__exit__ = Mock(return_value=False)
        loader = MagicMock(validation=None, loaders={"trajectory": MagicMock()})
        with patch.dict(os.environ, WORLD_SIZE="32", RANK="31", LOCAL_RANK="31"), \
                patch("juice.training.engine.check_tensorboard_available"), \
                patch("juice.dataloader.common.preparation.collective_preparation", return_value=context) as collective, \
                patch("juice.model.representations.load_tokenizer", return_value="tokenizer"), \
                patch("juice.dataloader.mixed.make_mixed_loader", return_value=loader) as build_loader, \
                patch("juice.training.engine.torch.cuda.set_device") as cuda:
            train(cfg, training_world_size=4)
        collective.assert_called_once_with(31, 32, io_threads=16, io_readahead=True, worker_ranks=32)
        build_loader.assert_called_once_with(cfg, 3, 4, "tokenizer", resume_key=0, preparation=preparation)
        loader.loaders["trajectory"].dataset.dataset.close.assert_called_once()
        cuda.assert_not_called()

    def test_collective_preparation_then_smaller_training_group(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        multiprocessing.spawn(handoff_worker, args=(port,), nprocs=4, join=True)

    def test_32_helpers_only_first_four_continue(self):
        for rank in range(32):
            loader = SimpleNamespace(validation=Mock(), loaders={
                "trajectory": SimpleNamespace(dataset=SimpleNamespace(dataset=Mock()))})
            with patch.dict(os.environ, WORLD_SIZE="32"):
                self.assertEqual(finish_mixed_preparation(loader, rank, 4), rank < 4)
                self.assertEqual(os.environ["WORLD_SIZE"], "4" if rank < 4 else "32")

    def test_invalid_launch_rejected_before_data_or_cuda(self):
        cfg = TrainConfig(run_name="invalid-launch")
        with patch.dict(os.environ, WORLD_SIZE="4", RANK="0"):
            for world in (0, 5, True):
                with self.subTest(world=world), self.assertRaises(ValueError):
                    train(cfg, training_world_size=world)
            cfg.data_preparation_ranks = 32
            with self.assertRaisesRegex(ValueError, "launched world_size"):
                train(cfg)
