"""Shared synthetic mixed-data fixtures and CPU-only trainer harness."""

import contextlib
from dataclasses import replace
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from tests.helpers import lmdb_vqa as vqa_fixtures
from tests.helpers import trajectories as trajectory_fixtures


class Tokenizer(vqa_fixtures.Tokenizer):
    unk_token_id = 2

    def __init__(self):
        self.calls = []

    def __call__(self, texts, max_length=128, **kwargs):
        if isinstance(texts, str):
            return super().__call__(texts, max_length=max_length, **kwargs)
        self.calls.append(list(texts))
        rows = [[sum(word.encode()) % 1000 + 3 for word in text.split()] + [1] for text in texts]
        if kwargs.get("truncation"):
            rows = [row[:-1][:max_length - 1] + [1] for row in rows]
        width = max(max_length, max(map(len, rows)))
        tokens = torch.tensor([row + [0] * (width - len(row)) for row in rows])
        return {"input_ids": tokens, "attention_mask": tokens != 0}


class TextEncoder(trajectory_fixtures.FakeTextEncoder):
    def __init__(self):
        self.tokenizer = Tokenizer()


class MixedDataTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        fixture = vqa_fixtures.LMDBVQAFixture(Path(temporary.name))
        self.vqa_fixture = fixture
        self.root = fixture.root
        pack = self.root / "trajectory/train/task/chunk_000"
        trajectory_fixtures.write_pack(pack)
        self.source = trajectory_fixtures.source_config(pack)
        self.path = self.root / "tasks.yaml"
        trajectory_fixtures.write_config(self.path, self.source)
        self.cfg = replace(fixture.cfg, run_name="mixed-test", trajectory_config=str(self.path),
                           language_protocol="separate_v1",
                           action_mode="padded", action_dim=32, action_horizon=2, mixed_training=True,
                           vla_tasks={name: 1. for name in ("vqa_answer", "action_policy", "goal_prediction", "world_model")},
                           image_size=8, text_canvas=16, hidden_size=16, depth=1, num_heads=2, head_dim=8,
                           micro_batch_size=2, grad_accum_steps=2, batch_size=4)
        self.text_encoder = TextEncoder()
        self.image_encoder = trajectory_fixtures.FakeImageEncoder()


class _CPUAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        kwargs.pop("fused")
        super().__init__(*args, **kwargs)


class _CPUTorch:
    def __init__(self):
        self.optim = SimpleNamespace(AdamW=_CPUAdamW)
        self.cuda = mock.Mock()
        self.cuda.is_initialized.return_value = False
        self.cuda.max_memory_allocated.return_value = 0
        self.cuda.max_memory_reserved.return_value = 0

    def __getattr__(self, name):
        return getattr(torch, name)

    def device(self, *args):
        return torch.device("cpu")


@contextlib.contextmanager
def cpu_training(image_encoder, text_encoder):
    with mock.patch.dict(os.environ, {}, clear=True), \
            mock.patch("juice.training.engine.torch", _CPUTorch()), \
            mock.patch("juice.model.representations.load_tokenizer", return_value=text_encoder.tokenizer), \
            mock.patch("juice.training.engine.T5TextEncoder", return_value=text_encoder), \
            mock.patch("juice.training.engine.build_image_encoder", return_value=image_encoder), \
            mock.patch.object(text_encoder, "to", return_value=text_encoder, create=True), \
            mock.patch.object(image_encoder, "to", return_value=image_encoder, create=True), \
            contextlib.redirect_stdout(io.StringIO()):
        yield
