import copy
import unittest
from unittest.mock import patch

import torch

from juice.dataloader.transfer import map_tensors
from juice.training.objectives.vla import TASKS, prepare_task_sampling, task_sampling_weights, vla_flow_loss
from tests.helpers import vla as fixtures


class PreparedTaskTests(unittest.TestCase):
    def setUp(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.manual_seed(4242)
        self.model = fixtures.model()
        self.encoded = fixtures.batch()
        self.cfg = fixtures.config("action_policy")
        self.cfg.vla_tasks = {task: (position + 1) / 7 for position, task in enumerate(TASKS)}
        self.cfg.mixed_training = True
        self.encoded["task_ids"] = torch.tensor([0, 1])

    def compare(self, device, *, compile_model=False):
        model = copy.deepcopy(self.model).to(device)
        if compile_model:
            model = torch.compile(model)
        baseline_cfg = copy.copy(self.cfg)
        baseline_cfg.mixed_prepare_tasks = False
        candidate_cfg = copy.copy(self.cfg)
        candidate_cfg.mixed_prepare_tasks = True
        for position, task in enumerate(TASKS):
            with self.subTest(task=task, device=str(device)):
                cpu = copy.deepcopy(self.encoded)
                cpu["task_ids"] = torch.tensor([position, (position + 1) % len(TASKS)])
                before = torch.random.get_rng_state()
                sampling = prepare_task_sampling(cpu, candidate_cfg)
                self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
                baseline = map_tensors(cpu, lambda tensor: tensor.to(device))
                candidate = {**baseline, "task_sampling": map_tensors(sampling, lambda tensor: tensor.to(device))}
                torch.testing.assert_close(task_sampling_weights(baseline, baseline_cfg),
                                           candidate["task_sampling"]["weights"], rtol=0, atol=0)
                results = []
                for cfg, encoded in ((baseline_cfg, baseline), (candidate_cfg, candidate)):
                    model.zero_grad(set_to_none=True)
                    torch.manual_seed(17)
                    normalization = torch.tensor([.01, .02, .03], device=device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        loss, metrics = vla_flow_loss(model, encoded, cfg, loss_normalization=normalization)
                    loss.backward()
                    results.append((loss.detach(), metrics,
                                    [parameter.grad.clone() for parameter in model.parameters() if parameter.grad is not None],
                                    torch.random.get_rng_state(),
                                    torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
                tolerance = {"rtol": 1e-5, "atol": 1e-6} if device.type == "cuda" else {"rtol": 0, "atol": 0}
                torch.testing.assert_close(results[0][:3], results[1][:3], **tolerance)
                torch.testing.assert_close(results[0][3:], results[1][3:], rtol=0, atol=0)
                with patch("juice.training.objectives.vla.task_sampling_weights", side_effect=AssertionError("GPU eligibility repeated")):
                    vla_flow_loss(model, candidate, candidate_cfg, loss_normalization=normalization)

    def test_cpu_all_tasks_preserve_losses_metrics_gradients_and_rng(self):
        self.compare(torch.device("cpu"))

    def test_validation_without_window_keeps_legacy_sampling(self):
        baseline_cfg = copy.copy(self.cfg)
        candidate_cfg = copy.copy(self.cfg)
        candidate_cfg.mixed_prepare_tasks = True
        results = []
        for cfg in (baseline_cfg, candidate_cfg):
            torch.manual_seed(17)
            results.append(vla_flow_loss(self.model, self.encoded, cfg, reduce_metrics=False))
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_compiled_all_tasks_preserve_losses_metrics_gradients_and_rng(self):
        self.compare(torch.device("cuda", 0), compile_model=True)

    def test_missing_target_zero_weight_and_unknown_task_still_fail_before_gpu(self):
        baseline = copy.deepcopy(self.encoded)
        baseline["present"]["A"].fill_(False)
        zero_weight = copy.deepcopy(self.cfg)
        zero_weight.vla_tasks = {**self.cfg.vla_tasks, "action_policy": 0.}
        unknown = copy.deepcopy(self.encoded)
        unknown["task_ids"][0] = len(TASKS)
        for encoded, cfg in ((baseline, self.cfg), (self.encoded, zero_weight), (unknown, self.cfg)):
            with self.subTest(ids=encoded["task_ids"]), self.assertRaisesRegex(ValueError, "no eligible"):
                prepare_task_sampling(encoded, cfg)

    def test_preparation_requires_cpu_explicit_tasks_and_mixed_window(self):
        cfg = copy.copy(self.cfg)
        cfg.mixed_prepare_tasks = True
        with self.assertRaisesRegex(ValueError, "prepared mixed window"):
            vla_flow_loss(self.model, self.encoded, cfg, loss_normalization=torch.ones(3))
        encoded = copy.deepcopy(self.encoded)
        encoded["task_ids"] = torch.zeros(2)
        with self.assertRaisesRegex(ValueError, "long"):
            prepare_task_sampling(encoded, cfg)
        del encoded["task_ids"]
        with self.assertRaisesRegex(ValueError, "explicit task_ids"):
            prepare_task_sampling(encoded, cfg)
        encoded = {**self.encoded, "A": self.encoded["A"].to("meta")}
        with self.assertRaisesRegex(ValueError, "on CPU"):
            prepare_task_sampling(encoded, cfg)


if __name__ == "__main__":
    unittest.main()
