"""Clean2500 cluster sampling ablations. Last modified: 2026-11-19."""

import importlib
from pathlib import Path
import shlex
import unittest


submitter = importlib.import_module("deployment.H20.scripts.clean2500_sampling.submit")


class Clean2500SamplingTests(unittest.TestCase):
    def test_six_recipes_and_disabled_tasks(self):
        self.assertEqual(len(submitter.WEIGHTS), 6)
        self.assertEqual(submitter.WEIGHTS["ratio42211"], (.4, .1, .2, .2, .1))
        self.assertEqual(submitter.WEIGHTS["ratio805"], (.8, .05, .05, .05, .05))
        for label, weights in submitter.WEIGHTS.items():
            with self.subTest(label=label):
                self.assertAlmostEqual(sum(weights), 1.)
                self.assertGreater(weights[0], 0)
                if label.startswith("no_"):
                    self.assertEqual(weights.count(0.), 1)
                    self.assertEqual(weights[0], .625)
                    self.assertEqual(sorted(weights[1:]), [0., .125, .125, .125])
                command = submitter.command("run", weights)
                self.assertEqual(command[command.index("--task-weights") + 1:command.index("--eef8-xyz-stats")],
                                 [f"{task}={weight}" for task, weight in zip(submitter.TASKS, weights)])
                self.assertIn("lambda_img=1.0", command)
                self.assertIn("mixed_compact_features=true", command)
                self.assertIn("mixed_worker_prepare=true", command)

    def test_cluster_topology_and_launcher(self):
        spec = submitter.job_spec("c2s_test", submitter.WEIGHTS["no_goal"], Path("/tmp/slot"), Path("/tmp/source"))
        self.assertEqual((spec["queue_name"], spec["num_workers"], spec["gpu_per_worker"]),
                         (submitter.QUEUE, 1, 2))
        command = shlex.split(spec["python_executable"])
        self.assertEqual(command[command.index("--image-read-mode") + 1], "parallel")
        self.assertEqual(command[command.index("--task-cache-dir") + 1], str(submitter.INDEX))
        for setting in ("num_steps=15000", "micro_batch_size=64", "grad_accum_steps=2", "prefetch=32",
                        "num_workers=16", "warmup_steps=1000", "lr_schedule=cosine", "validation_every=1000",
                        "ckpt_every=5000", "tensorboard=true", "mmrit_sdpa_backend=cudnn"):
            self.assertIn(setting, command)


if __name__ == "__main__":
    unittest.main()
