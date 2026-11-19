"""RoboTwin cluster launcher topology. Last modified: 2026-11-19."""

import importlib
import unittest


launcher = importlib.import_module("deployment.5090.submit.launcher")
submitter = importlib.import_module("deployment.5090.submit.submit")


class RoboTwinClusterTest(unittest.TestCase):
    def test_multi_node_and_debug_training_worlds(self):
        full = launcher.frozen_robotwin_command(4, 2, "10.1.2.3")
        self.assertIn("--nnodes=4", full)
        self.assertIn("--nproc-per-node=8", full)
        self.assertIn("--node-rank=2", full)
        self.assertIn("--master-addr=10.1.2.3", full)
        self.assertEqual(full[-1], "32")

        debug = launcher.frozen_robotwin_command(1, 0, None)
        self.assertIn("--nnodes=1", debug)
        self.assertIn("--nproc-per-node=32", debug)
        self.assertIn("--master-addr=127.0.0.1", debug)
        self.assertEqual(debug[-1], "4")

    def test_batch_and_checkpoint_overrides(self):
        full = submitter.recipe_settings({}, "rwn32", 4, "/horizon-bucket/x")
        self.assertEqual((full["batch_size"], full["grad_accum_steps"]), (4096, 16))
        self.assertEqual((full["validation_every"], full["ckpt_every"], full["save_keep"]), (1000, 5000, 12))
        self.assertEqual(full["ckpt_milestones"][-1], 60000)
        debug = submitter.recipe_settings({}, "rwn4", 1, "/horizon-bucket/x")
        self.assertEqual((debug["batch_size"], debug["grad_accum_steps"]), (512, 16))
        self.assertEqual((debug["num_steps"], debug["validation_every"], debug["ckpt_every"]), (500, 250, 250))


if __name__ == "__main__":
    unittest.main()
