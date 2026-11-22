"""Vulkan renderer preflight without a GPU. Last modified: 2026-11-22."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from evaluation.simulation.runners.renderer import preflight_renderer


class RendererPreflightTest(unittest.TestCase):
    def test_selects_working_icd_and_probes_each_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bad = root / "bad.json"
            good = root / "nvidia_icd.json"
            egl = root / "10_nvidia.json"
            for path in (bad, good, egl):
                path.write_text("{}")
            calls = []

            def execute(command, *, env, **kwargs):
                if command[0] == "nvidia-smi":
                    return SimpleNamespace(stdout="00000000:01:00.0\n")
                calls.append((command, env))
                if env["VK_ICD_FILENAMES"] == str(bad):
                    raise subprocess.CalledProcessError(1, command)
                return SimpleNamespace(stdout='{"cuda":"0000:01:00.0","render":"0000:01:00.0"}\n')

            with mock.patch.dict(os.environ, {}, clear=True):
                environment = preflight_renderer(
                    ["0", "1"], python="python3", icd_candidates=[bad, good],
                    egl_candidates=[egl], run=execute)
            self.assertEqual([(env["CUDA_VISIBLE_DEVICES"], env["VK_ICD_FILENAMES"]) for _, env in calls],
                             [("0", str(bad)), ("0", str(good)), ("1", str(good))])
            self.assertEqual(environment["__EGL_VENDOR_LIBRARY_FILENAMES"], str(egl))

    def test_rejects_mismatched_cuda_and_vulkan_devices(self):
        with tempfile.TemporaryDirectory() as directory:
            icd = Path(directory) / "nvidia_icd.json"
            icd.write_text("{}")
            result = SimpleNamespace(stdout='{"cuda":"0000:01:00.0","render":"0000:02:00.0"}')
            smi = SimpleNamespace(stdout="00000000:01:00.0")
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                preflight_renderer(["0"], python="python3", icd_candidates=[icd], egl_candidates=[],
                                   run=mock.Mock(side_effect=[result, smi]))

    def test_rejects_renderer_on_an_unallocated_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            icd = Path(directory) / "nvidia_icd.json"
            icd.write_text("{}")
            result = SimpleNamespace(stdout='{"cuda":"0000:01:00.0","render":"0000:01:00.0"}')
            smi = SimpleNamespace(stdout="00000000:02:00.0")
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                preflight_renderer(["1"], python="python3", icd_candidates=[icd], egl_candidates=[],
                                   run=mock.Mock(side_effect=[result, smi]))

    def test_failure_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            icd = Path(directory) / "nvidia_icd.json"
            icd.write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "Vulkan"):
                preflight_renderer(["0"], python="python3", icd_candidates=[icd], egl_candidates=[],
                                   run=mock.Mock(side_effect=subprocess.CalledProcessError(1, "python")))


if __name__ == "__main__":
    unittest.main()
