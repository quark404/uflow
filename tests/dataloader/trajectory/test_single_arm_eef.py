"""Single-arm EEF conversion and sidecar contracts.

Last modified: 2026-11-25
"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.data.trajectory.eef_single_arm import align_command, convert, encode_pose, matrix_error
from scripts.data.trajectory.verify_eef_sidecars import verify


class SingleArmEEFTests(unittest.TestCase):
    def test_rotation_edge_cases(self):
        rotations = Rotation.from_rotvec([[0, 0, 0], [np.pi, 0, 0], [0, -np.pi, 0], [0.3, 1.2, -2.1]]).as_matrix()
        output, mask = encode_pose(np.ones((4, 3)), rotations, [0, 1, 0.2, 0.8])
        self.assertTrue(mask.all())
        self.assertLess(matrix_error(rotations, output, mask), 1e-10)
        np.testing.assert_array_equal(output[:, :3], np.ones((4, 3)))

    def test_invalid_pose_and_gripper_independent(self):
        rotations = np.repeat(np.eye(3)[None], 4, axis=0)
        rotations[1] *= 2
        positions = np.zeros((4, 3))
        positions[2, 0] = np.nan
        output, mask = encode_pose(positions, rotations, [0.5, 0.5, 0.5, np.nan])
        self.assertFalse(mask[1:3, :6].any())
        self.assertTrue(mask[1:3, 6].all())
        self.assertTrue(mask[3, :6].all())
        self.assertFalse(mask[3, 6])
        self.assertTrue(np.isfinite(output).all())

    def test_skip_does_not_compress_time(self):
        output, mask = encode_pose(np.ones((3, 3)), np.repeat(np.eye(3)[None], 3, axis=0), [0, 0.5, 1], [True, False, True])
        self.assertEqual(output.shape, (3, 7))
        self.assertFalse(mask[1].any())
        aligned, valid = align_command(output, mask)
        self.assertFalse(valid[0].any())
        np.testing.assert_array_equal(aligned[1:], output[:-1])
        np.testing.assert_array_equal(valid[1:], mask[:-1])

    def test_shape_and_gripper_range(self):
        with self.assertRaises(ValueError):
            encode_pose(np.zeros((2, 3)), np.eye(3), [0, 1])
        output, mask = encode_pose(np.zeros((2, 3)), np.repeat(np.eye(3)[None], 2, axis=0), [-0.1, 1.1])
        self.assertFalse(mask[:, 6].any())
        np.testing.assert_array_equal(output[:, 6], 0)

    def test_libero_gripper_and_command_alignment(self):
        arrays = {"action": np.array([[0.1, 0, 0, 0, 0, 0, -1], [0.2, 0, 0, 0, 0, 0, 1]])}
        details, cache = convert("libero", arrays, None)
        self.assertFalse(details["physical_validation"])
        np.testing.assert_array_equal(cache["native_eef"][:, 6], [1, 0])
        np.testing.assert_array_equal(cache["source_step"], [-1, 0])
        self.assertFalse(cache["valid"][0].any())
        self.assertAlmostEqual(cache["eef"][1, 0], 0.1)

    def test_quaternion_norm_cannot_resolve_order(self):
        details, cache = convert("rh20t", {"observation/robot_state/cartesian_position": np.array([[0, 0, 0, 1, 0, 0, 0]])}, None)
        self.assertEqual(details["status"], "fields_verified_conversion_blocked")
        self.assertIsNone(cache)
        self.assertEqual(details["checks"]["quaternion_norm_max_abs_from_one"], 0)

    def test_saved_sidecar_accepts_legacy_hash_but_verifies_step_alignment(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            details, cache = convert("libero", {"action": np.zeros((3, 7))}, None)
            path = directory / "sample.npz"
            np.savez_compressed(path, **cache)
            report = {"summary": {"converted_episodes": 1}, "sources": {"fixture": {"family": "libero", "episodes": [
                {"uuid": "fixture", "sidecar": path.name, "sidecar_sha256": "legacy", **details}
            ]}}}
            (directory / "results.json").write_text(json.dumps(report))
            self.assertEqual(verify(directory)["verified_frames"], 3)
            np.savez_compressed(path, **{**cache, "destination_step": np.arange(1, 4)})
            with self.assertRaises(AssertionError):
                verify(directory)


if __name__ == "__main__":
    unittest.main()
