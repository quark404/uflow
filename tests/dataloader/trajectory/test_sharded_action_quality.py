"""Synthetic parity tests for sharded QA and global normalization.

Last modified: 2026-11-27
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from weakref import ref

import numpy as np

from scripts.data.trajectory.action_quality import ActionQuality, EpisodeValues


def episode(identity, start, length, split="train", *, placeholder=False, state_dtype=np.float32):
    position = np.linspace(start, start + length / 4, length, dtype=np.float32)
    observed = position.astype(state_dtype)
    action = np.column_stack((position, np.full_like(position, 0.25)))
    state = np.column_stack((observed * 2 + 1, -observed / 4 - 1, np.full_like(observed, 2)))
    return EpisodeValues(identity, split, length, action, state, placeholder)


class ShardedActionQualityTests(unittest.TestCase):
    def setUp(self):
        self.quality = ActionQuality({
            "action": {"fields": ["target", "grip"], "semantics": "target",
                       "joint": [[0]], "unit_gripper": [[1]], "bounds": {"target": [-10000, 10000]},
                       "step_thresholds": {"joint": [1, 5]}},
            "state": {"fields": ["observed", "other", "constant"], "semantics": "observed",
                      "joint": [[0, 1, 2]], "bounds": {"observed": [-10000, 10000],
                                                       "other": [-10000, 10000], "constant": [-10, 10]},
                      "step_thresholds": {"joint": [2, 10]}},
        })
        self.source = "synthetic"
        self.version = "fixture"
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def audit_and_fit(self, shards):
        return self.quality.audit_and_fit_shards(
            shards, source=self.source, version=self.version, scratch=self.scratch)

    def test_exact_global_percentiles_and_frame_membership(self):
        low = episode("low", 1, 23, placeholder=True, state_dtype=np.float64)
        low.action[0] = np.nan
        high = episode("high", 100, 181)
        high.state[-1, 0] = np.nan
        rejected = episode("rejected", -700, 26)
        rejected.action[:5, 0] = np.nan
        val = episode("val", 800, 29, "val")
        val.action[3, 1] = 1.25
        holdout = episode("holdout", -900, 24, "holdout")
        test = episode("test", 1000, 25, "test")
        shards = ([low, val], [], [rejected, holdout], [high, test])
        episodes = [row for shard in shards for row in shard]
        baseline = self.quality.audit(
            episodes, source=self.source, version=self.version, max_bad_fraction=0.05, minimum_clean_steps=17)
        expected = self.quality.fit(episodes, baseline, version=self.version)

        with patch("scripts.data.trajectory.action_quality._FIT_BLOCK_FRAMES", 37):
            report, stats = self.audit_and_fit(shard for shard in shards)

        self.assertEqual(report, {**baseline, "channels": {}})
        self.assertEqual(report["rejected_frames"], {"rejected": 26})
        self.assertEqual(report["bad_frames"]["episodes"], {
            "low": {"action_bad_frames": [0]},
            "val": {"action_bad_frames": [3]},
            "high": {"state_bad_frames": [180]},
        })
        self.assertEqual(stats["fit_episode_ids"], ["high", "low"])
        self.assertEqual(stats["excluded_non_train"], {"val": "val", "holdout": "holdout", "test": "test"})
        self.assertEqual(stats["frame_count"], 202)
        self.assertEqual({key: value for key, value in stats.items() if not key.endswith("_stats")},
                         {key: value for key, value in expected.items() if not key.endswith("_stats")})
        for kind in ("action", "state"):
            with self.subTest(kind=kind):
                first = getattr(low, kind)[1:]
                second = getattr(high, kind)[:-1]
                global_edges = np.percentile(np.concatenate((first, second)), [1, 99], axis=0)
                averaged_edges = (np.percentile(first, [1, 99], axis=0)
                                  + np.percentile(second, [1, 99], axis=0)) / 2
                self.assertFalse(np.allclose(global_edges, averaged_edges))
                actual, baseline_stats = stats[f"{kind}_stats"], expected[f"{kind}_stats"]
                np.testing.assert_array_equal([actual["p01"], actual["p99"]], global_edges)
                for key in ("mean", "std"):
                    np.testing.assert_allclose(actual[key], baseline_stats[key], rtol=1e-12, atol=1e-12)
                self.assertEqual({key: value for key, value in actual.items() if key not in ("mean", "std")},
                                 {key: value for key, value in baseline_stats.items() if key not in ("mean", "std")})
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_releases_input_arrays_from_consumed_shards(self):
        def shards():
            first = episode("first", 1, 20)
            first_action = ref(first.action)
            yield [first, episode("second", 2, 20)]
            del first
            yield [episode("third", 3, 20)]
            self.assertIsNone(first_action())

        _, stats = self.audit_and_fit(shards())
        self.assertEqual(stats["frame_count"], 60)

    def test_rejects_duplicate_identity_across_shards(self):
        with self.assertRaisesRegex(ValueError, "unique episode identities"):
            self.audit_and_fit(iter(([episode("same", 1, 20)], [episode("same", 2, 20, "val")])))
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_requires_accepted_training_episodes(self):
        rejected = episode("rejected", 2, 20)
        rejected.action[:] = np.nan
        with self.assertRaisesRegex(ValueError, "no accepted train episodes"):
            self.audit_and_fit(iter(([episode("val", 1, 20, "val")], [rejected])))
