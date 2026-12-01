"""LIBERO-plus numeric ingress guards. Last modified: 2026-12-01."""

import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
from fractions import Fraction
from types import SimpleNamespace

import lmdb
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as parquet

from evaluation.simulation.benchmarks.libero.adapter import EEF8_SEMANTICS, eef8_to_osc
from juice.dataloader.trajectory.common.libero_v21 import observed_state_to_eef8, observed_next_targets
from juice.dataloader.trajectory.common.schema import make_adapter
from scripts.data.trajectory.convert_libero_v21 import convert_smoke


class LiberoV21Test(unittest.TestCase):
    def test_observed_pose_and_gripper(self):
        state = np.array([[1, 2, 3, 0, 0, 0, 0.02, -0.02]], dtype=np.float32)
        converted = observed_state_to_eef8(state)
        np.testing.assert_allclose(converted[0], [1, 2, 3, 1, 0, 0, 0, 0.5], atol=1e-6)

    def test_evaluation_contract_for_equivalent_observed_pose(self):
        from juice.dataloader.trajectory.common.libero_v21 import CONTRACT

        state = np.array([[.1, -.2, .3, 0, 0, np.pi / 2, .04, -.04]])
        action = observed_state_to_eef8(state)[0]
        observation = {'robot0_eef_pos': state[0, :3],
                       'robot0_eef_quat': np.array([0, 0, 2**-.5, 2**-.5])}
        self.assertEqual(CONTRACT, EEF8_SEMANTICS)
        np.testing.assert_allclose(eef8_to_osc(action, observation), [0, 0, 0, 0, 0, 0, -1], atol=1e-6)

    def test_invalid_observed_state_rejected(self):
        for value in (np.zeros((2, 7)), np.array([[float('nan')] * 8])):
            with self.assertRaises(ValueError):
                observed_state_to_eef8(value)

    def test_rotation_and_aperture_bounds(self):
        state = np.array([[0, 0, 0, 0, 0, np.pi, 0.1, -0.1],
                          [0, 0, 0, 0, 0, 0, -0.1, 0.1]])
        converted = observed_state_to_eef8(state)
        np.testing.assert_allclose(converted[:, -1], [1, 0])
        np.testing.assert_allclose(np.abs(converted[0, 3:7]), [0, 0, 0, 1], atol=1e-6)

    def test_quaternion_continuity_and_next_observed_target(self):
        state = np.array([[0, 0, 0, 0, 0, np.pi - .01, .04, -.04],
                          [1, 0, 0, 0, 0, np.pi + .01, 0, 0],
                          [2, 0, 0, 0, 0, np.pi + .02, .04, -.04]])
        observed = observed_state_to_eef8(state)
        self.assertTrue(np.all(np.sum(observed[:-1, 3:7] * observed[1:, 3:7], axis=1) > 0))
        np.testing.assert_allclose(observed[:, -1], [1, 0, 1])
        target = observed_next_targets(observed)
        np.testing.assert_array_equal(target[:-1], observed[1:])
        np.testing.assert_array_equal(target[-1], observed[-1])

    def test_lmdb_reader_destination_alignment_and_views(self):
        state = observed_state_to_eef8(np.array([
            [0, 0, 0, 0, 0, 0, .04, -.04],
            [1, 0, 0, 0, 0, 0, 0, 0],
            [2, 0, 0, 0, 0, 0, .04, -.04]]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def write(component, entries):
                env = lmdb.open(str(root / component), map_size=1 << 20)
                with env.begin(write=True) as tx:
                    for key, value in entries.items():
                        tx.put(key.encode(), pickle.dumps(value, protocol=4))
                env.close()
            write('index', {'0': {'uuid': 'e0', 'task_name': 'pick', 'num_steps': 3}})
            write('meta', {'e0/meta_data': {'num_steps': 3}, 'e0/camera_names': ['front', 'wrist'],
                           'e0/camera_mapping': {'top': 'front', 'wrist': 'wrist'},
                           'e0/instructions': 'pick', 'e0/observation/eef8': state,
                           'e0/action/observed_next_eef8': observed_next_targets(state)})
            image = Image.new('RGB', (2, 2), (23, 45, 67))
            image.putpixel((0, 1), (101, 102, 103))
            buf = io.BytesIO()
            image.save(buf, format='PNG')
            write('image', {f'e0/{camera}/{i}': buf.getvalue()
                            for camera in ('front', 'wrist') for i in range(3)})
            source = {'name': 'libero_plus', 'split': 'train', 'paths': [str(root)],
                      'max_episodes': 1, 'options': {'family': 'libero_plus'}}
            adapter = make_adapter('libero_plus_observed_lmdb')
            try:
                ref, = adapter.discover(source)
                episode = adapter.read_episode(ref)
                self.assertFalse(episode.action_valid[0].any())
                np.testing.assert_array_equal(episode.action_targets[1:], state[1:])
                window = adapter.read_window(ref, [1, 2, -1])
                np.testing.assert_array_equal(window.action_targets[:2], state[1:])
                self.assertFalse(window.action_valid[-1].any())
                read_state, mask = adapter.read_state(ref, 1)
                np.testing.assert_array_equal(read_state, state[1])
                self.assertTrue(mask.all())
                for camera in ('top', 'wrist'):
                    with adapter.read_image(ref, 1, camera) as loaded:
                        self.assertEqual(loaded.getpixel((0, 0)), (23, 45, 67))
                        self.assertEqual(loaded.getpixel((0, 1)), (101, 102, 103))
            finally:
                adapter.close()

    def test_converter_to_reader_with_fake_video_decoder(self):
        class FakeContainer:
            streams = SimpleNamespace(video=[SimpleNamespace(average_rate=20, start_time=0,
                                                             time_base=Fraction(1, 20))])
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def decode(self, stream):
                for i in range(3):
                    yield SimpleNamespace(pts=i, to_image=lambda: Image.new('RGB', (2, 2), (7, 8, 9)))

        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            source = home / 'source'
            (source / 'meta').mkdir(parents=True)
            (source / 'data').mkdir()
            scratch = home / 'uflow-scratch/dev-tmp'
            scratch.mkdir(parents=True)
            info = {'codebase_version': 'v2.1', 'fps': 20, 'chunks_size': 1000,
                    'data_path': 'data/episode_{episode_index:06d}.parquet',
                    'video_path': 'videos/{video_key}/episode_{episode_index:06d}.mp4'}
            (source / 'meta/info.json').write_text(json.dumps(info))
            (source / 'meta/episodes.jsonl').write_text(json.dumps(
                {'episode_index': 0, 'length': 3, 'tasks': ['pick']}) + '\n')
            (source / 'meta/tasks.jsonl').write_text(json.dumps({'task_index': 4, 'task': 'pick'}) + '\n')
            state = [[float(i), 0, 0, 0, 0, 0, .04, -.04] for i in range(3)]
            table = pa.table({'observation.state': state, 'action': [[0.] * 7] * 3,
                              'frame_index': [0, 1, 2], 'episode_index': [0, 0, 0],
                              'timestamp': [0., .05, .1], 'task_index': [4, 4, 4]})
            parquet.write_table(table, source / 'data/episode_000000.parquet')
            with patch('pathlib.Path.home', return_value=home), patch.dict(
                    'sys.modules', {'av': SimpleNamespace(open=lambda path: FakeContainer())}):
                result = convert_smoke(source, scratch / 'pack', [0])
            self.assertEqual(result['lengths'], [3])
            adapter = make_adapter('libero_plus_observed_lmdb')
            try:
                ref, = adapter.discover({'name': 'libero_plus', 'split': 'train',
                                         'paths': [str(scratch / 'pack')], 'max_episodes': 1,
                                         'options': {'family': 'libero_plus'}})
                episode = adapter.read_episode(ref)
                np.testing.assert_array_equal(episode.action_targets[1:, 0], [1, 2])
                with adapter.read_image(ref, 2, 'wrist') as image:
                    self.assertEqual(image.getpixel((0, 0)), (7, 8, 9))
            finally:
                adapter.close()


if __name__ == '__main__':
    unittest.main()
