"""LIBERO-plus observed-next-state proxy; not a native controller command.

This numeric mapping does not publish a dataset or fit normalization.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def observed_state_to_eef8(state):
    """Map source xyz/rotvec/finger positions to xyz/qwxyz/unit aperture."""
    state = np.asarray(state, dtype=np.float64)
    if state.ndim != 2 or state.shape[1] != 8 or not np.isfinite(state).all():
        raise ValueError("LIBERO-plus observed state must be finite [T,8]")
    quat = Rotation.from_rotvec(state[:, 3:6]).as_quat()[:, [3, 0, 1, 2]]
    if len(quat) and quat[0, 0] < 0:
        quat[0] *= -1
    for i in range(1, len(quat)):
        if np.dot(quat[i - 1], quat[i]) < 0:
            quat[i] *= -1
    openness = np.clip((state[:, 6:7] - state[:, 7:8]) / 0.08, 0, 1)
    return np.concatenate((state[:, :3], quat, openness), axis=1).astype(np.float32)


def observed_next_targets(observed):
    """Source row t targets observed row t+1; repeat the final observation."""
    observed = np.asarray(observed)
    if observed.ndim != 2 or observed.shape[1] != 8 or not len(observed) or not np.isfinite(observed).all():
        raise ValueError("observed EEF8 must be finite and nonempty [T,8]")
    return np.concatenate((observed[1:], observed[-1:]), axis=0)

from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter, PRIMARY_CAMERAS
from juice.dataloader.trajectory.common.schema import Episode, register_adapter
from juice.dataloader.trajectory.common.conversion import tcp_fields

CONTRACT = 'libero_eef8_abs_qcont_world_observed_eef_unit_aperture_v1'


class LiberoPlusObservedAdapter(HWMTrajectoryAdapter):
    """Read raw EEF8 observed proxy packs; no normalization is applied."""

    primary_cameras = {**PRIMARY_CAMERAS, 'libero_plus': ('front',)}

    def configure(self, source):
        super().configure(source)
        if self.family != 'libero_plus' or self.action_conversion is not None:
            raise ValueError('LIBERO-plus observed adapter requires its own unconverted family')

    def read_episode(self, reference):
        header = self.read_metadata(reference)
        shard = header['metadata']['num_steps_per_shard']
        state = self.store.sequence(reference, 'observation/eef8', shard)
        source_target = self.store.sequence(reference, 'action/observed_next_eef8', shard)
        if state.shape != (reference.length, 8) or source_target.shape != state.shape:
            raise ValueError('LIBERO-plus EEF8 sequence shape mismatch')
        if not np.allclose(source_target, observed_next_targets(state), atol=1e-6):
            raise ValueError('LIBERO-plus observed target and state timing disagree')
        actions = np.zeros_like(source_target, dtype=np.float32)
        actions[1:] = source_target[:-1]
        valid = np.isfinite(actions)
        valid[0] = False
        metadata = {**header['metadata'], 'action_alignment': 'proxy_source_t_to_destination_t_plus_1',
                    'coordinate_frame': 'source_observed_world_unverified',
                    'gripper_indices': [7], 'raw_action_width': 8,
                    'action_units': ['meter'] * 3 + ['unit_quaternion'] * 4 + ['unit_aperture'],
                    'action_provenance': 'next_observed_state_not_native_controller_command'}
        episode = Episode(reference, header['instruction'], header['cameras'], actions, valid,
                          np.ones((reference.length, len(header['cameras'])), dtype=bool),
                          tcp_fields(1, 'eef8'), CONTRACT, metadata,
                          observations={'observation/eef8': state},
                          camera=header.get('camera'), extras=header.get('extras', {}))
        episode.validate()
        return episode

    def read_state(self, reference, anchor):
        if type(anchor) is not int or not 0 <= anchor < reference.length:
            raise ValueError('invalid state anchor')
        state = self.read_episode(reference).observations['observation/eef8'][anchor]
        return state, np.isfinite(state)


register_adapter('libero_plus_observed_lmdb', LiberoPlusObservedAdapter)
