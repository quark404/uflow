"""Read the Clean2500 LeRobot v2.1 Parquet and 50 FPS MP4 streams in place."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from juice.dataloader.trajectory.common.hwm import joint_fields
from juice.dataloader.trajectory.common.representation import HWMRepresentationAdapter
from juice.dataloader.trajectory.common.schema import Episode, EpisodeRef, EpisodeWindow, register_adapter
from juice.dataloader.trajectory.source_bundle import RAW_CLEAN_ADAPTER, RAW_CLEAN_REPRESENTATION


CAMERA_STREAMS = {
    "top": ("head_camera", "cam_high"),
    "left_wrist": ("left_camera", "cam_left_wrist"),
    "right_wrist": ("right_camera", "cam_right_wrist"),
}
FPS = 50


def source_paths(root, episode, stream="cam_high"):
    index = episode["episode_index"]
    chunk = index // 1000
    name = f"episode_{index:06d}"
    return (root / f"data/chunk-{chunk:03d}/{name}.parquet",
            root / f"videos/chunk-{chunk:03d}/observation.images.{stream}/{name}.mp4")


def validate_alignment(table, episode, parquet_path, video_path=None):
    length = episode["length"]
    original = episode["source_episode_index"]
    if (parquet_path.resolve().name != f"episode_{original:06d}.parquet"
            or (video_path is not None and video_path.resolve().name != f"episode_{original:06d}.mp4")
            or not np.array_equal(table["frame_index"].to_numpy(), np.arange(length))
            or set(table["episode_index"].to_pylist()) != {original}
            or not np.allclose(table["timestamp"].to_numpy(), np.arange(length) / FPS, atol=1e-5)):
        raise ValueError(f"Parquet/video alignment mismatch: {parquet_path}")


@dataclass(frozen=True)
class RawEpisodeRef(EpisodeRef):
    header: str


def open_video(path, length):
    try:
        import av
    except ImportError as error:
        raise RuntimeError("Clean2500 raw video requires the robotwin-raw extra (PyAV)") from error
    try:
        container = av.open(str(path))
    except av.error.FFmpegError as error:
        raise ValueError(f"unreadable Clean2500 video: {path}") from error
    try:
        stream, = container.streams.video
        interval = 1 / (FPS * stream.time_base)
        if (stream.frames != length or stream.average_rate != FPS or interval.denominator != 1
                or stream.start_time is None):
            raise ValueError(f"video frame count or timebase disagrees with Clean2500: {path}")
        stream.codec_context.thread_count = 1
        return container, stream, int(interval)
    except BaseException:
        container.close()
        raise


class RobotwinCleanRawAdapter:
    def configure(self, source):
        self.root = Path(source["splits"]["train"])
        self.pid = os.getpid()
        self.video_executor = None
        self.videos = {camera: OrderedDict() for camera in CAMERA_STREAMS}
        self._episode = lru_cache(maxsize=8)(self._read_episode)
        self._header = lru_cache(maxsize=32)(self._read_header)

    @staticmethod
    def _read_header(reference):
        header = json.loads(reference.header)
        return {**header, "cameras": tuple(header["cameras"])}

    def read_metadata(self, reference):
        return self._header(reference)

    def _read_episode(self, reference):
        import pyarrow.parquet as parquet

        header = self.read_metadata(reference)
        path = Path(reference.path)
        table = parquet.read_table(path, columns=["action", "observation.state", "frame_index",
                                                  "episode_index", "timestamp"], use_threads=False)
        validate_alignment(table, header["raw_episode"], path)
        values = []
        for name in ("action", "observation.state"):
            column = table[name].combine_chunks()
            if hasattr(column, "flatten"):
                value = column.flatten().to_numpy().astype(np.float32, copy=False)
            else:
                value = np.asarray(column.to_pylist(), dtype=np.float32)
            if value.size != reference.length * 14 or not np.isfinite(value).all():
                raise ValueError(f"{name}: invalid Clean2500 joint array in {path}")
            values.append(value.reshape(reference.length, 14))
        action, state = values
        destination = np.zeros_like(action)
        destination[1:] = action[:-1]
        valid = np.ones_like(destination, dtype=bool)
        valid[0] = False
        fields, grippers = joint_fields(14, "robotwin")
        metadata = {**header["metadata"], "gripper_indices": list(grippers), "raw_action_width": 14,
                    "action_units": ["native_gripper_coordinate" if col in grippers else "radian"
                                     for col in range(14)],
                    "coordinate_frame": "source_native", "action_alignment": "command_t_minus_1_to_observation_t",
                    "media_validation": "decode_on_access_not_all_frames_verified"}
        return Episode(reference, header["instruction"], header["cameras"], destination, valid,
                       np.ones((reference.length, len(header["cameras"])), dtype=bool), fields,
                       "lerobot_action_from_previous_observation", metadata,
                       observations={"observation/robot_state/observed_joint_positions": state})

    def read_episode(self, reference):
        return self._episode(reference)

    def read_image(self, reference, step, camera):
        header = self.read_metadata(reference)
        if camera not in header["cameras"] or not 0 <= step < reference.length:
            raise ValueError(f"{reference.uuid}: invalid camera or frame: {camera}, {step}")
        _, path = source_paths(self.root, header["raw_episode"], header["metadata"]["camera_mapping"][camera])
        cache = self.videos[camera]
        if path not in cache:
            cache[path] = open_video(path, reference.length)
            if len(cache) > 8:
                cache.popitem(last=False)[1][0].close()
        cache.move_to_end(path)
        container, stream, interval = cache[path]
        expected = stream.start_time + step * interval
        import av

        try:
            container.seek(expected, stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                if frame.pts == expected:
                    return Image.fromarray(frame.to_ndarray(format="rgb24"))
                if frame.pts is None or frame.pts > expected:
                    break
        except av.error.FFmpegError as error:
            raise ValueError(f"{reference.uuid}: unreadable video frame {step} in {camera}") from error
        raise ValueError(f"{reference.uuid}: missing video frame {step} in {camera}")

    def read_views(self, reference, step, cameras):
        if self.video_executor is None:
            self.video_executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="robotwin-video")
        futures = {camera: self.video_executor.submit(self.read_image, reference, step, camera) for camera in cameras}
        with ExitStack() as stack:
            views, failure = {}, None
            for camera, future in futures.items():
                try:
                    views[camera] = stack.enter_context(future.result())
                except Exception as error:
                    if failure is None:
                        failure = error
            if failure is not None:
                raise failure
            stack.pop_all()
            return views

    def close(self):
        if self.video_executor is not None and self.pid == os.getpid():
            self.video_executor.shutdown(wait=True, cancel_futures=True)
        for cache in self.videos.values():
            for container, _, _ in cache.values():
                container.close()
        self.videos.clear()
        self._episode.cache_clear()
        self._header.cache_clear()


class RobotwinCleanRawRepresentation(HWMRepresentationAdapter, RobotwinCleanRawAdapter):
    def configure(self, source):
        super().configure(source)
        RobotwinCleanRawAdapter.configure(self, source)

    read_metadata = RobotwinCleanRawAdapter.read_metadata

    def read_episode(self, reference):
        episode = self._convert_action(self._read_episode(reference))
        observed = episode.observations[self._observed_keys()[0]]
        episode.observations["robot/state"], episode.observations["robot/state_valid"] = self._represent_joints(
            observed, np.isfinite(observed), self.representation_config["state"])
        episode.validate()
        return episode

    def read_window(self, reference, action_steps, *, anchor=None):
        return self._convert_action(EpisodeWindow.from_episode(self._episode(reference), action_steps))

    def read_state(self, reference, anchor):
        if type(anchor) is not int or not 0 <= anchor < reference.length:
            raise ValueError("state must be read at a valid observation anchor")
        observed = self._episode(reference).observations[self._observed_keys()[0]][anchor:anchor + 1]
        state, valid = self._represent_joints(observed, np.isfinite(observed), self.representation_config["state"])
        return state[0], valid[0]

    read_image = RobotwinCleanRawAdapter.read_image

    def close(self):
        RobotwinCleanRawAdapter.close(self)
        super().close()


register_adapter(RAW_CLEAN_ADAPTER, RobotwinCleanRawAdapter)
register_adapter(RAW_CLEAN_REPRESENTATION, RobotwinCleanRawRepresentation)
