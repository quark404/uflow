"""ABC LMDB adapter, independent of HWM imports, CUDA and model encoders."""

from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import io
from importlib import import_module
import os
from pathlib import Path
import pickle
import pickletools
from threading import RLock

import numpy as np
from PIL import Image

from juice.dataloader.common.lmdb_reader import unpack
from juice.dataloader.common.profiling import data_phase, image_read_details
from juice.dataloader.trajectory.common.schema import Episode, EpisodeRef, EpisodeWindow, register_adapter, validate_action_steps
from juice.dataloader.trajectory.abc130k.annotations import annotation_config, attach_annotations


class ArrayUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in ("_reconstruct", "scalar"):
            return self.numpy_global("multiarray", name)
        if module in ("numpy.core.numeric", "numpy._core.numeric") and name == "_frombuffer":
            return self.numpy_global("numeric", name)
        raise pickle.UnpicklingError(f"forbidden trajectory pickle global: {module}.{name}")

    @staticmethod
    def numpy_global(module, name):
        try:
            namespace = import_module(f"numpy._core.{module}")
        except ImportError:
            namespace = import_module(f"numpy.core.{module}")
        return getattr(namespace, name)


def unpack_array(payload):
    if payload is None or len(payload) > 32 * 1024 * 1024:
        raise ValueError("missing or oversized trajectory array")
    forbidden = {"EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX"}
    try:
        if any(opcode.name in forbidden for opcode, _, _ in pickletools.genops(payload)):
            raise ValueError("unsupported trajectory pickle opcode")
        value = ArrayUnpickler(io.BytesIO(payload)).load()
    except (pickle.UnpicklingError, EOFError, TypeError, ValueError) as error:
        raise ValueError("invalid or forbidden trajectory array pickle") from error
    if isinstance(value, bytes):
        return value
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "buif" or value.nbytes > 32 * 1024 * 1024:
        raise ValueError("only bounded numeric arrays or encoded image bytes are supported")
    return value


_shared_environment_lock = RLock()
_shared_environments = {}


def _reset_shared_environments():
    global _shared_environment_lock, _shared_environments
    for environment, _ in _shared_environments.values():
        environment.close()
    _shared_environment_lock = RLock()
    _shared_environments = {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_shared_environments)


def acquire_environment(path, readahead):
    import lmdb

    with _shared_environment_lock:
        entry = _shared_environments.get(path)
        if entry is None:
            environment = lmdb.open(path, readonly=True, lock=False, create=False, readahead=readahead)
            entry = [environment, 0]
            _shared_environments[path] = entry
        entry[1] += 1
        return entry[0]


def release_environment(path, environment):
    with _shared_environment_lock:
        entry = _shared_environments[path]
        if entry[0] is not environment:
            raise RuntimeError("shared trajectory LMDB environment mismatch")
        entry[1] -= 1
        if entry[1] == 0:
            del _shared_environments[path]
            environment.close()


class ReadonlyStore:
    def __init__(self, max_open=4, max_mapped_bytes=16 * 1024**3):
        self.environments = OrderedDict()
        self.max_open = max_open
        self.max_mapped_bytes = max_mapped_bytes
        self.mapped_bytes = 0
        self.map_sizes = {}
        self.pid = os.getpid()
        self.lock = RLock()
        self.active = {}
        self.readahead = False

    def set_readahead(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("trajectory readahead must be boolean")
        with self.lock:
            if self.readahead != enabled:
                self.close()
                self.readahead = enabled

    def environment(self, path):
        with self.lock:
            return self._environment(path)

    def _environment(self, path):
        if self.pid != os.getpid():
            raise RuntimeError("trajectory LMDB handles must be created inside the current worker")
        if str(path) in self.environments:
            self.environments.move_to_end(str(path))
            return self.environments[str(path)]
        path = str(Path(path).resolve())
        if path not in self.environments:
            self._trim(self.max_open - 1)
            with data_phase("trajectory_lmdb_open"):
                environment = acquire_environment(path, self.readahead and Path(path).name == "meta")
            self.environments[path] = environment
            self.map_sizes[environment] = mapped_size = environment.info()["map_size"]
            self.mapped_bytes += mapped_size
        self.environments.move_to_end(path)
        return self.environments[path]

    def _trim(self, limit):
        if len(self.environments) <= limit and self.mapped_bytes <= self.max_mapped_bytes:
            return
        for key, environment in list(self.environments.items()):
            if len(self.environments) <= limit and self.mapped_bytes <= self.max_mapped_bytes:
                break
            if not self.active.get(environment):
                self._release(key, environment)

    def _release(self, key, environment):
        self.environments.pop(key)
        self.mapped_bytes -= self.map_sizes.pop(environment)
        release_environment(key, environment)

    @contextmanager
    def transaction(self, path):
        with data_phase("trajectory_lmdb_environment"), self.lock:
            environment = self.environment(path)
            self.active[environment] = self.active.get(environment, 0) + 1
        try:
            with environment.begin() as transaction:
                yield transaction
        finally:
            with self.lock:
                self.active[environment] -= 1
                if not self.active[environment]:
                    del self.active[environment]
                    if self.map_sizes[environment] > self.max_mapped_bytes:
                        self._release(environment.path(), environment)
                self._trim(self.max_open)

    def get(self, path, key, array=False, optional=False, transaction=None):
        if transaction is None:
            with self.transaction(path) as transaction:
                return self.get(path, key, array=array, optional=optional, transaction=transaction)
        with data_phase("trajectory_lmdb_get"):
            payload = transaction.get(key.encode())
        if payload is None:
            if optional:
                return None
            raise ValueError(f"missing trajectory key: {path}::{key}")
        with data_phase("trajectory_deserialize"):
            return unpack_array(payload) if array else unpack(payload)

    def get_many(self, path, keys, *, array=False, transaction=None):
        if transaction is None:
            with self.transaction(path) as transaction:
                return self.get_many(path, keys, array=array, transaction=transaction)
        keys = list(keys)
        result = []
        with transaction.cursor() as cursor:
            for start in range(0, len(keys), 128):
                batch = [key.encode() for key in keys[start:start + 128]]
                with data_phase("trajectory_lmdb_get"):
                    payloads = dict(cursor.getmulti(sorted(batch)))
                for key in batch:
                    if key not in payloads:
                        raise ValueError(f"missing trajectory key: {path}::{key.decode()}")
                    payload = payloads[key]
                    with data_phase("trajectory_deserialize"):
                        result.append(unpack_array(payload) if array else unpack(payload))
        return result

    def close(self):
        with self.lock:
            if self.active:
                raise RuntimeError("cannot close trajectory LMDB while transactions are active")
            for path, environment in self.environments.items():
                if self.pid == os.getpid():
                    release_environment(path, environment)
            self.environments.clear()
            self.map_sizes.clear()
            self.mapped_bytes = 0


class ABC130KAdapter:
    def __init__(self):
        self.store = ReadonlyStore()
        self.annotations = None

    def configure(self, source):
        self.annotations = annotation_config(source)

    def read_timestamps(self, reference, shard_size, *, transaction=None):
        stride = shard_size or reference.length
        pieces = []
        starts = range(0, reference.length, stride)
        keys = [f"{reference.uuid}/" + (f"{start // stride}/" if shard_size else "") + "timestamp" for start in starts]
        arrays = self.store.get_many(Path(reference.path) / "meta", keys, array=True, transaction=transaction)
        for start, values in zip(starts, arrays):
            if not isinstance(values, np.ndarray) or values.shape != (min(stride, reference.length - start),):
                raise ValueError("ABC timestamp shard has wrong shape")
            pieces.append(values)
        return np.concatenate(pieces)

    def discover(self, source):
        limit = source.get("max_episodes", 1)
        if type(limit) is not int or limit < 1:
            raise ValueError("max_episodes must be an explicit positive bound")
        paths = source.get("paths", [])
        if not paths or len(paths) != len(set(paths)):
            raise ValueError("provide distinct explicit LMDB pack paths, not a recursive glob")
        wanted = source.get("episode_ids", [])
        if not isinstance(wanted, list) or len(wanted) != len(set(wanted)) or len(wanted) > limit:
            raise ValueError("episode_ids must be distinct and fit max_episodes")
        wanted = set(wanted)
        references = []
        seen = set()
        for path in paths:
            path = Path(path)
            if not path.is_absolute() or any(character in str(path) for character in "*?["):
                raise ValueError("ABC pack paths must be explicit and absolute")
            parts = path.parts + path.resolve().parts
            if source["split"] == "train" and ("val" in parts or "test" in parts):
                raise ValueError("validation/test ABC paths cannot be declared as training data")
            with self.store.environment(path / "index").begin() as transaction:
                for key, payload in transaction.cursor():
                    if key == b"__len__":
                        continue
                    record = unpack(payload)
                    identity = record.get("uuid")
                    if wanted and identity not in wanted:
                        continue
                    if record.get("error", False):
                        continue
                    length = record.get("num_steps")
                    if not isinstance(identity, str) or not identity or type(length) is not int or length < 2:
                        raise ValueError("malformed ABC episode index")
                    if identity in seen:
                        raise ValueError(f"duplicate ABC episode in selected packs: {identity}")
                    seen.add(identity)
                    if len(references) < limit:
                        references.append(EpisodeRef(source["name"], source["split"], str(path.resolve()),
                            key.decode(), identity, record.get("task_name", record.get("task", "")), length))
        if wanted - {reference.uuid for reference in references}:
            raise ValueError(f"requested episodes missing or invalid: {sorted(wanted - seen)}")
        if not references:
            raise ValueError("selected ABC packs contain no eligible episodes")
        return references

    def read_metadata(self, reference, *, transaction=None):
        meta = Path(reference.path) / "meta"
        prefix = reference.uuid
        get = lambda key, **kwargs: self.store.get(meta, f"{prefix}/{key}", transaction=transaction, **kwargs)
        info = get("meta_data")
        if not isinstance(info, dict) or info.get("num_steps", reference.length) != reference.length:
            raise ValueError("ABC metadata and index episode lengths disagree")
        cameras = tuple(get("camera_names"))
        if not cameras or any(not isinstance(camera, str) or not camera for camera in cameras) or len(set(cameras)) != len(cameras):
            raise ValueError("ABC cameras must be distinct nonempty names")
        instruction = get("instructions", optional=True)
        if isinstance(instruction, list):
            instruction = next((text for text in instruction if isinstance(text, str) and text.strip()), None)
        instruction = instruction or info.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("ABC episode has no usable instruction")
        shard_size = get("num_steps_per_shard", optional=True)
        if shard_size is not None and (type(shard_size) is not int or shard_size < 1):
            raise ValueError("invalid ABC temporal shard size")
        metadata = {key: info.get(key) for key in
                    ("source", "alignment", "num_steps_raw", "static_filter", "has_depth")}
        metadata.update(temporal_unit="retained_observation_step", num_steps_per_shard=shard_size,
                        gripper_semantics="master intent at destination step; arm joints are observed positions",
                        goal_kind="episode_end_not_verified_success")
        return {"instruction": instruction, "cameras": cameras, "metadata": metadata}

    def read_episode(self, reference):
        with self.store.transaction(Path(reference.path) / "meta") as transaction:
            return self._read_episode(reference, transaction)

    def read_window(self, reference, action_steps, *, context=None):
        steps = validate_action_steps(action_steps, reference.length)
        if context is not None:
            if context["reference"] != reference:
                raise ValueError("prepared context belongs to a different episode")
        meta = Path(reference.path) / "meta"
        transaction_scope = self.store.transaction(meta) if context is None or (steps >= 0).any() else nullcontext(None)
        with transaction_scope as transaction:
            header = self.read_metadata(reference, transaction=transaction) if context is None else deepcopy(context)
            shard_size = header["metadata"]["num_steps_per_shard"]
            stride = shard_size or reference.length
            present = steps >= 0
            shards = np.unique(steps[present] // stride)
            arrays = {}
            for kind in ("joint_positions", "master_joint_positions"):
                selected = np.zeros((len(steps), 14), dtype=np.float32)
                keys = [f"{reference.uuid}/" + (f"{shard}/" if shard_size else "")
                        + f"observation/robot_state/{kind}" for shard in shards]
                values_by_shard = self.store.get_many(meta, keys, array=True, transaction=transaction) if keys else []
                for shard, values in zip(shards, values_by_shard):
                    start = int(shard) * stride
                    expected = min(stride, reference.length - start)
                    if not isinstance(values, np.ndarray) or values.shape != (expected, 14):
                        raise ValueError(f"ABC {kind} shard has wrong shape at step {start}")
                    positions = present & (steps // stride == shard)
                    selected[positions] = values[steps[positions] - start]
                arrays[kind] = selected
            actions = arrays["joint_positions"]
            actions[:, [6, 13]] = arrays["master_joint_positions"][:, [6, 13]]
            valid = np.isfinite(actions) & present[:, None]
            actions[~valid] = 0
            fields = tuple(f"{arm}_{field}" for arm in ("left", "right")
                           for field in [*(f"joint_{number}" for number in range(1, 7)), "gripper"])
            window = EpisodeWindow(reference, header["instruction"], header["cameras"], actions, valid,
                                   fields, "absolute_observed_joint_target_with_master_gripper", header["metadata"])
            if context is None:
                attach_annotations(window, self.annotations,
                                   lambda: self.read_timestamps(reference, shard_size, transaction=transaction))
            else:
                window.language_segments = header["language_segments"]
            return window

    def _read_episode(self, reference, transaction):
        header = self.read_metadata(reference, transaction=transaction)
        meta = Path(reference.path) / "meta"
        shard_size = header["metadata"]["num_steps_per_shard"]
        stride = shard_size or reference.length
        pieces = {kind: [] for kind in ("joint_positions", "master_joint_positions")}
        requests = [(start, kind) for start in range(0, reference.length, stride) for kind in pieces]
        keys = [f"{reference.uuid}/" + (f"{start // stride}/" if shard_size else "")
                + f"observation/robot_state/{kind}" for start, kind in requests]
        values_by_shard = self.store.get_many(meta, keys, array=True, transaction=transaction)
        for (start, kind), values in zip(requests, values_by_shard):
            expected = min(stride, reference.length - start)
            if not isinstance(values, np.ndarray) or values.shape != (expected, 14):
                raise ValueError(f"ABC {kind} shard has wrong shape at step {start}")
            pieces[kind].append(values.astype(np.float32, copy=False))
        arrays = {kind: np.concatenate(values) for kind, values in pieces.items()}
        actions = arrays["joint_positions"].copy()
        actions[:, [6, 13]] = arrays["master_joint_positions"][:, [6, 13]]
        valid = np.isfinite(actions)
        fields = tuple(f"{arm}_{field}" for arm in ("left", "right")
                       for field in [*(f"joint_{number}" for number in range(1, 7)), "gripper"])
        episode = Episode(reference, header["instruction"], header["cameras"], actions, valid,
                          np.ones((reference.length, len(header["cameras"])), dtype=bool), fields,
                          "absolute_observed_joint_target_with_master_gripper", header["metadata"])
        attach_annotations(episode, self.annotations, lambda: self.read_timestamps(reference, shard_size, transaction=transaction))
        episode.validate()
        return episode

    def read_image(self, reference, step, camera):
        if not 0 <= step < reference.length:
            raise IndexError("image step outside episode")
        payload = self.store.get(Path(reference.path) / "image", f"{reference.uuid}/{camera}/{step}", array=True)
        return self.decode_image(payload, reference, step, camera)

    def read_images(self, reference, steps, camera):
        steps = tuple(steps)
        if not steps or any(not 0 <= step < reference.length for step in steps):
            raise IndexError("image step outside episode")
        payloads = self.store.get_many(
            Path(reference.path) / "image", [f"{reference.uuid}/{camera}/{step}" for step in steps], array=True)
        images = []
        try:
            for step, payload in zip(steps, payloads):
                images.append(self.decode_image(payload, reference, step, camera))
        except BaseException:
            for image in images:
                image.close()
            raise
        return images

    def decode_image(self, payload, reference, step, camera):
        if isinstance(payload, np.ndarray):
            if payload.dtype != np.uint8 or payload.ndim != 1:
                raise ValueError("ABC image must contain encoded bytes, not an ambiguous raw color array")
            payload = payload.tobytes()
        with data_phase("trajectory_image_decode"), Image.open(io.BytesIO(payload)) as image:
            image_read_details(path=str(Path(reference.path) / "image"), episode_id=reference.uuid,
                               frame=step, camera=camera, encoded_bytes=len(payload),
                               width=image.width, height=image.height, format=image.format)
            image.load()
            return image.convert("RGB")

    def close(self):
        self.store.close()


register_adapter("abc130k_lmdb", ABC130KAdapter)
