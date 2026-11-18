"""Bounded numeric/metadata deserialization for the heterogeneous HWM LMDBs."""

from collections import OrderedDict
import io
import pickle
import pickletools

import numpy as np

from juice.dataloader.common.profiling import data_phase
from juice.dataloader.trajectory.abc130k.dataset import ArrayUnpickler, ReadonlyStore


MAX_PAYLOAD = 32 * 1024 * 1024


def cpu_storage(payload):
    import torch

    if not isinstance(payload, bytes) or len(payload) > MAX_PAYLOAD:
        raise ValueError("oversized tensor storage")
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


class NumericUnpickler(ArrayUnpickler):
    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return cpu_storage
        if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2"):
            import torch

            return getattr(torch._utils, name)
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        return super().find_class(module, name)


def unpack_numeric(payload):
    if payload is None or len(payload) > MAX_PAYLOAD:
        raise ValueError("missing or oversized HWM payload")
    forbidden = {"EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX"}
    try:
        if any(opcode.name in forbidden for opcode, _, _ in pickletools.genops(payload)):
            raise ValueError("unsupported HWM pickle opcode")
        return NumericUnpickler(io.BytesIO(payload)).load()
    except (pickle.UnpicklingError, EOFError, TypeError, ValueError, RuntimeError) as error:
        raise ValueError("invalid or forbidden HWM payload") from error


class HWMStore(ReadonlyStore):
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
            value = unpack_numeric(payload)
        if not array:
            return value
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        value = np.asarray(value)
        if value.dtype.kind not in "buif" or value.nbytes > MAX_PAYLOAD:
            raise ValueError(f"expected bounded numeric data: {key}")
        return value

    def get_many(self, path, keys, *, array=False, transaction=None):
        if transaction is None:
            with self.transaction(path) as transaction:
                return self.get_many(path, keys, array=array, transaction=transaction)
        keys = tuple(keys)
        with transaction.cursor() as cursor, data_phase("trajectory_lmdb_get"):
            payloads = dict(cursor.getmulti(sorted({key.encode() for key in keys})))
        with data_phase("trajectory_deserialize"):
            values = [unpack_numeric(payloads[key.encode()]) for key in keys]
        if array:
            values = [np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value)
                      for value in values]
            if any(value.dtype.kind not in "buif" or value.nbytes > MAX_PAYLOAD for value in values):
                raise ValueError("expected bounded numeric data")
        return values

    def sequence(self, reference, suffix, shard_size, optional=False):
        from pathlib import Path

        pieces = []
        stride = shard_size or reference.length
        for start in range(0, reference.length, stride):
            prefix = f"{reference.uuid}/" + (f"{start // stride}/" if shard_size else "")
            values = self.get(Path(reference.path) / "meta", prefix + suffix, array=True, optional=optional)
            if values is None:
                if not pieces and start == 0:
                    return None
                raise ValueError(f"incomplete optional sequence: {suffix}")
            if values.ndim < 1 or len(values) != min(stride, reference.length - start):
                raise ValueError(f"sequence length disagrees with index: {suffix}, step={start}")
            if pieces and values.shape[1:] != pieces[0].shape[1:]:
                raise ValueError(f"sequence shape changes between shards: {suffix}")
            pieces.append(values)
        return np.concatenate(pieces)
