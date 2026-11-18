"""Read immutable VQA LMDBs without locks, executable pickle globals or image caches."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import pickle
import pickletools

from PIL import Image, ImageOps

from juice.dataloader.common.profiling import data_phase, image_read_details


class PrimitiveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"LMDB pickle globals are forbidden: {module}.{name}")


def unpack(payload):
    if payload is None:
        raise ValueError("missing LMDB value")
    try:
        forbidden = {"GLOBAL", "STACK_GLOBAL", "REDUCE", "BUILD", "INST", "OBJ",
                     "NEWOBJ", "NEWOBJ_EX", "EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID"}
        if any(opcode.name in forbidden for opcode, _, _ in pickletools.genops(payload)):
            raise ValueError("executable pickle opcode")
        return PrimitiveUnpickler(io.BytesIO(payload)).load()
    except (pickle.UnpicklingError, EOFError, ValueError, TypeError) as error:
        raise ValueError("invalid or unsafe LMDB pickle") from error


@dataclass(frozen=True)
class LMDBImage:
    directory: Path
    keys: tuple[str, ...]

    def __str__(self):
        return f"{self.directory}::{','.join(self.keys)}"


class ImageReader:
    """Own LMDB environments in one process, for one loading iterator."""

    def __init__(self, max_open=16):
        if max_open is not None and max_open < 1:
            raise ValueError("max_open must be positive")
        self.max_open = max_open
        self.environments = OrderedDict()
        self.pid = os.getpid()

    def environment(self, directory):
        if os.getpid() != self.pid:
            raise RuntimeError("create an ImageReader inside each worker; never inherit open LMDB handles")
        directory = Path(directory)
        if directory not in self.environments:
            directory = directory.resolve()
        if directory not in self.environments:
            import lmdb

            if self.max_open is not None and len(self.environments) >= self.max_open:
                _, previous = self.environments.popitem(last=False)
                previous.close()
            with data_phase("lmdb_open"):
                self.environments[directory] = lmdb.open(
                    str(directory), readonly=True, lock=False, create=False, readahead=False,
                )
        self.environments.move_to_end(directory)
        return self.environments[directory]

    def get(self, directory, key):
        environment = self.environment(directory)
        with data_phase("lmdb_get"), environment.begin() as transaction:
            value = transaction.get(key.encode())
        if value is None:
            raise ValueError(f"missing LMDB key: {directory}::{key}")
        with data_phase("deserialize"):
            return unpack(value)

    def read(self, source):
        if not isinstance(source, LMDBImage):
            with Image.open(source) as image:
                return image.convert("RGB")
        if not source.keys:
            raise ValueError("LMDB image reference is empty")
        frames = []
        try:
            for key in source.keys:
                payload = self.get(source.directory, key)
                if not isinstance(payload, bytes):
                    raise ValueError(f"image payload must be encoded bytes: {source.directory}::{key}")
                with data_phase("image_decode"), Image.open(io.BytesIO(payload)) as image:
                    image_read_details(path=str(source.directory), key=key, encoded_bytes=len(payload),
                                       width=image.width, height=image.height, format=image.format)
                    frames.append(image.convert("RGB"))
            if len(frames) == 1:
                return frames.pop()
            columns = math.ceil(math.sqrt(len(frames)))
            rows = math.ceil(len(frames) / columns)
            cell_width = max(frame.width for frame in frames)
            cell_height = max(frame.height for frame in frames)
            canvas = Image.new("RGB", (columns * cell_width, rows * cell_height))
            for position, frame in enumerate(frames):
                with ImageOps.contain(frame, (cell_width, cell_height)) as resized:
                    offset = ((position % columns) * cell_width + (cell_width - resized.width) // 2,
                              (position // columns) * cell_height + (cell_height - resized.height) // 2)
                    canvas.paste(resized, offset)
            return canvas
        finally:
            for frame in frames:
                frame.close()

    def close(self):
        for environment in self.environments.values():
            environment.close()
        self.environments.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
