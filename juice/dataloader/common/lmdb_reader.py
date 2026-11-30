"""Read immutable VQA LMDBs without locks, executable pickle globals or image caches."""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
import pickle
import pickletools

from PIL import Image, ImageOps

from juice.dataloader.common.lmdb_cache import LMDBCache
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


class ImageReader(LMDBCache):
    """Own LMDB environments in one process, for one loading iterator."""

    def get(self, directory, key):
        with self.transaction(directory) as transaction, data_phase("lmdb_get"):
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

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
