"""Stream JSON arrays and JSONL without loading or caching the source file."""

from __future__ import annotations

import json
from pathlib import Path


def iter_json_array(path: str | Path, chunk_size: int = 1 << 20):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    decoder = json.JSONDecoder()
    with Path(path).open(encoding="utf-8-sig") as source:
        buffer = ""
        offset = 0
        exhausted = False

        def refill():
            nonlocal buffer, offset, exhausted
            chunk = source.read(chunk_size)
            buffer = buffer[offset:] + chunk
            offset = 0
            exhausted = not chunk

        def next_character():
            nonlocal offset
            while True:
                while offset < len(buffer) and buffer[offset].isspace():
                    offset += 1
                if offset < len(buffer):
                    return buffer[offset]
                if exhausted:
                    return ""
                refill()

        if next_character() != "[":
            raise ValueError(f"{path}: expected a JSON array")
        offset += 1
        if next_character() != "]":
            while True:
                while True:
                    try:
                        row, end = decoder.raw_decode(buffer, offset)
                        break
                    except json.JSONDecodeError as error:
                        if exhausted:
                            raise ValueError(f"{path}: invalid or incomplete JSON") from error
                        refill()
                if not isinstance(row, dict):
                    raise ValueError(f"{path}: each annotation must be an object")
                offset = end
                yield row
                separator = next_character()
                if separator == "]":
                    break
                if separator != ",":
                    raise ValueError(f"{path}: expected ',' or ']' after an annotation")
                offset += 1
                if next_character() in ("", "]"):
                    raise ValueError(f"{path}: missing annotation after ','")
        offset += 1
        if next_character():
            raise ValueError(f"{path}: unexpected content after the JSON array")


def iter_annotations(path: str | Path):
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from error
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: expected an object")
                yield row
    elif path.suffix.lower() == ".json":
        yield from iter_json_array(path)
    else:
        raise ValueError(f"{path}: annotations must be .json or .jsonl")
