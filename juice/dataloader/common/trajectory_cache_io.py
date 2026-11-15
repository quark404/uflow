"""Cooperative, read-only loading of an existing trajectory index."""

import json
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import time

import torch.distributed as dist


READER_COMPATIBLE_CODE_HASHES = {
    "177444d2fdf7d596ef930c17828ae12addd6eb8cd7465a0a1a9656996e6e7fa7":
        "c81c7e7e509b657b7c7434b981d11ed63790c454e303fb5c81b0e59ed101a380",
    "151ca835a7c0a4a6ea3404be3b8fbaa1ad1bdf807180250a38ea99339a0e4ef6":
        "24e06f40f7891d20364a004f54376d2e122fffaccacbca5fd49e92355ca62e6a",
    "b5f33e0500727daa136132a2f7448975b555e3cd71f8a6e3c4dc65201fd6fbc4":
        "20a2e2f11fddc830135797747f0b4e4bdfad691143b7a0455d97f5553f821761",
    "53d7e85690157c45420e8817cd6bd6cfbce282755ee82e0d333872400d2987f7":
        "20a2e2f11fddc830135797747f0b4e4bdfad691143b7a0455d97f5553f821761",
    "c9d226b1993904728b5adc7534cc22909578f89accfb62cc6ccade8f76c6fa1f":
        "24e06f40f7891d20364a004f54376d2e122fffaccacbca5fd49e92355ca62e6a",
    "c4ec4b445fafd05ff862362d3286e5716907dcfa466c388ec5cbfd08a8180289":
        "fddb048fcb77221cc2077395f99d5d983d354f45ab7622b2943d37e5da6599ee",
}


def compatible_code_hash(digest):
    return READER_COMPATIBLE_CODE_HASHES.get(digest, digest)


@contextmanager
def read_index_connection(path, *, named_rows=False):
    path = Path(path)
    if hasattr(sqlite3.Connection, "deserialize"):
        connection = sqlite3.connect(":memory:")
        if named_rows:
            connection.row_factory = sqlite3.Row
        deserialize = lambda content: connection.deserialize(content)
        database_errors = ()
    else:
        import apsw

        connection = apsw.Connection(":memory:")
        if named_rows:
            connection.set_row_trace(lambda cursor, values: dict(zip(
                (column[0] for column in cursor.description), values)))
        deserialize = lambda content: connection.deserialize("main", content)
        database_errors = (apsw.Error,)
    started = time.monotonic()
    try:
        before = path.stat()
        print(json.dumps({"event": "trajectory_cache_read", "stage": "read_started",
                          "path": str(path), "bytes": before.st_size}), flush=True)
        content = path.read_bytes()
        after = path.stat()
        if ((before.st_size, before.st_mtime_ns, before.st_ino)
                != (after.st_size, after.st_mtime_ns, after.st_ino) or len(content) != before.st_size):
            raise ValueError(f"trajectory index changed while reading: {path}")
        read_seconds = time.monotonic() - started
        print(json.dumps({"event": "trajectory_cache_read", "stage": "read_complete",
                          "bytes": len(content), "read_seconds": read_seconds}), flush=True)
        deserialize(content)
        del content
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA temp_store=MEMORY")
        print(json.dumps({"event": "trajectory_cache_read", "stage": "deserialize_complete",
                          "seconds": time.monotonic() - started}), flush=True)
        yield connection
    except database_errors as error:
        raise sqlite3.DatabaseError(str(error)) from error
    finally:
        connection.close()


def read_once(preparation, load):
    started = time.monotonic()
    result = preparation.checked(lambda: load() if preparation.rank == 0 else None)
    if preparation.world == 1:
        return result
    read_seconds = time.monotonic() - started
    values = [result]
    source = dist.get_global_rank(preparation.group, 0) if preparation.group is not None else 0
    dist.broadcast_object_list(values, src=source, group=preparation.group)
    if preparation.rank == 0:
        print(json.dumps({"event": "trajectory_cache_distribution", "reader_ranks": 1,
                          "preparation_ranks": preparation.world, "read_seconds": read_seconds,
                          "broadcast_seconds": time.monotonic() - started - read_seconds}), flush=True)
    return values[0]
