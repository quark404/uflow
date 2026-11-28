"""Cooperative, read-only loading of an existing trajectory index."""

import json
from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
from pathlib import Path
import sqlite3
import time

import torch.distributed as dist


def row_values(row, *columns):
    """Project named SQLite rows into the same column order as positional rows."""
    if isinstance(row, (Mapping, sqlite3.Row)):
        return tuple(row[column] for column in columns)
    return row


@contextmanager
def read_index_connection(path, *, named_rows=False, expected=None):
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
        if expected is not None and (len(content) != expected["size"]
                                     or hashlib.sha256(content).hexdigest() != expected["sha256"]):
            raise ValueError(f"SHA-256 mismatch: {path}")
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
