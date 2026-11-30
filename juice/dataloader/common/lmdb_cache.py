"""Process-local read-only LMDB handles with transaction-pinned eviction."""

from collections import OrderedDict
from contextlib import contextmanager
import os
from pathlib import Path
from threading import RLock

from juice.dataloader.common.profiling import data_phase


DEFAULT_MAX_MAPPED_BYTES = 16 * 1024**3
_shared_lock = RLock()
_shared_environments = {}


def _reset_shared_environments():
    global _shared_lock, _shared_environments
    for environment, _ in _shared_environments.values():
        environment.close()
    _shared_lock = RLock()
    _shared_environments = {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_shared_environments)


def _acquire_environment(path, readahead):
    import lmdb

    with _shared_lock:
        entry = _shared_environments.get(path)
        if entry is None:
            environment = lmdb.open(path, readonly=True, lock=False, create=False, readahead=readahead)
            entry = _shared_environments[path] = [environment, 0]
        entry[1] += 1
        return entry[0]


def _release_environment(path, environment):
    with _shared_lock:
        entry = _shared_environments[path]
        if entry[0] is not environment:
            raise RuntimeError("shared LMDB environment mismatch")
        entry[1] -= 1
        if entry[1] == 0:
            del _shared_environments[path]
            environment.close()


class LMDBCache:
    """Keep idle mappings within budget; active reads may temporarily exceed it."""

    open_phase = "lmdb_open"
    environment_phase = "lmdb_environment"

    def __init__(self, max_open=16, max_mapped_bytes=DEFAULT_MAX_MAPPED_BYTES):
        if max_open is not None and max_open < 1:
            raise ValueError("max_open must be positive")
        if max_mapped_bytes < 1:
            raise ValueError("max_mapped_bytes must be positive")
        self.environments = OrderedDict()
        self.max_open = max_open
        self.max_mapped_bytes = max_mapped_bytes
        self.mapped_bytes = 0
        self.map_sizes = {}
        self.pid = os.getpid()
        self._lock = RLock()
        self.active = {}

    def _readahead_for(self, path):
        return False

    def _require_worker(self):
        if self.pid != os.getpid():
            raise RuntimeError("create LMDB handles inside each worker; never inherit open handles")

    def environment(self, path):
        """Return a raw handle for serial inspection; use transaction for reads."""
        self._require_worker()
        with self._lock:
            return self._environment(path)

    def _environment(self, path):
        path = str(path)
        if path not in self.environments:
            path = str(Path(path).resolve())
        if path not in self.environments:
            self._trim(None if self.max_open is None else self.max_open - 1)
            with data_phase(self.open_phase):
                environment = _acquire_environment(path, self._readahead_for(path))
            self.environments[path] = environment
            self.map_sizes[environment] = mapped_size = environment.info()["map_size"]
            self.mapped_bytes += mapped_size
        self.environments.move_to_end(path)
        return self.environments[path]

    def _within_budget(self, limit):
        return (limit is None or len(self.environments) <= limit) and self.mapped_bytes <= self.max_mapped_bytes

    def _trim(self, limit):
        if not self._within_budget(limit):
            for path, environment in list(self.environments.items()):
                if self._within_budget(limit):
                    break
                if not self.active.get(environment):
                    self._release(path, environment)

    def _release(self, path, environment):
        self.environments.pop(path)
        self.mapped_bytes -= self.map_sizes.pop(environment)
        _release_environment(path, environment)

    @contextmanager
    def transaction(self, path):
        self._require_worker()
        with data_phase(self.environment_phase), self._lock:
            environment = self._environment(path)
            self.active[environment] = self.active.get(environment, 0) + 1
        try:
            with environment.begin() as transaction:
                yield transaction
        finally:
            with self._lock:
                self.active[environment] -= 1
                if not self.active[environment]:
                    del self.active[environment]
                    if self.map_sizes[environment] > self.max_mapped_bytes:
                        self._release(environment.path(), environment)
                self._trim(self.max_open)

    def close(self):
        if self.pid != os.getpid():
            self._lock = RLock()
            self.active.clear()
        with self._lock:
            if self.active:
                raise RuntimeError("cannot close LMDB while transactions are active")
            if self.pid == os.getpid():
                for path, environment in self.environments.items():
                    _release_environment(path, environment)
            self.environments.clear()
            self.map_sizes.clear()
            self.mapped_bytes = 0
