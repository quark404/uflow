"""Atomic shard claims and independent, atomically published worker receipts."""

import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path


def pending_shards(manifest, rows):
    pending = {(row["mode"], row["task"], row["seed"])
               for row in rows if row["status"] == "pending"}
    shards = {}
    for episode in manifest["episodes"]:
        if (episode["mode"], episode["task"], episode["seed"]) in pending:
            shards.setdefault(episode["shard_id"], []).append(episode)
    return shards


class ShardQueue:
    def __init__(self, root, shard_ids):
        self.root = Path(root)
        self.claims = self.root / "claims"
        self.receipts = self.root / "receipts"
        self.claims.mkdir(parents=True, exist_ok=True)
        self.receipts.mkdir(parents=True, exist_ok=True)
        self.shard_ids = tuple(shard_ids)
        self._cursor = 0

    def claim(self, worker):
        while self._cursor < len(self.shard_ids):
            shard_id = self.shard_ids[self._cursor]
            self._cursor += 1
            path = self.claims / f"{shard_id:06d}"
            try:
                path.mkdir()
            except FileExistsError:
                continue
            (path / "owner").write_text(worker, encoding="utf-8")
            return shard_id
        return None

    def write_receipt(self, worker, shard_id, receipt):
        directory = self.receipts / worker
        directory.mkdir(parents=True, exist_ok=True)
        name = f"{shard_id:06d}-{uuid.uuid4().hex}.json"
        descriptor, temporary = tempfile.mkstemp(prefix=".receipt-", dir=directory)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump({"shard_id": shard_id, **receipt}, output, ensure_ascii=False)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, directory / name)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return directory / name

    def fallback_failures(self, shard_id):
        path = self.root / "fallback" / f"{shard_id:06d}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def record_fallback_failure(self, shard_id, failures):
        directory = self.root / "fallback"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{shard_id:06d}.json"
        descriptor, temporary = tempfile.mkstemp(prefix=".fallback-", dir=directory)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump(failures, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def recover_claims(self):
        """Call only after all previous workers have stopped and receipts were reconciled."""
        for claim in self.claims.iterdir():
            if claim.is_dir():
                shutil.rmtree(claim)
        self._cursor = 0
