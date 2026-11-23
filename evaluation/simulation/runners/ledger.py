"""Controller-owned SQLite ledger; workers must return independent receipts."""

import json
import sqlite3
from pathlib import Path


class Ledger:
    def __init__(self, path, manifest):
        self.path = Path(path)
        self.manifest = manifest
        self.shards = {(row["mode"], row["task"], row["seed"]): row["shard_id"]
                       for row in manifest["episodes"]}

    def __enter__(self):
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("CREATE TABLE IF NOT EXISTS metadata (manifest TEXT NOT NULL)")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS episodes (mode TEXT NOT NULL, task TEXT NOT NULL, "
            "seed INTEGER NOT NULL, status TEXT NOT NULL, instruction TEXT, "
            "actual_seed INTEGER, error TEXT, PRIMARY KEY(mode, task, seed))"
        )
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(episodes)")}
        for name, kind in (("actual_seed", "INTEGER"), ("error", "TEXT"),
                           ("timings", "TEXT"), ("inference_metrics", "TEXT")):
            if name not in columns:
                self.db.execute(f"ALTER TABLE episodes ADD COLUMN {name} {kind}")
        self.db.execute("CREATE TABLE IF NOT EXISTS receipts (name TEXT PRIMARY KEY)")
        encoded = json.dumps(self.manifest, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        saved = self.db.execute("SELECT manifest FROM metadata").fetchone()
        if saved is not None and saved["manifest"] != encoded:
            self.db.close()
            raise ValueError("Existing ledger belongs to a different frozen manifest")
        if saved is None:
            with self.db:
                self.db.execute("INSERT INTO metadata VALUES (?)", (encoded,))
                self.db.executemany("INSERT INTO episodes (mode, task, seed, status) VALUES (?, ?, ?, 'pending')",
                                    [(row["mode"], row["task"], row["seed"])
                                     for row in self.manifest["episodes"]])
        return self

    def __exit__(self, *exc):
        self.db.close()

    def recover_interrupted(self):
        with self.db:
            self.db.execute("UPDATE episodes SET status='pending' WHERE status='running'")

    def retry_errors(self):
        with self.db:
            self.db.execute("UPDATE episodes SET status='pending' "
                            "WHERE status IN ('env_error', 'execution_error')")

    def apply_receipt(self, path):
        path = Path(path)
        receipt = json.loads(path.read_text(encoding="utf-8"))
        key = (receipt["mode"], receipt["task"], receipt["seed"])
        if self.shards.get(key) != receipt["shard_id"]:
            raise ValueError(f"Receipt does not belong to frozen manifest: {path}")
        if receipt["status"] not in ("success", "policy_fail", "env_error", "execution_error"):
            raise ValueError(f"Invalid receipt status: {path}")
        actual_seed = receipt.get("actual_seed", receipt["seed"])
        if (type(actual_seed) is not int or actual_seed < 0
                or (self.manifest["seed_policy"] == "strict" and actual_seed != receipt["seed"])):
            raise ValueError(f"Invalid or replaced seed in receipt: {path}")
        instruction = receipt.get("instruction")
        if receipt["status"] in ("success", "policy_fail") and (
                not isinstance(instruction, str) or not instruction.strip()):
            raise ValueError(f"Completed receipt is missing its instruction: {path}")
        with self.db:
            inserted = self.db.execute("INSERT OR IGNORE INTO receipts VALUES (?)", (path.name,)).rowcount
            if not inserted:
                return
            updated = self.db.execute(
                "UPDATE episodes SET status=?, instruction=?, actual_seed=?, error=?, timings=?, inference_metrics=? "
                "WHERE mode=? AND task=? AND seed=? AND status IN ('pending', 'running')",
                (receipt["status"], instruction, actual_seed,
                 receipt.get("error"), json.dumps(receipt.get("timings")),
                 json.dumps(receipt.get("inference_metrics")), *key),
            ).rowcount
            if updated != 1:
                raise ValueError(f"Receipt would overwrite a completed episode: {path}")

    def rows(self):
        rows = [dict(row) for row in self.db.execute("SELECT * FROM episodes ORDER BY rowid")]
        for row in rows:
            for name in ("timings", "inference_metrics"):
                row[name] = json.loads(row[name]) if row[name] else None
        return rows
