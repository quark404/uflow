"""Merge existing trajectory catalog snapshots without reading trajectory media."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time

from juice.dataloader.common.trajectory_cache_io import read_index_connection
from juice.dataloader.trajectory.catalog import writable_output


TABLES = {
    "metadata": ("key", "value"),
    "packs": ("path", "split", "fingerprint", "status", "records", "declared", "error"),
    "episodes": ("id", "pack", "split", "key", "uuid", "task", "length", "header", "status"),
    "issues": ("pack", "key", "reason"),
}


def merge_catalogs(sources, output):
    output = writable_output(output)
    with output.open("xb"):
        pass
    with closing(sqlite3.connect(output)) as destination:
        destination.executescript("""
            CREATE TABLE manifest (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE sources (position INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, catalog TEXT NOT NULL);
            CREATE TABLE metadata (source TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
                                   PRIMARY KEY(source, key));
            CREATE TABLE packs (source TEXT NOT NULL, path TEXT NOT NULL, split TEXT NOT NULL,
                                fingerprint TEXT NOT NULL, status TEXT NOT NULL, records INTEGER NOT NULL,
                                declared INTEGER, error TEXT, PRIMARY KEY(source, path));
            CREATE TABLE episodes (source TEXT NOT NULL, id INTEGER NOT NULL, pack TEXT NOT NULL,
                                   split TEXT NOT NULL, key TEXT NOT NULL, uuid TEXT NOT NULL,
                                   task TEXT NOT NULL, length INTEGER NOT NULL, header TEXT NOT NULL,
                                   status TEXT NOT NULL, PRIMARY KEY(source, id));
            CREATE TABLE issues (source TEXT NOT NULL, pack TEXT NOT NULL, key TEXT, reason TEXT NOT NULL);
        """)
        destination.execute("INSERT INTO manifest VALUES ('status', 'building')")
        destination.commit()
        summary = {}
        for position, source in enumerate(sources):
            name, path = source["name"], Path(source["catalog"])
            started = time.monotonic()
            with read_index_connection(path) as original:
                report = json.loads(original.execute(
                    "SELECT value FROM metadata WHERE key='report'").fetchone()[0])
                if (report["source"] != name
                        or report.get("primary_camera", source["primary_camera"]) != source["primary_camera"]
                        or report["status"] != "complete" or report["pack_failures"]):
                    raise ValueError(f"catalog is incomplete or does not match source: {name}")
                destination.execute("INSERT INTO sources VALUES (?,?,?)", (position, name, str(path)))
                counts = {}
                for table, columns in TABLES.items():
                    fields = ",".join(columns)
                    original_rows = original.execute(f"SELECT {fields} FROM {table}")
                    placeholders = ",".join("?" for _ in range(len(columns) + 1))
                    destination.executemany(f"INSERT INTO {table} (source,{fields}) VALUES ({placeholders})",
                                            ((name, *row) for row in original_rows))
                    counts[table] = original.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    inserted = destination.execute(f"SELECT COUNT(*) FROM {table} WHERE source=?", (name,)).fetchone()[0]
                    if counts[table] != inserted:
                        raise RuntimeError(f"catalog merge row count mismatch: {name}/{table}")
                destination.commit()
            summary[name] = counts
            print(json.dumps({"event": "catalog_merged", "source": name, "counts": counts,
                              "seconds": time.monotonic() - started}), flush=True)
        destination.executescript("""
            CREATE INDEX episode_selection ON episodes(source,split,status,pack,key);
            CREATE INDEX episode_identity ON episodes(source,uuid);
            CREATE INDEX issues_source ON issues(source);
            UPDATE manifest SET value='complete' WHERE key='status';
        """)
        destination.commit()
    return {"sources": len(summary), "counts": summary, "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    from juice.dataloader.trajectory.collection import collection_sources

    _, sources, _ = collection_sources(arguments.config)
    print(json.dumps(merge_catalogs(sources, arguments.output)), flush=True)


if __name__ == "__main__":
    main()
