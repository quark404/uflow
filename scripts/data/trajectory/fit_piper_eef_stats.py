"""Fit EEF normalization using an explicitly curated train manifest and ready catalogs.

Prints JSON to stdout; it never writes to LMDB, catalogs, or configuration files.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from juice.dataloader.trajectory.catalog import CatalogEpisodes
from juice.dataloader.trajectory.common.eef_statistics import fit_eef_normalization


def digest(path):
    hashed = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def fit(manifest, config_paths, max_frames_per_episode):
    # CatalogEpisodes verifies the snapshot signature and pack fingerprints on read.
    if not isinstance(manifest, dict) or not isinstance(manifest.get("episodes"), list):
        raise ValueError("invalid manifest")
    with ExitStack() as stack:
        datasets, config_provenance = {}, {}
        for path in config_paths:
            ds = CatalogEpisodes(path, split="train", cache_episodes=1)
            stack.callback(ds.close)
            name = ds.config["name"]
            if name in datasets:
                raise ValueError("duplicate source configuration")
            datasets[name] = ds
            config_provenance[name] = {"config_sha256": digest(path), "catalog_sha256": digest(ds.config["catalog"]),
                                       "catalog_signature": ds.report["signature"]}
        requested = {}
        for item in manifest["episodes"]:
            if not isinstance(item, dict) or set(item) != {"source", "pack", "uuid"}:
                raise ValueError("invalid manifest episode")
            key = (item["source"], str(Path(item["pack"]).resolve()), item["uuid"])
            if key in requested:
                raise ValueError("duplicate manifest episode")
            requested[key] = None
        if {key[0] for key in requested} != set(datasets):
            raise ValueError("source configs must match manifest sources exactly")
        for name, ds in datasets.items():
            ds.resources()
            indices = {int(identifier): index for index, identifier in enumerate(ds.ids)}
            for row in ds.connection.execute("SELECT id,pack,uuid FROM episodes WHERE split='train' AND status='ready'"):
                key = (name, str(Path(row["pack"]).resolve()), row["uuid"])
                if key in requested:
                    if requested[key] is not None:
                        raise ValueError("manifest identity is ambiguous within the catalog")
                    requested[key] = indices[row["id"]]
        if any(index is None for index in requested.values()):
            raise ValueError("manifest episode missing from ready train catalog")
        episodes = (datasets[name][index] for (name, _, _), index in requested.items())
        contracts = fit_eef_normalization(episodes, manifest, max_frames_per_episode)
        for contract in contracts.values():
            contract["provenance"]["source_catalogs"] = config_provenance
        return contracts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-config", type=Path, action="append", required=True)
    parser.add_argument("--max-frames-per-episode", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(fit(json.loads(args.manifest.read_text()), args.source_config, args.max_frames_per_episode),
                     indent=2, allow_nan=False))
