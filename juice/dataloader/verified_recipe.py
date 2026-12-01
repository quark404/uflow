"""Frozen loader inputs for a verified compiled recipe."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from juice.dataloader.common.trajectory_cache_io import read_once
from juice.dataloader.trajectory.catalog import CatalogEpisodes
from juice.dataloader.trajectory.collection import CollectionEpisodes
from juice.dataloader.trajectory.collection_task_cache import combine_task_indexes
from juice.dataloader.trajectory.common.publication import logical_media_roots, resolve_logical_media_pack
from juice.dataloader.trajectory.task_cache import read_bound_index
from juice.dataloader.trajectory.tasks import TaskRule


@dataclass(frozen=True)
class VerifiedSource:
    config: dict
    report: dict
    media: dict
    packs: dict
    indexes: dict
    bad_frames_sha256: str | None
    catalog_stamp: list

    @property
    def name(self):
        return self.config["name"]

    def check_pack(self, path):
        root = Path(self.config["publication_root"])
        expected = self.packs[path]
        resolved, targets, directories = resolve_logical_media_pack(
            root, Path(path), *logical_media_roots(self.media, publication_root=root))
        if ("media_roots" in self.media and expected["resolved_path"] != str(resolved)
                or targets != expected.get("component_targets", {})):
            raise ValueError(f"{self.name}: changed published media target: {path}")
        if any(not directory.is_dir() or not file.is_file() for directory, file in directories):
            raise FileNotFoundError(f"{self.name}: incomplete published media pack: {path}")

    def check_catalog(self):
        path = Path(self.config["catalog"])
        stat = path.stat()
        if path.is_symlink() or [stat.st_size, stat.st_mtime_ns] != self.catalog_stamp:
            raise ValueError(f"{self.name}: stale published Catalog: {path}")


@dataclass(frozen=True)
class VerifiedRecipe:
    root: Path
    sources: dict
    tasks: dict
    normalization: dict
    image_text: dict
    smoke: dict
    validation: dict
    index_paths: dict = field(default_factory=dict)

    @property
    def camera_layouts(self):
        return {name: source.config["camera_layout"] for name, source in self.sources.items()}

    def trajectory(self, split, preparation=None, *, smoke=False, camera_lookup=None, camera_prompt=None):
        from juice.training.validation import TrajectoryValidationDataset

        rules = [TaskRule(**rule) for rule in self.tasks["tasks"]]
        parts, indexes, identities = [], [], []
        is_val = split == "val"
        windows = (self.smoke["val"] if smoke else self.validation) if is_val else self.smoke["train"]
        offset = 0
        for name, source in self.sources.items():
            if smoke or is_val:
                entries = windows.get(name, [])
                if not entries:
                    continue
                rows = [entry["row"] for entry in entries]
                blocks = [(position, rule, range(anchor, anchor + 1))
                          for position, entry in enumerate(entries) for rule, anchor in entry["windows"]]
                index = {"blocks": blocks, "episode_lengths": [row[4] for row in rows],
                         "language_identities": [()] * len(rows), "episode_contexts": [None] * len(rows),
                         "prepared_packs": {name: {row[1] for row in rows}}, "filtered_counts": {},
                         "source_counts": {name: len(rows)},
                         "counts": Counter(rules[rule].name for _, rule, _ in blocks)}
                if is_val:
                    identities.extend({"episode_number": offset + position, "source": name, "episode_id": row[3]}
                                      for position, row in enumerate(rows))
            else:
                def load():
                    relative = f"{split}/{name}/tasks.sqlite"
                    return read_bound_index(self.index_paths.get(relative, self.root / relative), source.indexes[split], rules)

                rows, index = read_once(preparation, load) if preparation is not None else load()
            parts.append(CatalogEpisodes.from_verified(source, split, rows))
            indexes.append(index)
            offset += len(rows)
        episodes = CollectionEpisodes.from_verified(parts)
        dataset = combine_task_indexes(episodes, episodes.sources, rules, self.tasks["cameras"],
                                       self.tasks.get("image_size", 224), indexes,
                                       camera_layout=self.tasks.get("camera_layout", "single_top"),
                                       camera_lookup=camera_lookup, camera_prompt=camera_prompt,
                                       target_frame=self.tasks.get("target_frame", "base"),
                                       conditioning_mode=self.tasks.get("conditioning_mode", "raw"),
                                       R_cam_to_canonical_base=self.tasks.get("R_cam_to_canonical_base"))
        episodes.set_contexts(dataset.episode_contexts)
        episodes.set_prepared_packs(dataset.prepared_packs)
        dataset.config_signature = str(self.root) + ":" + episodes.config_signature
        dataset._index_generation = "verified_recipe"
        return TrajectoryValidationDataset(dataset, identities, {}) if is_val else dataset
