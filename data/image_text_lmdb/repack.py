"""Materialize image-count partitions on JFS without source-name subdirectories."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import tempfile
import time

from PIL import Image

from data.image_text_lmdb.audit import selected_members
from data.image_text_lmdb.plan import checked_path
from data.image_text_lmdb.normalization import ORDER_DEPENDENT, digest, normalize
from data.juice_pretrain_vqa.download import write_json
from juice.data.adapters.lmdb_vqa import COMPONENTS, checked_source, checked_sources, read_episode
from juice.data.lmdb_reader import ImageReader, LMDBImage
from juice.data.lmdb_writer import Writer


FORMAT = "grouped_image_vqa_v2"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def publish_metadata(directory, metadata_directory):
    if metadata_directory is not None:
        for component in ("index", "meta", "labels"):
            (directory / component).mkdir(exist_ok=True)
            shutil.copyfile(metadata_directory / component / "data.mdb", directory / component / "data.mdb")
    for component in COMPONENTS:
        (directory / component / "lock.mdb").unlink(missing_ok=True)


class Partition:
    def __init__(self, root, family, image_count, kind, split, metadata_directory=None, commit_every=4096,
                 shard_id=None, shard_count=0):
        self.family, self.image_count, self.kind, self.split = family, image_count, kind, split
        self.root = root / family / f"images_{image_count:02d}" / kind
        self.shard_id, self.shard_count = shard_id, shard_count
        if shard_id is not None:
            self.root = self.root / "shards" / f"part_{shard_id:05d}"
        self.directory = self.root / ("." + split + ".partial")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.metadata_directory = metadata_directory
        self.commit_every = commit_every
        self.writer = Writer(self.directory, metadata_directory=metadata_directory, image_sync=False,
                             map_size=(32 << 30) if shard_id is not None else (1 << 40))
        self.images, self.questions = 0, 0
        self.pending_image_bytes = 0
        self.counts = Counter()

    def add(self, payloads, shapes, pairs, origin, image_hashes=None):
        hashes = image_hashes if image_hashes is not None else [
            hashlib.sha256(payload).hexdigest() for payload in payloads]
        uuid = digest(hashes)
        previous = self.writer.get("meta", f"{uuid}/source_metadata")
        if previous is None:
            if not payloads or any(not isinstance(payload, bytes) or not payload for payload in payloads):
                raise ValueError("a new image group requires actual image payloads")
            cameras = ["image"] if len(payloads) == 1 else [
                f"reference_{position:03d}" for position in range(len(payloads))]
            image_keys = [f"{self.images:012d}/{camera}/0" for camera in cameras]
            self.writer.put("index", str(self.images), {
                "uuid": uuid, "num_steps": 1, "task_name": self.family,
                "source_split": self.split, "source_image_id": uuid})
            self.writer.put("meta", f"{uuid}/camera_names", cameras)
            self.writer.put("meta", f"{uuid}/image_shape", shapes[0])
            for key, payload in zip(image_keys, payloads):
                self.writer.put("image", key, payload, append=True)
                self.pending_image_bytes += len(payload)
            previous = {"image_sha256": hashes, "image_shapes": shapes,
                        "image_keys": image_keys, "image_storage_index": self.images,
                        "reference_order": list(range(len(payloads))), "origins": [],
                        "question_metadata": [], "sample_kind": self.kind}
            current = []
            self.images += 1
        else:
            current = self.writer.get("labels", f"{uuid}/question_answer")[0][1]
        if origin not in previous["origins"]:
            previous["origins"].append(origin)
        indices = {tuple(pair): position for position, pair in enumerate(current)}
        for pair in pairs:
            identity = (pair["question"].strip(), pair["answer"].strip())
            self.counts["input_pairs"] += 1
            if identity in indices:
                details = previous["question_metadata"][indices[identity]]
                self.counts["duplicate_pairs"] += 1
                details["acceptable_answers"] = list(dict.fromkeys(
                    details["acceptable_answers"] + pair.get("acceptable_answers", [identity[1]])))
                details["provenance"].extend(pair.get("provenance", []))
            else:
                indices[identity] = len(current)
                current.append(identity)
                previous["question_metadata"].append({
                    "acceptable_answers": pair.get("acceptable_answers", [identity[1]]),
                    "provenance": list(pair.get("provenance", [])),
                    "native": pair.get("native", {})})
                self.questions += 1
        self.writer.put("meta", f"{uuid}/source_metadata", previous, overwrite=True)
        self.writer.put("labels", f"{uuid}/question_answer", [(0, current)], overwrite=True)
        self.counts["input_groups"] += 1
        if self.counts["input_groups"] % self.commit_every == 0 or self.pending_image_bytes >= 512 << 20:
            self.writer.commit()
            self.pending_image_bytes = 0

    def finish(self):
        original_images = self.images if (
            self.counts.get("conflicting_pairs_moved_to_review") or self.counts.get("overlap_pairs_moved_to_review")) else 0
        retained = 0
        for index in range(original_images):
            entry = self.writer.get("index", str(index))
            uuid = entry["uuid"]
            pairs = self.writer.get("labels", f"{uuid}/question_answer")[0][1]
            if not pairs:
                cameras = self.writer.get("meta", f"{uuid}/camera_names")
                metadata = self.writer.get("meta", f"{uuid}/source_metadata")
                for key in metadata["image_keys"]:
                    self.writer.delete("image", key)
                for suffix in ("camera_names", "image_shape", "source_metadata", "raw_dialogues"):
                    self.writer.delete("meta", f"{uuid}/{suffix}")
                self.writer.delete("labels", f"{uuid}/question_answer")
                self.counts["empty_groups_removed"] += 1
                continue
            if retained != index:
                self.writer.put("index", str(retained), entry, overwrite=True)
            retained += 1
        for index in range(retained, original_images):
            self.writer.delete("index", str(index))
        if original_images:
            self.images = retained
        self.writer.commit()
        self.writer.close()
        publish_metadata(self.directory, self.metadata_directory)
        files = {f"{component}/data.mdb": {"bytes": (self.directory / component / "data.mdb").stat().st_size}
                 for component in COMPONENTS}
        usage = "train" if self.split == "train" else "review_only"
        marker = {"status": "complete", "format": FORMAT, "dataset": self.family,
                  "sample_kind": self.kind, "split": self.split, "usage": usage,
                  "images": self.images, "questions": self.questions, "image_count": self.image_count,
                  "image_key_layout": "sequential_v1",
                  "completed_at": now(), "counts": dict(self.counts), "files": files,
                  "write_policy": {"commit_every_groups": self.commit_every,
                                   "image_transaction_byte_limit": 512 << 20,
                                   "image_sync": "deferred during bulk writes, forced before completion marker"},
                  "policy": "Physical image-count partition, merged across upstream sub-sources. "
                            "Native text retained; tokenizer filtering belongs to training startup."}
        if self.shard_id is not None:
            marker.update(shard_id=self.shard_id, shard_count=self.shard_count)
        write_json(self.directory / "COMPLETED.json", marker)
        destination = self.root / self.split
        self.directory.rename(destination)
        spec = {"adapter": f"lmdb_{self.kind}", "source": self.family, "root": str(self.root),
                "split": self.split, "format": FORMAT, "image_count": self.image_count,
                "image_key_layout": "sequential_v1",
                "image_policy": "single" if self.image_count == 1 else "reference_grid",
                "question_metadata": True,
                "usage": "not_selected" if self.split == "train" else "review_only"}
        if self.shard_id is not None:
            spec.update(shard_id=self.shard_id, shard_count=self.shard_count)
        checked_source(spec, training=False)
        return spec, marker


class Package:
    def __init__(self, root, seed=4242, io_threads=8, metadata_scratch=None, shard_count=0):
        if type(shard_count) is not int or shard_count < 0 or shard_count > 256:
            raise ValueError("shard_count must be an integer between 0 and 256")
        self.root, self.seed = checked_path(root), seed
        self.io_threads = io_threads
        self.shard_count = shard_count
        self.root.mkdir(parents=True, exist_ok=False)
        self.metadata_scratch = (tempfile.TemporaryDirectory(prefix="uflow-lmdb-metadata-", dir=metadata_scratch)
                                 if metadata_scratch is not None else None)
        self.partitions = {}
        self.sources = []
        self.started = time.monotonic()

    def partition(self, family, image_count, kind, split, uuid=None):
        key = family, image_count, kind, split
        shard_id = None
        if self.shard_count and family == "cambrian10m":
            if not isinstance(uuid, str) or len(uuid) != 64:
                raise ValueError("sharded Cambrian requires a content-image UUID")
            shard_id = int(uuid, 16) % self.shard_count
            key += (shard_id,)
        if key not in self.partitions:
            metadata = (Path(self.metadata_scratch.name) / family / f"images_{image_count:02d}" / kind / split
                        if self.metadata_scratch is not None else None)
            if metadata is not None and shard_id is not None:
                metadata = metadata / f"part_{shard_id:05d}"
            self.partitions[key] = Partition(self.root, *key[:4], metadata_directory=metadata,
                                             shard_id=shard_id, shard_count=self.shard_count)
        return self.partitions[key]

    def progress(self, **extra):
        totals = defaultdict(Counter)
        for key, partition in self.partitions.items():
            totals[key[:4]].update({"images": partition.images, "questions": partition.questions,
                                   "physical_shards": 1, **partition.counts})
        state = {"updated_at": now(), "elapsed_seconds": time.monotonic() - self.started,
                 "partitions": [{"family": key[0], "image_count": key[1], "kind": key[2], "split": key[3],
                                 **value} for key, value in totals.items()], **extra}
        write_json(self.root / "progress.json", state)
        print(json.dumps(state), flush=True)

    def add_member(self, member, family):
        spec = member["spec"]
        directory, marker = checked_source(spec, training=False)
        before = hashlib.sha256((directory / "COMPLETED.json").read_bytes()).hexdigest()
        if marker["images"] != member["images"] or marker["questions"] != member["pairs"]:
            raise ValueError("input counts differ from collection")
        kind, split = member["kind"], spec["split"]
        seen_pairs = 0
        with ImageReader() as reader, ThreadPoolExecutor(max_workers=self.io_threads) as executor:
            if reader.environment(directory / "index").stat()["entries"] != member["images"]:
                raise ValueError("input index count differs from completion marker")
            for component in ("labels", "meta", "image"):
                reader.environment(directory / component)

            def read_group(index):
                entry, source_pairs, image, frames = read_episode(reader, directory, index, spec)
                if frames is not None:
                    raise ValueError("video/chronological inputs require a separate task policy")
                metadata = reader.get(directory / "meta", f'{entry["uuid"]}/source_metadata')
                payloads = [reader.get(image.directory, key) for key in image.keys]
                shapes = metadata.get("image_shapes")
                if shapes is None:
                    shapes = [reader.get(directory / "meta", f'{entry["uuid"]}/image_shape')] * len(payloads)
                return index, entry, source_pairs, metadata, payloads, shapes

            def groups():
                for start in range(0, member["images"], 128):
                    yield from executor.map(read_group, range(start, min(start + 128, member["images"])))

            for index, entry, source_pairs, metadata, payloads, shapes in groups():
                origin = {"root": spec["root"], "source": spec["source"], "split": spec["split"],
                          "index": index, "uuid": entry["uuid"], "subset": member.get("subset")}
                pairs = []
                if family in {"sat", "infovqa"}:
                    hashes = [hashlib.sha256(payload).hexdigest() for payload in payloads]
                    if metadata.get("image_sha256") != hashes:
                        raise ValueError("encoded image hashes differ from source metadata")
                    known = {}
                    for record in metadata["records"]:
                        normalized, stored = normalize(family, record["metadata"], hashes)
                        known.setdefault(stored, []).append((normalized, record))
                    if set(known) != {tuple(pair) for _, pair in source_pairs}:
                        raise ValueError("native metadata does not reproduce source questions")
                    for question_index, pair in source_pairs:
                        normalized, record = known[tuple(pair)][0]
                        question = normalized["question"]
                        if family == "sat":
                            options = list(normalized["options"])
                            if len(options) < 2 or ORDER_DEPENDENT.search(question):
                                raise ValueError("SAT question needs manual option-order review")
                            random.Random(f"{self.seed}:{normalized['key']}").shuffle(options)
                            question += "\nOptions:\n" + "\n".join(options)
                        provenance = [{**origin, "question_index": question_index, "record_id": raw["id"]}
                                      for _, raw in known[tuple(pair)]]
                        pairs.append({"question": question, "answer": normalized["answer"],
                                      "acceptable_answers": list(dict.fromkeys(
                                          answer for value, _ in known[tuple(pair)]
                                          for answer in value["acceptable_answers"])),
                                      "provenance": provenance, "native": record["metadata"]})
                else:
                    native = metadata.get("qa_provenance", [])
                    pairs = [{"question": pair[0], "answer": pair[1],
                              "provenance": [{**origin, "question_index": question_index,
                                              "annotation": native[question_index] if question_index < len(native) else {}}]}
                             for question_index, pair in source_pairs]
                hashes = [hashlib.sha256(payload).hexdigest() for payload in payloads]
                self.partition(family, len(payloads), kind, split, uuid=digest(hashes)).add(
                    payloads, shapes, pairs, origin, image_hashes=hashes)
                seen_pairs += len(source_pairs)
                if index % 4096 == 0:
                    self.progress(source=spec["source"], source_groups=index, source_total=member["images"])
        if seen_pairs != member["pairs"] or before != hashlib.sha256((directory / "COMPLETED.json").read_bytes()).hexdigest():
            raise ValueError("input labels or completion marker changed")
        self.sources.append({"family": family, "spec": spec, "marker_sha256": before,
                             "images": member["images"], "pairs": member["pairs"]})
        self.progress(source=spec["source"], source_complete=True)

    def quarantine_infovqa_conflicts(self):
        partition = self.partitions.get(("infovqa", 1, "vqa", "train"))
        if partition is None:
            return
        writer = partition.writer
        for index in range(partition.images):
            entry = writer.get("index", str(index))
            uuid = entry["uuid"]
            pairs = writer.get("labels", f"{uuid}/question_answer")[0][1]
            answers = {}
            for question, answer in pairs:
                answers.setdefault(question, set()).add(answer)
            conflicts = {question for question, values in answers.items() if len(values) > 1}
            if not conflicts:
                continue
            metadata = writer.get("meta", f"{uuid}/source_metadata")
            selected = []
            retained, details = [], []
            for pair, annotation in zip(pairs, metadata["question_metadata"]):
                if pair[0] in conflicts:
                    selected.append({"question": pair[0], "answer": pair[1], **annotation})
                else:
                    retained.append(pair)
                    details.append(annotation)
            payload = writer.get("image", metadata["image_keys"][0])
            self.partition("infovqa", 1, "vqa", "review").add(
                [payload], metadata["image_shapes"], selected, {"reason": "conflicting_primary_answers"})
            metadata["question_metadata"] = details
            writer.put("labels", f"{uuid}/question_answer", [(0, retained)], overwrite=True)
            writer.put("meta", f"{uuid}/source_metadata", metadata, overwrite=True)
            partition.questions -= len(selected)
            partition.counts["conflicting_questions"] += len(conflicts)
            partition.counts["conflicting_pairs_moved_to_review"] += len(selected)

    def quarantine_cambrian_review_overlap(self):
        heldout = set()
        for key, partition in self.partitions.items():
            family, image_count, kind, split = key[:4]
            if family == "cambrian10m" and split == "review":
                for index in range(partition.images):
                    heldout.add(partition.writer.get("index", str(index))["uuid"])
        for key, partition in list(self.partitions.items()):
            family, image_count, kind, split = key[:4]
            if family != "cambrian10m" or split != "train":
                continue
            writer = partition.writer
            for index in range(partition.images):
                entry = writer.get("index", str(index))
                uuid = entry["uuid"]
                if uuid not in heldout:
                    continue
                pairs = writer.get("labels", f"{uuid}/question_answer")[0][1]
                metadata = writer.get("meta", f"{uuid}/source_metadata")
                cameras = writer.get("meta", f"{uuid}/camera_names")
                review = self.partition(family, image_count, kind, "review", uuid=uuid)
                existing = review.writer.get("meta", f"{uuid}/source_metadata")
                payloads = ([writer.get("image", key) for key in metadata["image_keys"]]
                            if existing is None else None)
                selected = [{"question": pair[0], "answer": pair[1], **details}
                            for pair, details in zip(pairs, metadata["question_metadata"])]
                review.add(payloads, metadata["image_shapes"], selected,
                           {"reason": "exact_image_group_overlap_with_review"},
                           image_hashes=metadata["image_sha256"])
                target = review.writer.get("meta", f"{uuid}/source_metadata")
                dialogues = review.writer.get("meta", f"{uuid}/raw_dialogues") or []
                source_dialogues = writer.get("meta", f"{uuid}/raw_dialogues") or []
                lines = {row["line"] for row in dialogues}
                dialogues.extend(row for row in source_dialogues if row["line"] not in lines)
                if dialogues:
                    review.writer.put("meta", f"{uuid}/raw_dialogues", dialogues, overwrite=True)
                target["native_assets"] = list(dict.fromkeys(
                    target.get("native_assets", []) + metadata.get("native_assets", [])))
                review.writer.put("meta", f"{uuid}/source_metadata", target, overwrite=True)
                metadata["question_metadata"] = []
                writer.put("labels", f"{uuid}/question_answer", [(0, [])], overwrite=True)
                writer.put("meta", f"{uuid}/source_metadata", metadata, overwrite=True)
                partition.questions -= len(selected)
                partition.counts["overlap_pairs_moved_to_review"] += len(selected)

    def finish(self):
        self.quarantine_infovqa_conflicts()
        self.quarantine_cambrian_review_overlap()
        datasets, partitions, grouped = {}, [], defaultdict(list)
        for key, partition in sorted(self.partitions.items()):
            family, image_count, kind, split = key[:4]
            if not partition.questions:
                partition.writer.close()
                shutil.rmtree(partition.directory)
                continue
            spec, marker = partition.finish()
            name = f"jfs_{family}_{kind}_images{image_count:02d}_{split}"
            physical_name = name + (f"_part{key[4]:05d}" if len(key) == 5 else "")
            grouped[name].append((spec, marker))
            partitions.append({"name": physical_name, "spec": spec, "images": marker["images"],
                               "questions": marker["questions"], "counts": marker["counts"]})
        for name, members in grouped.items():
            spec = dict(members[0][0])
            if "shard_id" not in spec:
                datasets[name] = spec
                continue
            root = Path(spec["root"]).parent.parent
            spec.update(root=str(root), storage_layout="sharded_v1")
            spec.pop("shard_id")
            shards = [{"id": child["shard_id"], "root": str(Path(child["root"]).relative_to(root)),
                       "images": marker["images"], "questions": marker["questions"],
                       "marker_sha256": hashlib.sha256(
                           (Path(child["root"]) / child["split"] / "COMPLETED.json").read_bytes()).hexdigest()}
                      for child, marker in members]
            marker = {"status": "complete", "format": FORMAT, "dataset": spec["source"],
                      "sample_kind": members[0][1]["sample_kind"], "split": spec["split"],
                      "usage": members[0][1]["usage"], "image_count": spec["image_count"],
                      "image_key_layout": spec["image_key_layout"], "storage_layout": "sharded_v1",
                      "shard_count": self.shard_count, "shards": shards,
                      "images": sum(child["images"] for child in shards),
                      "questions": sum(child["questions"] for child in shards),
                      "completed_at": now(), "policy": "One logical dataset; content-hash physical shards, "
                      "not upstream sources. Sampling is over the combined image index, not equally over shards."}
            directory = root / spec["split"]
            directory.mkdir()
            write_json(directory / "COMPLETED.json", marker)
            checked_sources(spec, training=False)
            datasets[name] = spec
        write_json(self.root / "dataset_info.json", {"version": 1, "datasets": datasets})
        report = {"status": "complete", "completed_at": now(), "partitions": partitions,
                  "input_sources": self.sources, "elapsed_seconds": time.monotonic() - self.started,
                  "shard_count": self.shard_count,
                  "policy": "Only image-count/kind/split partitions and optional content-hash physical shards, "
                            "no upstream-source directories. "
                            "Multi-image arrays are preserved separately and not selected for training. "
                            "No tokenizer-window filtering or persisted filtered-sample index."}
        write_json(self.root / "COMPLETED.json", report)
        return report


def _validate_package(root, samples=16, io_threads=8):
    root = checked_path(root)
    report = json.loads((root / "COMPLETED.json").read_text())
    protected = set()
    policy_path = root / "probe_protection.json"
    if policy_path.exists():
        policy = json.loads(policy_path.read_text())
        protected = {hashlib.sha256(json.dumps([path], ensure_ascii=False).encode()).hexdigest()
                     for path in policy["images"]}
    results = []
    text_result = None
    catalog = json.loads((root / "dataset_info.json").read_text())
    members = []
    for spec in catalog["datasets"].values():
        directory, marker, physical = checked_sources(spec, training=False)
        members.extend(str(location.resolve()) for location, child, completed in physical)
    expected_members = [str((Path(part["spec"]["root"]) / part["spec"]["split"]).resolve())
                        for part in report["partitions"]]
    if len(set(members)) != len(members) or set(members) != set(expected_members):
        raise ValueError("logical dataset manifests do not cover the physical partitions exactly")
    with ImageReader() as reader, ThreadPoolExecutor(max_workers=io_threads) as executor:
        review_images = set()
        for partition in report["partitions"]:
            spec = partition["spec"]
            if spec["source"] == "cambrian10m" and spec["split"] == "review":
                directory, marker = checked_source(spec, training=False)
                review_images.update(reader.get(directory / "index", str(index))["uuid"]
                                     for index in range(marker["images"]))
        for partition in report["partitions"]:
            spec = partition["spec"]
            directory, marker = checked_source(spec, training=False)
            episodes = reader.environment(directory / "index").stat()["entries"]
            if episodes != marker["images"]:
                raise ValueError("published partition index count differs")
            for component in ("labels", "meta", "image"):
                reader.environment(directory / component)

            def audit_group(index):
                entry, pairs, image, frames = read_episode(reader, directory, index, spec)
                if frames is not None or len(image.keys) != marker["image_count"]:
                    raise ValueError("published partition has the wrong image count")
                metadata = reader.get(directory / "meta", f'{entry["uuid"]}/source_metadata')
                if "shard_id" in spec and int(entry["uuid"], 16) % spec["shard_count"] != spec["shard_id"]:
                    raise ValueError("image group is in the wrong content-hash shard")
                if spec["source"] == "cambrian10m" and spec["split"] == "train":
                    if entry["uuid"] in review_images or protected.intersection(metadata.get("native_assets", [])):
                        raise ValueError("review or protected probe-image group entered the train partition")
                if len(metadata["question_metadata"]) != len(pairs):
                    raise ValueError("question provenance is not aligned with labels")
                values = [tuple(pair) for _, pair in pairs]
                if (not values or any(len(pair) != 2 or any(not isinstance(text, str) or not text.strip()
                                                          for text in pair) for pair in values)
                        or len(set(values)) != len(values)):
                    raise ValueError("empty, invalid or duplicate stored question/answer")
                return entry["uuid"], len(pairs)

            question_count = 0
            seen = set()
            for start in range(0, episodes, 128):
                for uuid, count in executor.map(audit_group, range(start, min(start + 128, episodes))):
                    if uuid in seen:
                        raise ValueError("duplicate image group in the published index")
                    seen.add(uuid)
                    question_count += count
            if question_count != marker["questions"]:
                raise ValueError("published partition question count differs")
            selected = random.Random(4242).sample(range(episodes), min(samples, episodes))
            for index in selected:
                entry, pairs, image, frames = read_episode(reader, directory, index, spec)
                metadata = reader.get(directory / "meta", f'{entry["uuid"]}/source_metadata')
                for key, expected in zip(image.keys, metadata["image_sha256"]):
                    payload = reader.get(image.directory, key)
                    if hashlib.sha256(payload).hexdigest() != expected:
                        raise ValueError("round-trip image payload SHA256 differs")
                    with reader.read(LMDBImage(image.directory, (key,))) as decoded:
                        if decoded.mode != "RGB":
                            raise ValueError("image did not decode")
            results.append({"name": partition["name"], "images": episodes, "questions": question_count,
                            "sampled_image_groups": len(selected), "image_count": marker["image_count"]})
        text_directory = root / "cambrian10m/images_00/text/review"
        if text_directory.exists():
            marker = json.loads((text_directory / "COMPLETED.json").read_text())
            expected = json.loads((root / "annotation_summary.json").read_text())["text_only_dialogues"]
            if marker.get("format") != "native_text_dialogue_v1" or marker.get("image_count") != 0:
                raise ValueError("invalid zero-image dialogue partition")
            for component in COMPONENTS:
                filename = f"{component}/data.mdb"
                if (text_directory / filename).stat().st_size != marker["files"][filename]["bytes"]:
                    raise ValueError("zero-image partition file size differs")
                reader.environment(text_directory / component)
            if reader.environment(text_directory / "index").stat()["entries"] != expected or marker["dialogues"] != expected:
                raise ValueError("zero-image dialogue count differs from the native annotation")

            def audit_text(index):
                entry = reader.get(text_directory / "index", str(index))
                metadata = reader.get(text_directory / "meta", f'{entry["uuid"]}/source_metadata')
                dialogue = metadata.get("dialogue")
                if (entry.get("image_count") != 0 or not isinstance(dialogue, dict)
                        or dialogue.get("image") not in (None, [])):
                    raise ValueError("a zero-image dialogue contains an image")

            for start in range(0, expected, 128):
                list(executor.map(audit_text, range(start, min(start + 128, expected))))
            text_result = {"image_count": 0, "dialogues": expected, "full_metadata_scan": True}
    result = {"status": "complete", "partitions": results, "protected_probe_images": len(protected),
              "cambrian_review_overlap_checked": bool(review_images),
              "zero_image_dialogues": text_result,
              "scope": "Full index/label/provenance and declared probe/exact-review-image isolation scan, "
              "sampled image hash and independent per-image decode; no training or bucket writes."}
    write_json(root / "validation.json", result)
    return result


def validate_package(root, samples=16, io_threads=8):
    try:
        return _validate_package(root, samples=samples, io_threads=io_threads)
    except Exception as error:
        directory = checked_path(root)
        if directory.is_dir():
            write_json(directory / "validation.json", {"status": "failed",
                                                       "error": f"{type(error).__name__}: {error}"})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path)
    parser.add_argument("--family", choices=("sat", "infovqa", "cambrian7m"), action="append")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--metadata-scratch", type=Path)
    args = parser.parse_args(argv)
    if args.verify_only:
        print(json.dumps(validate_package(args.output_root)), flush=True)
        return
    if not args.collection or not args.family:
        parser.error("--collection and --family are required for repacking")
    payload = args.collection.read_bytes()
    collection = json.loads(payload)
    package = Package(args.output_root, metadata_scratch=args.metadata_scratch)
    write_json(package.root / "input_collection.json", collection)
    selected = selected_members(collection, args.family, ["vqa", "caption"])
    try:
        for (family, kind), members in selected.items():
            for member in members:
                package.add_member(member, family)
        package.finish()
        print(json.dumps(validate_package(package.root)), flush=True)
    finally:
        for partition in package.partitions.values():
            partition.writer.close()
        if package.metadata_scratch is not None:
            package.metadata_scratch.cleanup()


if __name__ == "__main__":
    main()
