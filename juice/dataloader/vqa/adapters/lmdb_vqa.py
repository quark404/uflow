"""Normalize bucket VQA LMDBs into the shared image/question/answer contract."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import time

from juice.dataloader.vqa.catalog import ImageCaption, source_path
from juice.dataloader.common.lmdb_reader import ImageReader, LMDBImage
from juice.dataloader.common.preparation import DataPreparation
from juice.tasks.planning import answer_span


FORMATS = {"grouped_image_vqa_v2", "single_image_vqa_v1", "reference_vqa"}
COMPONENTS = ("index", "meta", "labels", "image")
FRAME_PROMPT = ("Video frames are arranged left to right, top to bottom, from earliest to latest. "
                "The last frame is the current view. ")


def checked_collection(spec, training):
    root_value = spec.get("root")
    if not isinstance(root_value, str) or not Path(root_value).is_absolute():
        raise ValueError("LMDB collection root must be an absolute directory")
    root = Path(root_value).resolve(strict=True)
    path = source_path(root, spec["collection"]).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("LMDB collection escapes the registered root")
    payload = path.read_bytes()
    if spec.get("collection_sha256") and hashlib.sha256(payload).hexdigest() != spec["collection_sha256"]:
        raise ValueError("LMDB collection differs from its frozen SHA256")
    collection = json.loads(payload)
    if not isinstance(collection, dict) or not isinstance(collection.get("families"), dict):
        raise ValueError("invalid LMDB collection")
    family = collection["families"].get(spec.get("source"))
    if collection.get("format") != "canonical_image_text_lmdb_v1" or not isinstance(family, dict):
        raise ValueError("invalid or mismatched LMDB collection")
    entries = family.get("members")
    if not isinstance(entries, list):
        raise ValueError("LMDB collection members must be a list")
    kind = "caption" if spec.get("adapter") == "lmdb_caption" else "vqa"
    media_group = spec.get("media_group")
    if media_group is not None and (not isinstance(media_group, str)
                                   or media_group not in {"images_01", "images_02", "video"}):
        raise ValueError("invalid LMDB collection media group")
    requests = []
    for member in entries:
        if not isinstance(member, dict) or not isinstance(member.get("spec"), dict):
            raise ValueError("invalid LMDB collection member")
        child = member.get("spec", {})
        if member.get("kind") != kind or child.get("split") != spec.get("split"):
            continue
        if (child.get("adapter") != spec.get("adapter") or child.get("format") != spec.get("format")
                or "collection" in child):
            raise ValueError("collection member kind, split or format differs")
        if not isinstance(child.get("root"), str) or not Path(child["root"]).is_absolute():
            raise ValueError("collection member root must be an absolute directory")
        if media_group is not None and media_group not in Path(child["root"]).parts:
            continue
        if training and child.get("usage") in {"review_only", "evaluation_only"}:
            raise ValueError("collection cannot promote review/evaluation data")
        child = dict(child, usage=spec.get("usage"), image_policy=spec.get("image_policy", "single"),
                     training_approved=spec.get("training_approved") is True,
                     english_only=spec.get("english_only") is True)
        if kind == "caption":
            child["caption_overflow"] = spec.get("caption_overflow", "reject")
        requests.append((member, child))
    if not requests:
        raise ValueError("empty LMDB collection")

    def check(request):
        member, child = request
        directory, marker, nested = checked_sources(child, training=training)
        if (marker.get("images"), marker.get("questions")) != (member.get("images"), member.get("pairs")):
            raise ValueError("collection counts differ from completion marker")
        if member.get("marker_sha256") and hashlib.sha256(
                (directory / "COMPLETED.json").read_bytes()).hexdigest() != member["marker_sha256"]:
            raise ValueError("collection completion marker differs from provenance")
        return nested

    with ThreadPoolExecutor(max_workers=min(4, len(requests))) as executor:
        members = [nested for result in executor.map(check, requests) for nested in result]
    identities = [(str(directory), child["split"]) for directory, child, _ in members]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate collection member")
    completed = {"format": spec.get("format"), "images": sum(marker["images"] for _, _, marker in members),
                 "questions": sum(marker["questions"] for _, _, marker in members)}
    return root, completed, members


def checked_sources(spec, training=True):
    if spec.get("adapter") == "lmdb_caption" and spec.get("caption_overflow", "reject") not in {"reject", "truncate"}:
        raise ValueError("caption_overflow must be reject or truncate")
    if "collection" in spec:
        return checked_collection(spec, training)
    root_value = spec.get("root")
    if not isinstance(root_value, str) or not Path(root_value).expanduser().is_absolute():
        raise ValueError("lmdb_vqa root must be an absolute directory")
    root = Path(root_value).expanduser().resolve(strict=True)
    split = spec.get("split")
    if not isinstance(split, str) or not split or split in {".", ".."} or "/" in split:
        raise ValueError("lmdb_vqa requires one explicit split")
    directory = source_path(root, split).resolve(strict=True)
    if not directory.is_relative_to(root):
        raise ValueError("LMDB split escapes the registered root")
    marker = directory / "COMPLETED.json"
    completed = json.loads(marker.read_text())
    if (completed.get("status") != "complete" or completed.get("format") not in FORMATS
            or completed.get("format") != spec.get("format")
            or completed.get("dataset") != spec.get("source") or completed.get("split") != split):
        raise ValueError(f"{directory}: incomplete, unsupported or mismatched VQA completion marker")
    expected_kind = "caption" if spec.get("adapter") == "lmdb_caption" else "vqa"
    if completed.get("sample_kind", "vqa") != expected_kind:
        raise ValueError(f"{directory}: caption/VQA adapter does not match the completion marker")
    if "image_count" in spec and (type(spec["image_count"]) is not int or spec["image_count"] < 1
                                  or completed.get("image_count") != spec["image_count"]):
        raise ValueError(f"{directory}: declared image count differs from completion marker")
    layout = spec.get("image_key_layout", "uuid_v1")
    if layout not in {"uuid_v1", "sequential_v1"} or completed.get("image_key_layout", "uuid_v1") != layout:
        raise ValueError(f"{directory}: image-key layout differs from completion marker")
    if training and (split != "train" or spec.get("usage") != "train"
                     or completed.get("usage") in {"evaluation_only", "review_only"}
                     or (completed.get("usage") == "not_selected" and spec.get("training_approved") is not True)):
        raise ValueError(f"{directory}: evaluation/non-train data must not enter training")
    if spec.get("image_policy", "single") not in {"single", "chronological_grid", "reference_grid"}:
        raise ValueError("unknown LMDB image policy")
    storage_layout = spec.get("storage_layout", "single_v1")
    if (storage_layout not in {"single_v1", "sharded_v1"}
            or completed.get("storage_layout", "single_v1") != storage_layout):
        raise ValueError(f"{directory}: storage layout differs from completion marker")
    if storage_layout == "sharded_v1":
        shard_count = spec.get("shard_count")
        shards = completed.get("shards")
        if (type(shard_count) is not int or not 1 <= shard_count <= 256
                or completed.get("shard_count") != shard_count
                or not isinstance(shards, list) or not shards or len(shards) > shard_count):
            raise ValueError(f"{directory}: invalid shard manifest")
        members, identifiers = [], set()
        totals = Counter()
        for shard in shards:
            shard_id = shard.get("id") if isinstance(shard, dict) else None
            if (type(shard_id) is not int or not 0 <= shard_id < shard_count or shard_id in identifiers
                    or shard.get("root") != f"shards/part_{shard_id:05d}"):
                raise ValueError(f"{directory}: invalid or duplicate physical shard")
            identifiers.add(shard_id)
            child_root = source_path(root, shard["root"]).resolve(strict=True)
            if not child_root.is_relative_to(root):
                raise ValueError(f"{directory}: physical shard escapes dataset root")
            child = {key: value for key, value in spec.items() if key != "storage_layout"}
            child.update(root=str(child_root), shard_id=shard_id)
            child_directory, marker, nested = checked_sources(child, training=training)
            if (len(nested) != 1 or marker.get("shard_id") != shard_id
                    or marker.get("shard_count") != shard_count
                    or any(marker.get(field) != shard.get(field) for field in ("images", "questions"))
                    or hashlib.sha256((child_directory / "COMPLETED.json").read_bytes()).hexdigest()
                    != shard.get("marker_sha256")):
                raise ValueError(f"{directory}: physical shard identity or counts differ")
            members.extend(nested)
            totals.update({field: marker[field] for field in ("images", "questions")})
        if any(completed.get(field) != totals[field] for field in ("images", "questions")):
            raise ValueError(f"{directory}: aggregate shard counts differ")
        return directory, completed, members
    if "shard_id" in spec and any(
            completed.get(field) != spec[field] for field in ("shard_id", "shard_count")):
        raise ValueError(f"{directory}: physical shard identity differs")
    for component in COMPONENTS:
        filename = f"{component}/data.mdb"
        declared = completed.get("files", {}).get(filename)
        if not isinstance(declared, dict) or not isinstance(declared.get("bytes"), int):
            raise ValueError(f"{directory}: missing size declaration for {filename}")
        if (directory / filename).stat().st_size != declared["bytes"]:
            raise ValueError(f"{directory}: file size differs from completion marker: {filename}")
    return directory, completed, [(directory, spec, completed)]


def checked_source(spec, training=True):
    directory, completed, members = checked_sources(spec, training=training)
    return directory, completed


def shuffled_indices(count, rng):
    """Lazy Fisher-Yates sampling, so finite smoke subsets need no full index scan."""
    swaps = {}
    for position in range(count):
        selected = rng.randrange(position, count)
        value = swaps.get(selected, selected)
        if selected != position:
            swaps[selected] = swaps.get(position, position)
        swaps.pop(position, None)
        yield value


def read_episode(reader, directory, index, spec):
    entry = reader.get(directory / "index", str(index))
    if not isinstance(entry, dict):
        raise ValueError(f"invalid index entry: {directory}::{index}")
    uuid = entry.get("uuid")
    if (not isinstance(uuid, str) or not uuid or "/" in uuid or entry.get("num_steps") != 1
            or entry.get("source_split") != spec["split"] or entry.get("task_name") != spec["source"]):
        raise ValueError(f"unsupported index identity/steps: {directory}::{index}")
    grouped = reader.get(directory / "labels", f"{uuid}/question_answer")
    if (not isinstance(grouped, (list, tuple)) or len(grouped) != 1
            or not isinstance(grouped[0], (list, tuple)) or len(grouped[0]) != 2
            or grouped[0][0] != 0 or not isinstance(grouped[0][1], (list, tuple))):
        raise ValueError(f"unsupported QA timestep layout: {directory}::{uuid}")
    cameras = reader.get(directory / "meta", f"{uuid}/camera_names")
    image_policy = spec.get("image_policy", "single")
    if "image_count" in spec and (not isinstance(cameras, list) or len(cameras) != spec["image_count"]):
        raise ValueError(f"{uuid}: sample image count differs from partition")
    reference_limit = 512 if image_policy == "reference_grid" else 32
    if (not isinstance(cameras, list) or not cameras or len(cameras) > reference_limit
            or any(not isinstance(camera, str) or not camera or "/" in camera for camera in cameras)
            or len(set(cameras)) != len(cameras)):
        raise ValueError(f"invalid camera list: {directory}::{uuid}")
    frame_indices = None
    if image_policy == "single":
        if cameras != ["image"]:
            raise ValueError(f"{uuid}: multiple/reference images need an explicit image policy")
    elif image_policy == "reference_grid":
        metadata = reader.get(directory / "meta", f"{uuid}/source_metadata")
        expected = ["image"] if len(cameras) == 1 else [f"reference_{position:03d}" for position in range(len(cameras))]
        if (not isinstance(metadata, dict) or metadata.get("reference_order") != list(range(len(cameras)))
                or cameras != expected):
            raise ValueError(f"{uuid}: cannot establish original reference-image order")
    elif image_policy == "chronological_grid":
        source_metadata = reader.get(directory / "meta", f"{uuid}/source_metadata")
        frame_indices = source_metadata.get("selected_frame_indices") if isinstance(source_metadata, dict) else None
        if (not isinstance(frame_indices, list) or len(frame_indices) != len(cameras)
                or any(not isinstance(frame, int) or isinstance(frame, bool) or frame < 0 for frame in frame_indices)
                or len(set(frame_indices)) != len(frame_indices)
                or cameras != [f"reference_{position:03d}" for position in range(len(cameras))]):
            raise ValueError(f"{uuid}: cannot establish chronological reference-frame order")
        ordered = sorted(zip(frame_indices, cameras))
        frame_indices, cameras = [pair[0] for pair in ordered], [pair[1] for pair in ordered]
    else:
        raise ValueError("unknown LMDB image policy")
    if spec.get("image_key_layout") == "sequential_v1":
        metadata = reader.get(directory / "meta", f"{uuid}/source_metadata")
        storage_index = metadata.get("image_storage_index")
        if type(storage_index) is not int or storage_index < 0:
            raise ValueError(f"{uuid}: invalid sequential image-storage index")
        keys = [f"{storage_index:012d}/{camera}/0" for camera in cameras]
        if metadata.get("image_keys") != keys:
            raise ValueError(f"{uuid}: sequential image keys do not match the camera order")
    else:
        keys = [f"{uuid}/{camera}/0" for camera in cameras]
    image = LMDBImage(directory / "image", tuple(keys))
    return entry, list(enumerate(grouped[0][1])), image, frame_indices


def mixed_text_rejection_reason(tokenizer, question, answer, text_canvas):
    from juice.dataloader.trajectory.common.language import require_english_text

    for field, text, allow_numeric in (("question", question, False), ("answer", answer, True)):
        try:
            require_english_text(text, field, allow_numeric=allow_numeric)
        except ValueError:
            return f"mixed_{field}_language_filtered"
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        unknown_id = getattr(tokenizer, "unk_token_id", None)
        if unknown_id is not None and unknown_id in tokens:
            return f"mixed_{field}_unknown_filtered"
        if len(tokens) + 1 > text_canvas:
            return f"mixed_{field}_canvas_filtered"
    return None


def episode_records(name, spec, directory, reader, index, tokenizer, cfg, stats, *,
                    loaded_episode=None, loaded_annotations=None, allow_mixed_caption=False):
    separate_qa = getattr(cfg, "language_protocol", "separate_v1") == "separate_v1"
    entry, pairs, image, frame_indices = (read_episode(reader, directory, index, spec)
                                         if loaded_episode is None else loaded_episode)
    uuid = entry["uuid"]
    annotations = None
    if spec.get("question_metadata") or "image_count" in spec:
        annotations = (loaded_annotations if loaded_annotations is not None
                       else reader.get(directory / "meta", f"{uuid}/source_metadata").get("question_metadata"))
        if not isinstance(annotations, list) or len(annotations) != len(pairs):
            raise ValueError(f"{uuid}: question metadata does not align with stored labels")
    seen = set()
    records = []
    for question_index, pair in pairs:
        stats["pairs_seen"] += 1
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(not isinstance(value, str) or not value.strip() for value in pair)):
            stats["invalid_pairs"] += 1
            continue
        question, answer = [value.strip() for value in pair]
        if (question, answer) in seen:
            stats["duplicate_pairs"] += 1
            continue
        seen.add((question, answer))
        if spec.get("adapter") == "lmdb_caption":
            if getattr(cfg, "mixed_training", False) and not allow_mixed_caption:
                raise ValueError("caption sources require an explicit caption training recipe, not a VQA alias")
            from juice.dataloader.trajectory.common.language import require_english_text

            if separate_qa:
                try:
                    require_english_text(answer, "caption")
                except ValueError:
                    stats["caption_language_filtered"] += 1
                    continue
            tokens = tokenizer(answer, add_special_tokens=False)["input_ids"]
            if separate_qa and getattr(tokenizer, "unk_token_id", None) in tokens:
                stats["caption_unknown_filtered"] += 1
                continue
            if len(tokens) + 1 > cfg.text_canvas:
                if spec.get("caption_overflow", "reject") != "truncate":
                    stats["text_canvas_filtered"] += 1
                    continue
                stats["text_canvas_truncated"] += 1
            sample_id = f"{uuid}:caption{question_index}"
            metadata = {"source": spec["source"], "split": spec["split"], "storage": "lmdb",
                        "sample_kind": "caption", "sample_id": sample_id, "uuid": uuid,
                        "index": index, "question_index": question_index,
                        "image_resize": "stretch" if separate_qa else "short_side_center_crop"}
            records.append(ImageCaption(name, sample_id, image, answer, metadata))
            stats["eligible_seen"] += 1
            continue
        prompt = FRAME_PROMPT + question if frame_indices is not None else question
        if (getattr(cfg, "mixed_training", False) and separate_qa) or spec.get("english_only") is True:
            reason = mixed_text_rejection_reason(tokenizer, prompt, answer, cfg.text_canvas)
            if reason is not None:
                stats[reason] += 1
                continue
        span = answer_span(tokenizer, prompt, answer)
        if span is None:
            stats["boundary_filtered"] += 1
            continue
        if span["answer_tok_end"] - span["answer_tok_start"] + 1 > cfg.qa_answer_window:
            stats["answer_window_filtered"] += 1
            continue
        if span["n_content_tokens"] + 1 > cfg.text_canvas:
            stats["text_canvas_filtered"] += 1
            continue
        sample_id = f"{uuid}:qa{question_index}"
        metadata = {"source": spec["source"], "split": spec["split"], "storage": "lmdb",
                    "uuid": uuid, "index": index, "question_index": question_index,
                    "source_image_id": entry.get("source_image_id"), "sample_id": sample_id,
                    "question": question, "model_question": prompt, "answer": answer,
                    "qa_window": cfg.qa_answer_window,
                    "image_resize": "stretch" if separate_qa else "short_side_center_crop",
                    "image_keys": list(image.keys), "frame_indices": frame_indices,
                    **{key: value for key, value in span.items() if key != "caption"}}
        if annotations is not None:
            details = annotations[question_index]
            if not isinstance(details, dict):
                raise ValueError(f"{uuid}: invalid question metadata")
            metadata.update({key: details[key] for key in ("acceptable_answers", "provenance", "native") if key in details})
        records.append(ImageCaption(name, sample_id, image, span["caption"], metadata))
        stats["eligible_seen"] += 1
    return records


def sample_dataset(name, spec, limit, tokenizer, cfg, preparation=None):
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("LMDB QA sample limit must be an integer >= 0")
    preparation = preparation or DataPreparation()
    if limit and preparation.world > 1:
        return next(preparation.map(lambda unused: sample_dataset(name, spec, limit, tokenizer, cfg), [None]))[1]
    directory, completed, members = preparation.checked(lambda: checked_sources(spec))
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") ^ cfg.seed
    rng = random.Random(seed)
    records, counters = [], Counter()
    selected_count = 0
    last_reported = time.monotonic()
    max_open = max(16, 3 * len(members) + 4)
    with ImageReader(max_open=min(max_open, 128) if limit else max_open) as reader, ThreadPoolExecutor(
            max_workers=preparation.io_threads, thread_name_prefix="vqa-prepare") as executor:
        def image_counts():
            counts = []
            for location, child, marker in members:
                count = reader.environment(location / "index").stat()["entries"]
                if count != marker["images"]:
                    raise ValueError(f"{location}: index count differs from completion marker")
                counts.append(count)
            return counts

        counts = [marker["images"] for _, _, marker in members] if limit else preparation.checked(image_counts)
        checked_indices = set()
        ends = []
        for count in counts:
            ends.append(count + (ends[-1] if ends else 0))
        episodes = ends[-1]
        if episodes < 1:
            raise ValueError(f"{name}: empty LMDB index")
        preparation.agree((name, spec, completed, episodes, seed))

        def locate(index):
            member_index = bisect_right(ends, index)
            location, child, marker = members[member_index]
            local_index = index - (ends[member_index - 1] if member_index else 0)
            if limit and member_index not in checked_indices:
                if reader.environment(location / "index").stat()["entries"] != marker["images"]:
                    raise ValueError(f"{location}: index count differs from completion marker")
                checked_indices.add(member_index)
            return location, child, local_index

        grouped = None
        if not limit:
            preparation.checked(lambda: [reader.environment(location / component)
                                          for location, child, marker in members
                                          for component in ("index", "labels", "meta")])

            def read_index(index):
                location, child, local_index = locate(index)
                episode = read_episode(reader, location, local_index, child)
                annotations = None
                if child.get("question_metadata") or "image_count" in child:
                    annotations = reader.get(
                        location / "meta", f'{episode[0]["uuid"]}/source_metadata').get("question_metadata")
                return location, child, local_index, episode, annotations

            def read_chunk(bounds):
                """Prefetch at most 128 episodes using fixed handles; filter in the calling thread."""
                stats = Counter()
                indices = range(*bounds)
                loaded = (executor.map(read_index, indices) if preparation.io_threads > 1
                          else map(read_index, indices))
                selected = [episode_records(name, child, location, reader, local_index, tokenizer, cfg, stats,
                                            loaded_episode=episode, loaded_annotations=annotations)
                            for location, child, local_index, episode, annotations in loaded]
                stats["episodes_seen"] += len(selected)
                return selected, stats

            grouped = []
            jobs = ((start, min(start + 128, episodes)) for start in range(0, episodes, 128))
            for bounds, (selected, stats) in preparation.map(read_chunk, jobs):
                grouped.extend(selected)
                counters.update(stats)
                if preparation.rank == 0 and time.monotonic() - last_reported >= 30:
                    print(json.dumps({"event": "scanning_lmdb", "dataset": name,
                                      "episodes_seen": len(grouped), "episodes_total": episodes,
                                      "preparation_ranks": preparation.worker_ranks,
                                      "preparation_io_threads": preparation.io_threads}), flush=True)
                    last_reported = time.monotonic()
        for index in shuffled_indices(episodes, rng):
            if grouped is None:
                location, child, local_index = locate(index)
                selected = episode_records(name, child, location, reader, local_index, tokenizer, cfg, counters)
                counters["episodes_seen"] += 1
            else:
                selected, grouped[index] = grouped[index], None
            rng.shuffle(selected)
            selected = selected[:max(limit - selected_count, 0)] if limit else selected
            selected_count += len(selected)
            records.extend(selected)
            if os.environ.get("RANK", "0") == "0" and time.monotonic() - last_reported >= 30:
                print(json.dumps({"event": "sampling_lmdb", "dataset": name, "selected": selected_count,
                                  "requested": limit or "all", "episodes_seen": counters["episodes_seen"]}), flush=True)
                last_reported = time.monotonic()
            if limit and selected_count >= limit:
                break
    if not selected_count or (limit and selected_count < limit):
        raise ValueError(f"{name}: requested {limit or 'all'} QA pairs, only {selected_count} eligible")
    rng.shuffle(records)
    summary = {"dataset": name, "directory": str(directory), "format": completed["format"],
               "source_images": completed.get("images"), "source_questions": completed.get("questions"),
               "index_episodes": episodes, "selected": selected_count, **dict(counters),
               "sampling": "shuffled image/episode traversal, then shuffled QA; not uniform QA reservoir",
               "complete_scan": counters["episodes_seen"] == episodes,
               "integrity": "completion identity and file sizes; full SHA256 not recomputed"}
    if spec.get("storage_layout") == "sharded_v1" or "collection" in spec:
        summary["physical_shards"] = len(members)
    if getattr(cfg, "mixed_training", False):
        summary["mixed_text_policy"] = (
            "joint QA canvas, strict prefix boundary, content + EOS within answer window; source language policy"
            if cfg.language_protocol == "pre" else
            "English question, English/numeric answer, no unknown tokens, separate text canvases; reject and count before sampling")
    return records, summary
