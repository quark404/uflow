"""Normalize bucket VQA LMDBs into the shared image/question/answer contract."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import time

from juice.data.catalog import ImageCaption, source_path
from juice.data.lmdb_reader import ImageReader, LMDBImage
from juice.data.preparation import DataPreparation
from juice.tasks.planning import answer_span


FORMATS = {"grouped_image_vqa_v2", "single_image_vqa_v1", "reference_vqa"}
COMPONENTS = ("index", "meta", "labels", "image")
FRAME_PROMPT = ("Video frames are arranged left to right, top to bottom, from earliest to latest. "
                "The last frame is the current view. ")


def checked_source(spec, training=True):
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
    if training and (split != "train" or spec.get("usage") != "train"
                     or completed.get("usage") == "evaluation_only"):
        raise ValueError(f"{directory}: evaluation/non-train data must not enter training")
    if spec.get("image_policy", "single") not in {"single", "chronological_grid"}:
        raise ValueError("unknown LMDB image policy")
    for component in COMPONENTS:
        filename = f"{component}/data.mdb"
        declared = completed.get("files", {}).get(filename)
        if not isinstance(declared, dict) or not isinstance(declared.get("bytes"), int):
            raise ValueError(f"{directory}: missing size declaration for {filename}")
        if (directory / filename).stat().st_size != declared["bytes"]:
            raise ValueError(f"{directory}: file size differs from completion marker: {filename}")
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
    if (not isinstance(cameras, list) or not cameras or len(cameras) > 32
            or any(not isinstance(camera, str) or not camera or "/" in camera for camera in cameras)
            or len(set(cameras)) != len(cameras)):
        raise ValueError(f"invalid camera list: {directory}::{uuid}")
    frame_indices = None
    if spec.get("image_policy", "single") == "single":
        if cameras != ["image"]:
            raise ValueError(f"{uuid}: multiple/reference images need an explicit image policy")
    else:
        source_metadata = reader.get(directory / "meta", f"{uuid}/source_metadata")
        frame_indices = source_metadata.get("selected_frame_indices") if isinstance(source_metadata, dict) else None
        if (not isinstance(frame_indices, list) or len(frame_indices) != len(cameras)
                or any(not isinstance(frame, int) or isinstance(frame, bool) or frame < 0 for frame in frame_indices)
                or len(set(frame_indices)) != len(frame_indices)
                or cameras != [f"reference_{position:03d}" for position in range(len(cameras))]):
            raise ValueError(f"{uuid}: cannot establish chronological reference-frame order")
        ordered = sorted(zip(frame_indices, cameras))
        frame_indices, cameras = [pair[0] for pair in ordered], [pair[1] for pair in ordered]
    image = LMDBImage(directory / "image", tuple(f"{uuid}/{camera}/0" for camera in cameras))
    return entry, list(enumerate(grouped[0][1])), image, frame_indices


def mixed_text_rejection_reason(tokenizer, question, answer, text_canvas):
    from juice.data.trajectories.language import require_english_text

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


def episode_records(name, spec, directory, reader, index, tokenizer, cfg, stats, *, loaded_episode=None):
    entry, pairs, image, frame_indices = (read_episode(reader, directory, index, spec)
                                         if loaded_episode is None else loaded_episode)
    uuid = entry["uuid"]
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
        prompt = FRAME_PROMPT + question if frame_indices is not None else question
        if getattr(cfg, "mixed_training", False):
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
                    "qa_window": cfg.qa_answer_window, "image_resize": "stretch",
                    "image_keys": list(image.keys), "frame_indices": frame_indices,
                    **{key: value for key, value in span.items() if key != "caption"}}
        records.append(ImageCaption(name, sample_id, image, span["caption"], metadata))
        stats["eligible_seen"] += 1
    return records


def sample_dataset(name, spec, limit, tokenizer, cfg, preparation=None):
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("LMDB QA sample limit must be an integer >= 0")
    preparation = preparation or DataPreparation()
    if limit and preparation.world > 1:
        return next(preparation.map(lambda unused: sample_dataset(name, spec, limit, tokenizer, cfg), [None]))[1]
    directory, completed = preparation.checked(lambda: checked_source(spec))
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") ^ cfg.seed
    rng = random.Random(seed)
    records, counters = [], Counter()
    selected_count = 0
    last_reported = time.monotonic()
    with ImageReader() as reader, ThreadPoolExecutor(max_workers=preparation.io_threads,
                                                    thread_name_prefix="vqa-prepare") as executor:
        episodes = preparation.checked(lambda: reader.environment(directory / "index").stat()["entries"])
        if episodes < 1:
            raise ValueError(f"{name}: empty LMDB index")
        preparation.agree((name, spec, completed, episodes, seed))
        grouped = None
        if not limit:
            preparation.checked(lambda: [reader.environment(directory / component)
                                          for component in ("index", "labels", "meta")])

            def read_index(index):
                return read_episode(reader, directory, index, spec)

            def read_chunk(bounds):
                """Prefetch at most 128 episodes using fixed handles; filter in the calling thread."""
                stats = Counter()
                indices = range(*bounds)
                loaded = (executor.map(read_index, indices) if preparation.io_threads > 1
                          else map(read_index, indices))
                selected = [episode_records(name, spec, directory, reader, index, tokenizer, cfg, stats,
                                            loaded_episode=episode)
                            for index, episode in zip(indices, loaded)]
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
                                      "preparation_ranks": preparation.world,
                                      "preparation_io_threads": preparation.io_threads}), flush=True)
                    last_reported = time.monotonic()
        for index in shuffled_indices(episodes, rng):
            if grouped is None:
                selected = episode_records(name, spec, directory, reader, index, tokenizer, cfg, counters)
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
    if getattr(cfg, "mixed_training", False):
        summary["mixed_text_policy"] = "English question, English/numeric answer, no unknown tokens, separate text canvases; reject and count before sampling"
    return records, summary
