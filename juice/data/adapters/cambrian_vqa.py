"""Read completed Cambrian sources without copying images or rewriting annotations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import re

from juice.data.catalog import ImageCaption, source_path
from juice.data.json_reader import iter_annotations
from juice.tasks.planning import answer_span


MARKER = ".juice_extraction_complete.json"
PROBE_HASHES = Path(__file__).resolve().parents[3] / "scripts/data/cambrian7m_mmu_valprobe1024.linehash"
IMAGE_TAG = re.compile(r"<image>\s*", flags=re.IGNORECASE)
SHORT_CUE = re.compile(r"\s*Answer the question using a single word or phrase\.\s*$", flags=re.IGNORECASE)


def checked_source(spec):
    source = spec.get("source")
    if not isinstance(source, str) or not source or source in {".", ".."} or "/" in source:
        raise ValueError("cambrian_vqa requires a single source directory name")
    if source == "coco":
        raise ValueError("COCO requires an explicit validation-image exclusion policy before direct VQA loading")
    root_value = spec.get("root")
    if not isinstance(root_value, str) or not Path(root_value).expanduser().is_absolute():
        raise ValueError("cambrian_vqa root must be an absolute directory")
    root = Path(root_value).expanduser().resolve()
    annotation = source_path(root, spec.get("annotation"))
    image_root = source_path(root, spec.get("image_root"))
    directory = image_root / source
    marker = directory / MARKER
    if directory.is_symlink() or not directory.is_dir() or not marker.is_file():
        raise ValueError(f"{source}: extraction is incomplete; missing safe completion marker: {marker}")
    revision, digest = spec.get("revision"), spec.get("extraction_sha256")
    if (not isinstance(revision, str) or not revision or not isinstance(digest, str)
            or not re.fullmatch(r"[a-f0-9]{64}", digest)):
        raise ValueError(f"{source}: registry must pin revision and extraction_sha256")
    completed = json.loads(marker.read_text())
    if completed.get("revision") != revision or completed.get("sha256") != digest:
        raise ValueError(f"{source}: completion marker differs from the registered archive")
    return annotation, image_root


def normalized_row(row):
    conversations = row.get("conversations")
    if not isinstance(conversations, list) or any(
        not isinstance(turn, dict) or not isinstance(turn.get("value"), str) for turn in conversations
    ):
        return None
    normalized = dict(row)
    normalized["conversations"] = [dict(turn, value=turn["value"].replace("<image>\n", "")
                                        .replace("\n<image>", "").replace("<image>", ""))
                                   for turn in conversations]
    return normalized


def sample_group(requests, tokenizer, cfg):
    """Scan a shared annotation once, with independent deterministic QA reservoirs."""
    if cfg.qa_answer_window < 9:
        raise ValueError("Cambrian's 1-8 token answers need an answer window of at least 9 including EOS")
    excluded = set(PROBE_HASHES.read_text().splitlines())
    states = {}
    locations = set()
    for name, spec, limit in requests:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("dataset sample limit must be an integer >= 0")
        annotation, image_root = checked_source(spec)
        locations.add((annotation, image_root))
        source = spec["source"]
        if source in states:
            raise ValueError(f"Cambrian source selected twice: {source}")
        seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") ^ cfg.seed
        stats = {"dataset": name, "source": source, "annotation": str(annotation), "rows": 0,
                 "invalid_rows": 0, "probe_excluded_rows": 0, "pairs": 0, "filtered_pairs": 0,
                 "duplicate_pairs": 0, "eligible": 0, "selected": 0}
        states[source] = {"name": name, "limit": limit, "records": [], "seen": set(),
                          "rng": random.Random(seed), "stats": stats}
    if len(locations) != 1:
        raise ValueError("Cambrian group must share annotation and image root")
    annotation, image_root = locations.pop()
    scanned = 0
    for line_index, row in enumerate(iter_annotations(annotation)):
        scanned += 1
        image = row.get("image")
        if not isinstance(image, str) or image.split("/", 1)[0] not in states:
            continue
        source = image.split("/", 1)[0]
        state = states[source]
        stats = state["stats"]
        stats["rows"] += 1
        relative = PurePosixPath(image)
        if relative.is_absolute() or ".." in relative.parts or len(relative.parts) < 2:
            raise ValueError(f"unsafe Cambrian image path: {image!r}")
        normalized = normalized_row(row)
        if normalized is None:
            stats["invalid_rows"] += 1
            continue
        serialized = (json.dumps(normalized, ensure_ascii=False) + "\n").encode()
        if hashlib.sha1(serialized).hexdigest() in excluded:
            stats["probe_excluded_rows"] += 1
            continue
        conversations = normalized["conversations"]
        for turn_index, (human, assistant) in enumerate(zip(conversations, conversations[1:])):
            if human.get("from") != "human" or assistant.get("from") != "gpt":
                continue
            stats["pairs"] += 1
            question = SHORT_CUE.sub("", IMAGE_TAG.sub("", human["value"])).strip()
            answer = assistant["value"].strip()
            if not question or not answer or len(answer.split()) > 8:
                stats["filtered_pairs"] += 1
                continue
            span = answer_span(tokenizer, question, answer)
            if (span is None or not 1 <= span["answer_tok_end"] - span["answer_tok_start"] <= 8
                    or span["n_content_tokens"] + 1 > cfg.text_canvas):
                stats["filtered_pairs"] += 1
                continue
            pair_key = (image, question, answer)
            if pair_key in state["seen"]:
                stats["duplicate_pairs"] += 1
                continue
            state["seen"].add(pair_key)
            stats["eligible"] += 1
            position = len(state["records"])
            if state["limit"] and position >= state["limit"]:
                position = state["rng"].randrange(stats["eligible"])
                if position >= state["limit"]:
                    continue
            sample_id = f"{source}:{line_index}:{turn_index}"
            metadata = {"source": source, "sample_id": sample_id, "original_id": row.get("id"),
                        "original_line": line_index, "turn_index": turn_index, "image": image,
                        "question": question, "answer": answer, "qa_window": cfg.qa_answer_window,
                        **{key: value for key, value in span.items() if key != "caption"}}
            record = ImageCaption(state["name"], sample_id, source_path(image_root, image), span["caption"], metadata)
            if position == len(state["records"]):
                state["records"].append(record)
            else:
                state["records"][position] = record
    results = {}
    for state in states.values():
        records, stats = state["records"], state["stats"]
        if not records or (state["limit"] and len(records) < state["limit"]):
            raise ValueError(f"{state['name']}: requested {state['limit'] or 'all'} QA pairs, only {len(records)} available")
        state["rng"].shuffle(records)
        stats.update(selected=len(records), scanned_rows=scanned)
        results[state["name"]] = records, stats
    return results
