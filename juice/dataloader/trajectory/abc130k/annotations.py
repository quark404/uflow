"""Read-only WAM sidecars; no frame-ratio rescaling or instruction replacement."""

import hashlib
import json
import os
from pathlib import Path
import stat

import numpy as np

from juice.dataloader.trajectory.common.schema import LanguageSegment
from juice.dataloader.trajectory.common.language import require_english_text


def annotation_config(source):
    config = source.get("annotations")
    if config is None:
        return None
    if (not isinstance(config, dict) or set(config) - {"format", "root", "on_error", "language"}
            or config.get("format") != "abc130k_wam_v2"
            or config.get("on_error", "skip") not in ("skip", "raise")):
        raise ValueError("ABC annotations require format=abc130k_wam_v2 and on_error=skip/raise")
    if config.get("language", "en") != "en":
        raise ValueError("ABC WAM tasks are English-only; annotations.language must be en")
    if not isinstance(config.get("root"), str) or not Path(config["root"]).is_absolute():
        raise ValueError("annotation root must be an absolute path")
    if not Path(config["root"]).is_dir():
        raise ValueError("annotation root does not exist")
    return dict(config)


def annotation_path(root, reference):
    prefix = reference.task + "_"
    if not reference.uuid.startswith(prefix + "episode_"):
        raise ValueError("ABC annotation identity must be task_episode_UUID")
    episode_name = reference.uuid[len(prefix):]
    pack = Path(reference.path)
    components = (reference.task, pack.name, episode_name)
    if (any(not component or Path(component).name != component or component in (".", "..") for component in components)
            or pack.parent.name != reference.task or not pack.name.startswith("chunk_")):
        raise ValueError("ABC annotation task/chunk identity disagrees with the pack")
    return Path(root).joinpath(*components, "episode_annotation.json")


def annotation_file_signature(info):
    return [info.st_mode, info.st_size, info.st_mtime_ns, info.st_ino] if info is not None else None


def immutable_annotation_path(path):
    normalized = Path(os.path.normpath(path))
    if not normalized.is_absolute() or not normalized.is_relative_to("/horizon-bucket"):
        return False
    return normalized.resolve().is_relative_to("/horizon-bucket")


def check_annotation_snapshot(metadata):
    report = metadata.get("language_annotation", {})
    if "file_signature" not in report:
        return
    origin = Path(os.path.normpath(report["origin"]))
    if (report.get("immutable_origin") is True and origin.is_absolute()
            and origin.is_relative_to("/horizon-bucket")):
        return
    try:
        info = origin.stat()
    except (FileNotFoundError, NotADirectoryError):
        info = None
    if annotation_file_signature(info) != report["file_signature"]:
        raise ValueError("language annotations changed since task construction; rebuild the loader")
    expected = report.get("sha256")
    if expected is not None:
        try:
            with origin.open("rb") as handle:
                actual = hashlib.sha256(handle.read(8 * 1024 * 1024 + 1)).hexdigest()
        except OSError as error:
            raise ValueError("language annotations changed since task construction; rebuild the loader") from error
        if actual != expected:
            raise ValueError("language annotations changed since task construction; rebuild the loader")


def integer_pair(value, field):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(number) is not int for number in value) or value[0] >= value[1]):
        raise ValueError(f"{field} must be a strictly increasing integer pair")
    return value


def align_annotation(document, reference, timestamps, origin):
    info = document.get("meta_information", {})
    if info.get("schema_name") != "episode_annotation" or info.get("schema_version") != "2.0.0":
        raise ValueError("unsupported WAM annotation schema")
    records = document.get("episode_records")
    if not isinstance(records, list) or len(records) != 1 or not isinstance(records[0], dict):
        raise ValueError("exactly one episode record required")
    record = records[0]
    if record.get("task_name") != reference.task or f'{record.get("task_name")}_{record.get("episode_name")}' != reference.uuid:
        raise ValueError("annotation episode identity mismatch")
    source = record.get("data_source")
    if (not isinstance(source, str) or not Path(source).is_absolute()
            or (Path(source) != Path(reference.path) and Path(source).resolve() != Path(reference.path).resolve())):
        raise ValueError("annotation source pack mismatch")
    if (reference.split not in Path(source).parts
            or any(split in Path(source).parts for split in {"train", "val", "test"} - {reference.split})):
        raise ValueError("annotation split mismatch")
    if record.get("stream") != "camera.top.rgb":
        raise ValueError("ABC annotations must describe the primary top camera")
    if "global_task_instruction" in record:
        require_english_text(record["global_task_instruction"], "WAM global instruction")
    timestamps = np.asarray(timestamps)
    if (timestamps.shape != (reference.length,) or timestamps.dtype.kind != "i"
            or (timestamps <= 0).any() or not (np.diff(timestamps) > 0).all()):
        raise ValueError("strictly increasing integer nanosecond timestamps required")
    segments = record.get("subtask_segments")
    if not isinstance(segments, list):
        raise ValueError("subtask_segments must be a list")
    result, previous_end, previous_time = [], 0, 0
    for raw in segments:
        start, end = integer_pair(raw.get("index_range"), "index_range")
        time_start, time_end = integer_pair(raw.get("time_range"), "time_range")
        if not previous_end <= start < end <= reference.length or time_start < previous_time:
            raise ValueError("overlapping or out-of-range annotation segments")
        if int(timestamps[start]) != time_start:
            raise ValueError("annotation start does not exactly match retained timestamps")
        if end < reference.length:
            if int(timestamps[end]) != time_end:
                raise ValueError("annotation end does not exactly match retained timestamps")
        elif not int(timestamps[-1]) < time_end <= int(timestamps[-1]) + 100_000_000:
            raise ValueError("invalid exclusive episode-end timestamp")
        grounding = raw.get("keyframe_grounding", {})
        frame, timestamp = grounding.get("source_frame_index"), grounding.get("timestamp_ns")
        if frame is not None or timestamp is not None:
            if (type(frame) is not int or type(timestamp) is not int
                    or not start <= frame < end or int(timestamps[frame]) != timestamp):
                raise ValueError("keyframe does not exactly match the retained time axis")
        previous_end, previous_time = end, time_end
        variants = raw.get("instruction_variants", {}).get("en", [])
        if not isinstance(variants, list) or any(not isinstance(text, str) for text in variants):
            raise ValueError("English instruction variants must be a text list")
        variants = tuple(dict.fromkeys(text.strip() for text in variants
                                      if text.strip().lower() not in ("", "none", "null", "blank", "unknown")))
        if not variants:
            continue
        for text in variants:
            require_english_text(text, "WAM English subtask")
        result.append(LanguageSegment(start, end, variants[0], variants, origin=origin, metadata={
            "segment_id": raw.get("segment_id") if type(raw.get("segment_id")) is int else None,
            "time_range_ns": [time_start, time_end], "index_range": [start, end],
            "keyframe_grounding": {"source_frame_index": frame, "timestamp_ns": timestamp},
            "model_generated": True,
        }))
    return tuple(result), {"status": "aligned" if result else "empty", "origin": origin,
                          "language": "en", "text_policy": "english_only_v1_no_fallback",
                          "schema_version": info["schema_version"], "model": info.get("vlm_models_info", {}),
                          "alignment": "exact_retained_index_and_timestamp_half_open",
                          "segments": len(result), "raw_segments": len(segments),
                          "covered_steps": sum(segment.end_step_exclusive - segment.start_step for segment in result),
                          "human_verified": False}


def attach_annotations(episode, config, read_timestamps):
    if config is None:
        return
    require_english_text(episode.instruction, "ABC episode instruction")
    episode.language_segments = ()
    try:
        path = annotation_path(config["root"], episode.ref)
        try:
            info = path.stat()
        except (FileNotFoundError, NotADirectoryError):
            info = None
        if info is None or not stat.S_ISREG(info.st_mode):
            episode.metadata["language_annotation"] = {"status": "missing", "origin": str(path),
                                                       "file_signature": annotation_file_signature(info),
                                                       "immutable_origin": immutable_annotation_path(path)}
            return
        limit = 8 * 1024 * 1024
        if info.st_size > limit:
            raise ValueError("oversized annotation JSON")
        with path.open("rb") as handle:
            payload = handle.read(limit + 1)
        if len(payload) > limit:
            raise ValueError("oversized annotation JSON")
        document = json.loads(payload)
        segments, report = align_annotation(document, episode.ref, read_timestamps(), str(path))
        report["sha256"] = hashlib.sha256(payload).hexdigest()
        report["file_signature"] = annotation_file_signature(info)
        report["immutable_origin"] = immutable_annotation_path(path)
        episode.language_segments = segments
        episode.metadata["language_annotation"] = report
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as error:
        if config.get("on_error", "skip") == "raise":
            raise ValueError(f"invalid ABC WAM annotation for {episode.ref.uuid}: {error}") from error
        episode.metadata["language_annotation"] = {"status": "rejected", "root": config["root"], "reason": str(error)}
