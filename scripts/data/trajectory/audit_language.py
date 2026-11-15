"""Bounded read-only audit of episode, clip and temporally annotated language."""

import argparse
from collections import Counter
from datetime import datetime
import json
from numbers import Integral
from pathlib import Path
import re

import numpy as np

from juice.dataloader.trajectory.collection import collection_sources, write_report
from juice.dataloader.trajectory.common.schema import make_adapter


LANGUAGE_FIELD = re.compile(r"instruction|sub_?task|skill|caption|language|annotation|action_config|segment", re.I)
BLANK_TEXT = frozenset(("", "none", "null", "blank", "nan"))


def text_variants(value):
    if isinstance(value, str):
        return [value.strip()] if value.strip().lower() not in BLANK_TEXT else []
    if isinstance(value, (list, tuple)):
        return [text for item in value if isinstance(item, str) for text in text_variants(item)]
    return []


def describe_annotation(value, length, field):
    field = field.rsplit("::", 1)[-1].rsplit("/", 1)[-1].rsplit(".", 1)[-1]
    if value is None:
        return {"kind": "missing", "nonempty": False}
    if isinstance(value, np.ndarray):
        if value.ndim == 1 and value.dtype.kind in "OUS":
            value = value.tolist()
        else:
            return {"kind": "numeric_metadata", "shape": list(value.shape), "nonempty": False}
    if isinstance(value, str):
        texts = text_variants(value)
        return {"kind": "scalar_text", "nonempty": bool(texts), "example": texts[0][:400] if texts else ""}
    if isinstance(value, (list, tuple)):
        if not value:
            return {"kind": "empty_list", "nonempty": False}
        if all(isinstance(item, (list, tuple)) and len(item) == 2
               and isinstance(item[0], Integral) and not isinstance(item[0], bool) for item in value):
            ends = [int(item[0]) for item in value]
            meaningful = [(int(end), text_variants(text)) for end, text in value if text_variants(text)]
            return {"kind": "end_step_tags", "nonempty": bool(meaningful), "segments": len(value),
                    "nonempty_segments": len(meaningful), "first_end": ends[0], "last_end": ends[-1],
                    "strictly_increasing": all(first < second for first, second in zip(ends, ends[1:])),
                    "endpoints_within_retained_length": all(0 <= end <= length for end in ends),
                    "endpoint_convention": "unresolved_do_not_expand_to_frames_yet",
                    "examples": [{"end": end, "text": texts[0][:400], "text_variants": len(texts)}
                                 for end, texts in meaningful[:4]]}
        if all(isinstance(item, dict) and {"start_frame", "end_frame"} <= item.keys() for item in value):
            intervals = []
            for item in value:
                texts = text_variants(item.get("action_text", item.get("text", item.get("description"))))
                if not isinstance(item["start_frame"], Integral) or not isinstance(item["end_frame"], Integral):
                    return {"kind": "unrecognized_frame_intervals", "count": len(value), "nonempty": False}
                intervals.append({"start": int(item["start_frame"]), "end": int(item["end_frame"]),
                                  "text": texts[0][:400] if texts else "", "skill": str(item.get("skill", ""))[:160]})
            meaningful = [item for item in intervals if item["text"]]
            return {"kind": "frame_intervals", "nonempty": bool(meaningful), "segments": len(intervals),
                    "nonempty_segments": len(meaningful), "max_end": max(item["end"] for item in intervals),
                    "intervals_within_retained_length": all(0 <= item["start"] < item["end"] <= length for item in intervals),
                    "timebase": "source_frame_indices_mapping_to_retained_steps_unverified", "examples": meaningful[:4]}
        if all(isinstance(item, str) or isinstance(item, (list, tuple))
               and all(isinstance(text, str) for text in item) for item in value):
            texts = [text_variants(item) for item in value]
            kind = "instruction_variants" if "instruction" in field.lower() else (
                "per_step_text" if len(value) == length else "text_list_without_matching_timeline")
            runs = []
            for step, variants in enumerate(texts):
                if variants and (step == 0 or variants != texts[step - 1]):
                    runs.append({"step": step, "text": variants[0][:400]})
            return {"kind": kind, "nonempty": any(texts), "length": len(value),
                    "nonempty_items": sum(bool(item) for item in texts), "distinct_nonempty_runs": len(runs),
                    "examples": runs[:4]}
        return {"kind": "other_list", "length": len(value), "nonempty": False}
    if isinstance(value, dict):
        return {"kind": "structured_metadata", "keys": sorted(str(key) for key in value), "nonempty": False}
    return {"kind": type(value).__name__, "nonempty": False}


def metadata_language_fields(value, prefix="meta_data"):
    if not isinstance(value, dict):
        return {}
    result = {}
    for key, item in value.items():
        path = f"{prefix}.{key}"
        if isinstance(item, dict):
            result.update(metadata_language_fields(item, path))
        elif LANGUAGE_FIELD.search(str(key)):
            result[path] = item
    return result


def episode_fields(adapter, reference, max_keys=4096):
    meta = Path(reference.path) / "meta"
    prefix = reference.uuid + "/"
    encoded = prefix.encode()
    keys = []
    with adapter.store.environment(meta).begin() as transaction:
        cursor = transaction.cursor()
        found = cursor.set_range(encoded)
        while found and cursor.key().startswith(encoded) and len(keys) < max_keys:
            keys.append(cursor.key().decode()[len(prefix):])
            found = cursor.next()
        truncated = bool(found and cursor.key().startswith(encoded))
    info = adapter.store.get(meta, prefix + "meta_data", optional=True)
    fields = metadata_language_fields(info)
    for key in keys:
        if key != "meta_data" and LANGUAGE_FIELD.search(key):
            fields[f"meta/{key}"] = adapter.store.get(meta, prefix + key)
    header = adapter.read_metadata(reference)
    task_name = header["metadata"].get("task_name")
    for directory in adapter.options.get("instruction_paths", []):
        for identity in dict.fromkeys(identity for identity in (reference.uuid, task_name) if identity):
            for suffix in ("instruction", "subtask"):
                value = adapter.store.get(directory, f"{identity}/{suffix}", optional=True)
                if value is not None:
                    fields[f"external:{directory}::{identity}/{suffix}"] = value
    annotations = {key: describe_annotation(value, reference.length, key) for key, value in fields.items()}
    nonempty = {key: item for key, item in annotations.items() if item["nonempty"]
                and "instruction" not in key.rsplit("::", 1)[-1].rsplit("/", 1)[-1].rsplit(".", 1)[-1].lower()}
    temporal = [item for item in nonempty.values() if item["kind"] in ("end_step_tags", "frame_intervals", "per_step_text")]
    clip = adapter.family == "behavior" and any(
        annotations.get(f"meta/{key}", {}).get("nonempty") for key in ("skill_text", "subtask_text"))
    return {"uuid": reference.uuid, "pack": reference.path, "index_key": reference.key, "length": reference.length,
            "instruction": header["instruction"][:400], "instruction_origin": header["metadata"]["instruction_origin"],
            "meta_key_count": len(keys), "meta_key_scan_truncated": truncated, "meta_keys": keys,
            "annotations": annotations, "has_temporal_text_candidate": bool(temporal),
            "has_per_step_text": any(item["kind"] == "per_step_text" for item in temporal),
            "has_clip_level_subtask": bool(clip),
            "language_target_ready": False, "readiness": "audit_only_no_task_target_or_frame_mapping_created"}


def audit(config_path, evidence_path, output, samples_per_source=2, selected_sources=None):
    if type(samples_per_source) is not int or not 1 <= samples_per_source <= 8:
        raise ValueError("samples_per_source must be between 1 and 8 for a bounded audit")
    _, sources, inventory_hash = collection_sources(config_path, selected_sources)
    evidence = json.loads(Path(evidence_path).read_text())["sources"]
    report = {"checked_at": datetime.now().astimezone().isoformat(), "inventory_sha256": inventory_hash,
              "evidence": str(Path(evidence_path).resolve()), "samples_per_source": samples_per_source,
              "scope": "reused_recorded_train_samples_metadata_and_configured_instruction_lmdb_only",
              "all_episodes_scanned": False, "images_decoded": False, "actions_loaded": False,
              "model_training_run": False, "language_tasks_enabled": False, "sources": {}}
    for source in sources:
        name = source["name"]
        result = {"family": source["options"]["family"], "episodes": [], "errors": []}
        adapter = make_adapter(source["adapter"], source)
        try:
            candidates = evidence[name]["episodes"][:samples_per_source]
            if len(candidates) != samples_per_source:
                raise ValueError("insufficient recorded samples; provide another bounded evidence report")
            for candidate in candidates:
                try:
                    selection = {**source, "split": "train", "paths": [candidate["pack"]],
                                 "max_episodes": 1, "episode_ids": [candidate["uuid"]]}
                    reference = adapter.discover(selection)[0]
                    result["episodes"].append(episode_fields(adapter, reference))
                except Exception as error:
                    result["errors"].append({"uuid": candidate["uuid"], "error": str(error)})
        except Exception as error:
            result["errors"].append({"error": str(error)})
        finally:
            adapter.close()
        result["status"] = "complete" if not result["errors"] and not any(
            episode["meta_key_scan_truncated"] for episode in result["episodes"]) else "incomplete"
        result["summary"] = {"sampled_episodes": len(result["episodes"]),
                             "temporal_text_candidates": sum(episode["has_temporal_text_candidate"] for episode in result["episodes"]),
                             "per_step_text": sum(episode["has_per_step_text"] for episode in result["episodes"]),
                             "clip_level_subtasks": sum(episode["has_clip_level_subtask"] for episode in result["episodes"])}
        report["sources"][name] = result
        write_report(output, report)
        print(json.dumps({"source": name, "status": result["status"], **result["summary"]}), flush=True)
    report["summary"] = {"sources": len(sources), "statuses": dict(Counter(item["status"] for item in report["sources"].values())),
                         "sampled_episodes": sum(item["summary"]["sampled_episodes"] for item in report["sources"].values())}
    write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/trajectory/sources/hwm.yaml")
    parser.add_argument("--evidence", default="outputs/data-check/hwm-native-load-final.json")
    parser.add_argument("--output", default="outputs/data-check/hwm-language/audit.json")
    parser.add_argument("--samples-per-source", type=int, default=2)
    parser.add_argument("--sources", nargs="+")
    args = parser.parse_args()
    report = audit(args.config, args.evidence, args.output, args.samples_per_source, args.sources)
    if report["summary"]["statuses"].get("incomplete"):
        raise SystemExit("Some language audits are incomplete; see errors before drawing coverage conclusions.")


if __name__ == "__main__":
    main()
