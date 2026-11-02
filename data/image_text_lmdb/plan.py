"""Freeze dataset families independently of download batches and storage shards."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from data.juice_pretrain_vqa.download import ALLOWED_ROOT, write_json
from juice.data.adapters.lmdb_vqa import checked_source
from juice.data.catalog import load_inventory


FAMILIES = {
    "BLIP3o-Pretrain-Long-Caption": ("blip3o_long_caption", "BLIP3o Long Caption", "caption", "tar_caption"),
    "BLIP3o-Pretrain-Short-Caption": ("blip3o_short_caption", "BLIP3o Short Caption", "caption", "tar_caption"),
    "BLIP3o-Pretrain-JourneyDB": ("journeydb", "BLIP3o JourneyDB", "caption", "tar_caption"),
    "pixelprose_caption": ("pixelprose", "PixelProse", "caption", "pixelprose"),
    "visualwebinstruct_verified": ("visualwebinstruct", "VisualWebInstruct-verified", "vqa", "parquet"),
    "docmatix_train_subset": ("docmatix", "Docmatix (selected train subset)", "vqa", "parquet"),
    "sat_spatial_train": ("sat", "SAT-v2", "vqa", "parquet"),
    "infovqa": ("infovqa", "InfographicVQA", "vqa", "parquet"),
    "dalle3": ("dalle3", "DALL-E 3", "caption", "parquet"),
    "blip3o_60k_media": ("blip3o_60k", "BLIP3o-60k (downloaded subsets)", "caption", "tar_caption"),
}


def checked_path(path):
    original = Path(path).expanduser().absolute()
    resolved = original.resolve()
    if resolved != original or not resolved.is_relative_to(ALLOWED_ROOT.resolve()):
        raise ValueError(f"only self-owned JFS paths without symlink aliases are allowed: {path}")
    return resolved


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def job_for(root, entries, family, kind, reader, *, subset=None):
    split = "review" if any(entry.get("usage") == "review_only" for entry in entries) else "train"
    inputs = [{"root": str(root), "entry": entry} for entry in entries]
    identity = digest({"family": family, "kind": kind, "inputs": inputs, "reader": reader})[:24]
    return {"id": identity, "family": family, "kind": kind, "reader": reader,
            "raw_source": entries[0]["source"], "subset": subset or entries[0].get("split", "train"),
            "split": split, "usage": "review_only" if split == "review" else "not_selected",
            "inputs": inputs}


def build_plan(inventory_path, expansion_root, output_root):
    inventory = load_inventory(inventory_path)
    roots = [checked_path(inventory["raw_collections"][name]["root"])
             for name in ["juice_pretrain", "public_vqa_expansion", "public_media_expansion"]]
    roots += [checked_path(Path(expansion_root) / name) for name in ["caption", "general_vqa", "embodied_vqa"]]
    families, jobs, excluded, seen = {}, [], Counter(), set()
    for root in roots:
        grouped = defaultdict(list)
        manifest = json.loads((root / "download_manifest.json").read_text())
        for entry in manifest["files"]:
            grouped[entry["source"]].append(entry)
        for source, entries in grouped.items():
            if source in FAMILIES:
                family, label, kind, reader = FAMILIES[source]
                families[family] = {"name": label, "raw_sources": [source]}
                for entry in entries:
                    allowed_split = entry.get("split") in {"train", "train_static"} or (
                        source == "blip3o_60k_media" and entry.get("split") == "upstream_sft_candidate")
                    if not allowed_split or not entry["filename"].endswith((".tar", ".parquet")):
                        excluded[f"{source}:{entry.get('split')}"] += 1
                        continue
                    identity = (family, entry.get("sha256") or entry.get("git_blob"), entry["bytes"])
                    if identity[1] and identity in seen:
                        excluded[f"{source}:duplicate_input_checksum"] += 1
                        continue
                    seen.add(identity)
                    subset = entry["filename"].split("/")[0] if source == "pixelprose_caption" else entry.get("split")
                    jobs.append(job_for(root, [entry], family, kind, reader, subset=subset))
            elif source == "coco2014":
                families["coco2014"] = {"name": "COCO 2014", "raw_sources": [source]}
                ordered = [next(entry for entry in entries if entry["filename"] == name)
                           for name in ["annotations_trainval2014.zip", "train2014.zip"]]
                jobs.append(job_for(root, ordered, "coco2014", "caption", "coco"))
            elif source == "robopoint_synthetic_train":
                families["robopoint"] = {"name": "RoboPoint (synthetic object/region subsets)", "raw_sources": [source]}
                annotation = next(entry for entry in entries if entry["filename"] == "robopoint_1432k.json")
                for prefix in ["object_ref", "region_ref"]:
                    parts = sorted((entry for entry in entries if entry["filename"].startswith(f"images/{prefix}.tar.gz.part_")),
                                   key=lambda entry: entry["filename"])
                    if len(parts) != 3:
                        raise ValueError(f"expected three media parts: {prefix}")
                    jobs.append(job_for(root, [annotation, *parts], "robopoint", "vqa", "robopoint", subset=prefix))
            else:
                excluded[f"{source}:metadata_only_or_evaluation"] += len(entries)
    existing = []
    cambrian = checked_path(inventory["derived_collections"]["cambrian_lmdb_v1"]["root"])
    families["cambrian7m"] = {"name": "Cambrian-7M", "raw_sources": ["Cambrian7M.jsonl"],
                              "policy": "Group existing sub-sources; reference JFS LMDBs without recopying or merging review into train."}
    for kind, directory in [("vqa", "vqa"), ("caption", "caption_lmdb")]:
        for marker_path in sorted((cambrian / directory).glob("*/*/COMPLETED.json")):
            marker = json.loads(marker_path.read_text())
            spec = {"adapter": f"lmdb_{kind}", "root": str(checked_path(marker_path.parent.parent)),
                    "source": marker["dataset"], "split": marker["split"], "format": marker["format"],
                    "usage": marker.get("usage", "not_selected")}
            checked_source(spec, training=False)
            existing.append({"family": "cambrian7m", "kind": kind, "subset": marker_path.parent.parent.name,
                             "spec": spec, "marker_sha256": hashlib.sha256(marker_path.read_bytes()).hexdigest()})
    if not jobs or not existing:
        raise ValueError("conversion plan must include new raw data and the existing Cambrian collection")
    plan = {"version": 1, "root": str(checked_path(output_root)), "families": families, "jobs": jobs,
            "existing_members": existing, "excluded_files": dict(excluded),
            "policy": "JFS-only. Train files only; existing review stays review. Preserve source/subset provenance. No training configuration/catalog edits.",
            "not_converted": {
                "scienceqa_official_annotations": "Reuse Cambrian ScienceQA LMDB; official annotations retained as supplements, not another duplicate image dataset.",
                "pixmo_datacomp_lvis_objects365": "Missing media or requires separate structured-task adaptation; not image-text pairs ready for conversion.",
                "cambrian_pending_media": "Train/test provenance not cleared; paused downloads are not restarted.",
                "evaluation_and_held_out": "Never converted into this training-candidate collection."}}
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("data/dataset_info.json"))
    parser.add_argument("--expansion-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = build_plan(args.inventory, args.expansion_root, args.output_root)
    root = checked_path(plan["root"])
    if any(root.is_relative_to(Path(item["root"])) or Path(item["root"]).is_relative_to(root)
           for job in plan["jobs"] for item in job["inputs"]):
        parser.error("raw and derived roots must be separate")
    root.mkdir(parents=True, exist_ok=True)
    path = root / "conversion_plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        parser.error("frozen plan exists with different content; use a new collection version")
    write_json(path, plan)
    print(json.dumps({"plan": str(path), "families": len(plan["families"]), "jobs": len(plan["jobs"]),
                      "reused_members": len(plan["existing_members"]), "sha256": digest(plan)}))


if __name__ == "__main__":
    main()
