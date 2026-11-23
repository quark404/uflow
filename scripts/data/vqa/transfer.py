"""Publish completed owned JFS LMDBs into fresh per-dataset bucket directories."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

from scripts.data.trajectory.publish import copy_file, digest, file_stat
from scripts.data.vqa.pretrain.download import write_json
from scripts.data.vqa.media_groups import GROUPS, classify, media_group, partition
from juice.dataloader.vqa.adapters.lmdb_vqa import COMPONENTS, checked_source, read_episode
from juice.dataloader.common.lmdb_reader import ImageReader, LMDBImage


SOURCE_ROOT = Path("/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data")
BUCKET_ROOT = Path("/horizon-bucket/robot_lab/users/yaoting.huang-labs")


def within(path, root, *, exists):
    path = Path(path)
    resolved = path.resolve(strict=exists)
    if not path.is_absolute() or path != resolved or not resolved.is_relative_to(root):
        raise ValueError(f"path must be canonical and inside {root}: {path}")
    return resolved


def validate_plan(plan):
    if plan.get("format") != "uflow_lmdb_bucket_transfer_plan_v1" or not plan.get("jobs"):
        raise ValueError("invalid or empty LMDB transfer plan")
    def identities(job):
        family = job["family"]
        if not family or family in {".", ".."} or Path(family).name != family:
            raise ValueError("invalid dataset directory name")
        source, target = job["source_spec"], job["target_spec"]
        source_root = within(source["root"], SOURCE_ROOT, exists=True)
        target_root = within(target["root"], BUCKET_ROOT / family, exists=False)
        if source != dict(target, root=source["root"]):
            raise ValueError("transfer must preserve all source semantics except root")
        for spec in (source, target):
            if spec["split"] not in {"train", "review", "validation", "test"}:
                raise ValueError("unsupported source split")
        return (str(source_root), source["split"]), (str(target_root), target["split"])

    seen_sources, seen_targets = set(), set()
    with ThreadPoolExecutor(max_workers=min(8, len(plan["jobs"]))) as executor:
        for source_identity, target_identity in executor.map(identities, plan["jobs"]):
            if source_identity in seen_sources or target_identity in seen_targets:
                raise ValueError("duplicate source or destination")
            seen_sources.add(source_identity)
            seen_targets.add(target_identity)


def create_json(path, value):
    with path.open("x", encoding="utf-8") as destination:
        destination.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def transfer_one(job, bandwidth_kib, evidence):
    source_spec, target_spec = job["source_spec"], job["target_spec"]
    source, marker = checked_source(source_spec, training=False)
    marker_path = source / "COMPLETED.json"
    if digest(marker_path) != job["marker_sha256"]:
        raise ValueError(f"source completion marker changed: {source}")
    if marker["images"] != job["images"] or marker["questions"] != job["pairs"]:
        raise ValueError(f"source counts differ from plan: {source}")
    group, indices = classify(source_spec, marker)
    if group is None:
        identity = hashlib.sha256(str(source).encode()).hexdigest()[:24]
        members = partition(source_spec, marker, indices, evidence / "partitioned" / job["family"] / identity)
    else:
        members = [(group, source_spec, marker)]
    results = []
    for group, child, completed in members:
        base = BUCKET_ROOT / job["family"]
        relative = Path(target_spec["root"]).relative_to(base)
        if relative.parts[0] in GROUPS:
            if relative.parts[0] != group:
                raise ValueError("declared target image group differs from source")
            child_target = target_spec
        else:
            child_target = dict(target_spec, root=str(base / group / relative))
        child_job = dict(job, source_spec=child, target_spec=child_target,
                         images=completed["images"], pairs=completed["questions"],
                         marker_sha256=(job["marker_sha256"] if child == source_spec else
                                        digest(Path(child["root"]) / child["split"] / "COMPLETED.json")))
        if len(members) > 1:
            child_job["name"] += "_" + group
        results.append(copy_one(child_job, bandwidth_kib))
    return results


def copy_one(job, bandwidth_kib, *, reservation=None):
    source_spec, target_spec = job["source_spec"], job["target_spec"]
    source, marker = checked_source(source_spec, training=False)
    marker_path = source / "COMPLETED.json"
    marker_payload = marker_path.read_bytes()
    if hashlib.sha256(marker_payload).hexdigest() != job["marker_sha256"] or json.loads(marker_payload) != marker:
        raise ValueError(f"source completion marker changed: {source}")
    if marker["images"] != job["images"] or marker["questions"] != job["pairs"]:
        raise ValueError(f"source counts differ from plan: {source}")
    destination = Path(target_spec["root"]) / target_spec["split"]
    files = [f"{component}/data.mdb" for component in COMPONENTS]
    source_stats = {}
    for relative in files:
        path = within(source / relative, SOURCE_ROOT, exists=True)
        source_stats[relative] = file_stat(path)
    if reservation is None:
        destination.mkdir(parents=True, exist_ok=False)
    else:
        reservation = within(reservation, SOURCE_ROOT, exists=True)
        claim = json.loads(reservation.read_text())
        if (claim.get("destination") != str(destination) or claim.get("name") != job["name"]
                or claim.get("marker_sha256") != job["marker_sha256"]):
            raise ValueError("reservation does not match the frozen transfer job")
        if not destination.is_dir() or any(destination.iterdir()):
            raise FileExistsError("reserved destination must still be empty; never reuse partial data")
        create_json(reservation.with_suffix(".started.json"), {"pid": os.getpid()})
    deadline = time.monotonic() + 7200
    verified = []
    for relative in files:
        original, copied = source / relative, destination / relative
        expected = marker["files"][relative]
        copied.parent.mkdir(exist_ok=False)
        checksum = copy_file(original, copied, bandwidth_kib=bandwidth_kib, deadline=deadline)
        if file_stat(original) != source_stats[relative] or source_stats[relative][0] != expected["bytes"]:
            raise ValueError(f"source changed during transfer: {original}")
        if "sha256" in expected and checksum != expected["sha256"]:
            raise ValueError(f"source SHA256 differs from completion marker: {original}")
        if copied.stat().st_size != expected["bytes"] or digest(copied) != checksum:
            raise ValueError(f"copy size/SHA256 differs: {copied}")
        verified.append({"file": relative, "bytes": expected["bytes"], "sha256": checksum})
    with ImageReader() as reader:
        entry, pairs, image, frames = read_episode(reader, destination, 0, target_spec)
        if media_group(len(image.keys), frames is not None) not in destination.relative_to(
                BUCKET_ROOT / job["family"]).parts[:1]:
            raise ValueError("copied sample does not match the target media directory")
        for key in image.keys[:2]:
            with reader.read(LMDBImage(image.directory, (key,))) as decoded:
                if min(decoded.size) < 1:
                    raise ValueError("empty decoded image")
    for relative, expected in source_stats.items():
        if file_stat(source / relative) != expected:
            raise ValueError(f"source changed during transfer: {source / relative}")
    if marker_path.read_bytes() != marker_payload:
        raise ValueError(f"source completion marker changed during transfer: {source}")
    copied_marker = destination / "COMPLETED.json"
    with copied_marker.open("xb") as stream:
        stream.write(marker_payload)
    if copied_marker.read_bytes() != marker_payload:
        raise ValueError(f"copied completion marker differs: {destination}")
    checked_source(target_spec, training=False)
    return {"family": job["family"], "name": job["name"], "source_spec": source_spec,
            "target_spec": target_spec, "images": job["images"], "pairs": job["pairs"],
            "files": verified, "marker_sha256": job["marker_sha256"],
            "sampled_image_group": {"index": 0, "image_count": len(image.keys),
                                    "individual_images_decoded": min(2, len(image.keys))}}


def publish_family(family, jobs, results, plan):
    root = BUCKET_ROOT / family
    counts = Counter()
    members = []
    original = {
        job["name"]: job.get("member", {
            "family": family, "spec": job["source_spec"],
            "kind": "caption" if job["source_spec"]["adapter"] == "lmdb_caption" else "vqa",
            "images": job["images"], "pairs": job["pairs"],
        }) for job in jobs
    }
    for result in results:
        name = result["name"]
        origin = original.get(name)
        if origin is None:
            origin = original[name.rsplit("_images_", 1)[0]]
        member = dict(origin, spec=result["target_spec"], marker_sha256=result["marker_sha256"],
                      images=result["images"], pairs=result["pairs"])
        members.append(member)
        counts[f'{member["kind"]}_{member["spec"]["split"]}_pairs'] += member["pairs"]
    collection = {"format": "canonical_image_text_lmdb_v1",
                  "updated_at": datetime.now(timezone.utc).isoformat(),
                  "state": "completed_transfer_snapshot", "training_ready": False,
                  "families": {family: {"members": members, "counts": dict(counts)}},
                  "policy": "Immutable copied snapshot, not training approval; usage and image policies preserved."}
    create_json(root / "collection.json", collection)
    create_json(root / "dataset_info.json",
                {"version": 1, "datasets": {result["name"]: result["target_spec"] for result in results}})
    create_json(root / "TRANSFER_COMPLETED.json", {
        "format": "uflow_dataset_bucket_transfer_v1", "status": "complete",
        "completed_at": datetime.now(timezone.utc).isoformat(), "family": family,
        "scope": plan["scope"], "source_snapshot": plan["source_snapshot"],
        "source_members": len(jobs), "published_members": len(results),
        "data_bytes": sum(item["bytes"] for result in results for item in result["files"]),
        "source_preserved": True, "training_performed": False,
        "evidence": plan["evidence"], "files_report": str(Path(plan["evidence"]) / "verified.jsonl")})


def transfer(plan_path, *, workers=2, bandwidth_kib=65536):
    if not 1 <= workers <= 4 or bandwidth_kib <= 0:
        raise ValueError("use 1–4 workers and positive per-worker bandwidth")
    plan_path = within(plan_path, SOURCE_ROOT, exists=True)
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    validate_plan(plan)
    evidence = within(plan["evidence"], SOURCE_ROOT, exists=True)
    families = list(dict.fromkeys(job["family"] for job in plan["jobs"]))
    if any((BUCKET_ROOT / family).exists() for family in families):
        raise FileExistsError("dataset destination already exists; never reuse an existing or interrupted directory")
    status_path = evidence / "status.json"
    if status_path.exists():
        raise FileExistsError("transfer evidence already exists; do not start a duplicate publisher")
    started = time.monotonic()
    status = {"status": "running", "pid": os.getpid(), "plan": str(plan_path),
              "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
              "total_members": len(plan["jobs"]), "completed_members": 0, "verified_bytes": 0,
              "workers": workers, "bandwidth_kib_per_worker": bandwidth_kib, "families": {}}

    def progress():
        status["updated_at"] = datetime.now(timezone.utc).isoformat()
        status["elapsed_seconds"] = time.monotonic() - started
        write_json(status_path, status)
        print(json.dumps(status, ensure_ascii=False), flush=True)

    progress()
    try:
        for family in families:
            (BUCKET_ROOT / family).mkdir(exist_ok=False)
        for family in families:
            jobs = [job for job in plan["jobs"] if job["family"] == family]
            state = {"status": "copying", "total_members": len(jobs), "completed_members": 0}
            status["families"][family] = state
            progress()
            results = []
            executor = ThreadPoolExecutor(max_workers=workers)
            try:
                for children in executor.map(lambda job: transfer_one(job, bandwidth_kib, evidence), jobs):
                    for result in children:
                        with (evidence / "verified.jsonl").open("a", encoding="utf-8") as receipt:
                            receipt.write(json.dumps(result, ensure_ascii=False) + "\n")
                        results.append(result)
                        status["verified_bytes"] += sum(item["bytes"] for item in result["files"])
                    state["completed_members"] += 1
                    status["completed_members"] += 1
                    progress()
            finally:
                executor.shutdown(wait=True, cancel_futures=True)
            publish_family(family, jobs, results, plan)
            state["status"] = "complete"
            progress()
        status["status"] = "complete"
    except BaseException as error:
        status.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        progress()
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--bandwidth-kib", type=int, default=65536)
    args = parser.parse_args(argv)
    transfer(args.plan, workers=args.workers, bandwidth_kib=args.bandwidth_kib)


if __name__ == "__main__":
    main()
