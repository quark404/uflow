"""Convert verified JFS inputs into immutable LMDB shards grouped by dataset family."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import time

from PIL import Image

from scripts.data.vqa.plan import checked_path, digest
from scripts.data.vqa.readers import records
from scripts.data.vqa.pretrain.download import write_json
from scripts.data.vqa.pretrain.download_pretrain import destination, receipt_matches
from juice.dataloader.vqa.adapters.lmdb_vqa import COMPONENTS, checked_source, read_episode
from juice.dataloader.common.lmdb_reader import ImageReader, LMDBImage
from juice.dataloader.common.lmdb_writer import Writer


FORMAT = "grouped_image_vqa_v2"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def implementation_signature():
    files = [Path(__file__), Path(__file__).with_name("readers.py"), Path(__file__).with_name("plan.py")]
    return digest({path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files})


def load_receipts(root):
    result = {}
    path = root / "verified_files.jsonl"
    if not path.exists():
        return result
    lines = path.read_bytes().splitlines(keepends=True)
    for position, line in enumerate(lines):
        try:
            receipt = json.loads(line)
        except json.JSONDecodeError:
            if position == len(lines) - 1 and not line.endswith(b"\n"):
                break
            raise
        result[receipt["file"]["relative_path"]] = receipt
    return result


def verified_inputs(job, receipts):
    proofs = []
    for item in job["inputs"]:
        root = checked_path(item["root"])
        entry = item["entry"]
        allowed_split = entry.get("split") in {"train", "train_static"}
        allowed_split |= job["reader"] == "coco" and entry.get("split") == "annotations_train_and_val"
        allowed_split |= (job["family"] == "blip3o_60k" and job["split"] == "review"
                          and entry.get("split") == "upstream_sft_candidate")
        if not allowed_split:
            raise ValueError(f"non-training input is forbidden: {entry['relative_path']}")
        path = destination(root, entry["relative_path"])
        receipt = receipts[str(root)].get(entry["relative_path"])
        if not receipt_matches(path, entry, receipt):
            return None
        if entry.get("sha256") and entry["sha256"] != receipt["sha256"]:
            raise ValueError(f"receipt differs from pinned SHA256: {path}")
        proofs.append({"path": str(path), "bytes": entry["bytes"], "sha256": receipt["sha256"],
                       "mtime_ns": receipt["mtime_ns"], "split": entry.get("split")})
    return proofs


def verify_unchanged(proofs):
    for proof in proofs:
        path = checked_path(proof["path"])
        stat = path.stat()
        if stat.st_size != proof["bytes"] or stat.st_mtime_ns != proof["mtime_ns"]:
            raise ValueError(f"verified input changed: {path}")


def specification(root, job):
    if (job["kind"] not in {"vqa", "caption"} or job["split"] not in {"train", "review"}
            or any(not isinstance(job[key], str) or job[key] in {"", ".", ".."}
                   or Path(job[key]).name != job[key] for key in ["family", "id"])):
        raise ValueError("invalid canonical dataset/shard identity")
    return {"adapter": f"lmdb_{job['kind']}", "source": job["family"],
            "root": str(root / job["family"] / job["kind"] / "shards" / job["id"]),
            "split": job["split"], "usage": job["usage"], "format": FORMAT,
            "image_policy": "reference_grid"}


def checked_record(record):
    if (not record.images or len(record.images) > 512
            or any(not isinstance(image, bytes) or not image for image in record.images)
            or sum(len(image) for image in record.images) > 512 << 20):
        raise ValueError("invalid image count/payload or record exceeds 512 MiB")
    pairs = []
    for pair in record.pairs:
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or any(not isinstance(text, str) or not text.strip() for text in pair)):
            raise ValueError("empty or invalid question/caption/answer")
        pairs.append(tuple(text.strip() for text in pair))
    if not pairs:
        raise ValueError("record has no supervision text")
    shapes = []
    for payload in record.images:
        with Image.open(io.BytesIO(payload)) as image, image.convert("RGB") as decoded:
            shapes.append([decoded.height, decoded.width, 3])
    return pairs, shapes


def convert_job(root, job, proofs, implementation, reuse_implementations=()):
    root = checked_path(root)
    verify_unchanged(proofs)
    spec = specification(root, job)
    parent = checked_path(spec["root"])
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / spec["split"]
    signature = digest({"job": job, "inputs": proofs, "implementation": implementation})
    with (parent / ".conversion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            _, marker = checked_source(spec, training=False)
            previous_implementation = marker.get("implementation")
            previous_signature = digest({"job": job, "inputs": proofs, "implementation": previous_implementation})
            if (previous_implementation not in {implementation, *reuse_implementations}
                    or marker.get("signature") != previous_signature):
                raise ValueError("completed output identity changed; use a new collection version")
            return marker
        staging = parent / ("." + spec["split"] + ".partial")
        staging.mkdir()
        counts = Counter()
        started = time.monotonic()

        def progress(state, **extra):
            write_json(parent / "conversion_status.json", {
                "state": state, "updated_at": now(), "job": job["id"], "family": job["family"],
                "subset": job["subset"], "counts": dict(counts),
                "elapsed_seconds": round(time.monotonic() - started, 2), **extra})

        writer = Writer(staging)
        progress("running")
        try:
            with (staging / "rejected_records.jsonl").open("x") as rejected:
                for record in records(job, [Path(proof["path"]) for proof in proofs]):
                    counts["records_seen"] += 1
                    counts["input_pairs"] += len(record.pairs)
                    try:
                        pairs, shapes = checked_record(record)
                    except (ValueError, OSError, Image.DecompressionBombError) as error:
                        counts["rejected_records"] += 1
                        counts["rejected_pairs"] += len(record.pairs)
                        rejected.write(json.dumps({"record": record.identity,
                            "reason": f"{type(error).__name__}: {error}"}, ensure_ascii=False) + "\n")
                        continue
                    image_hashes = [hashlib.sha256(payload).hexdigest() for payload in record.images]
                    uuid = digest(image_hashes)
                    previous = writer.get("labels", f"{uuid}/question_answer")
                    existing_pairs = previous[0][1] if previous else []
                    known = set(existing_pairs)
                    accepted = []
                    for pair in pairs:
                        if pair in known:
                            counts["duplicate_pairs"] += 1
                        else:
                            known.add(pair)
                            accepted.append(pair)
                    if not previous:
                        cameras = ["image"] if len(record.images) == 1 else [
                            f"reference_{position:03d}" for position in range(len(record.images))]
                        writer.put("index", str(counts["images"]), {"uuid": uuid, "num_steps": 1,
                            "task_name": spec["source"], "source_split": spec["split"],
                            "source_image_id": record.identity})
                        writer.put("meta", f"{uuid}/camera_names", cameras)
                        writer.put("meta", f"{uuid}/image_shape", shapes[0])
                        for camera, payload in zip(cameras, record.images):
                            writer.put("image", f"{uuid}/{camera}/0", payload)
                        metadata = {"sample_kind": job["kind"], "family": job["family"],
                            "subset": job["subset"], "reference_order": list(range(len(record.images))),
                            "image_sha256": image_hashes, "image_shapes": shapes, "records": []}
                        counts["images"] += 1
                        counts["image_payloads"] += len(record.images)
                    else:
                        metadata = writer.get("meta", f"{uuid}/source_metadata")
                    metadata["records"].append({"id": record.identity, "metadata": record.metadata})
                    writer.put("meta", f"{uuid}/source_metadata", metadata, overwrite=bool(previous))
                    writer.put("labels", f"{uuid}/question_answer", [(0, existing_pairs + accepted)], overwrite=bool(previous))
                    counts["questions"] += len(accepted)
                    if job["kind"] == "caption":
                        counts["captions"] += len(accepted)
                    counts["records_written"] += 1
                    if counts["records_seen"] % 256 == 0:
                        writer.commit()
                        progress("running")
            if not counts["images"] or not counts["questions"]:
                raise ValueError("no valid records; refusing to publish an empty shard")
            writer.commit()
            verify_unchanged(proofs)
        except BaseException as error:
            progress("failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            writer.close()
        indices = sorted({0, counts["images"] - 1, counts["images"] // 2})
        with ImageReader() as reader:
            for index in indices:
                _, pairs, image, frames = read_episode(reader, staging, index, spec)
                if not pairs or frames is not None:
                    raise ValueError("image/text round-trip contract failed")
                for key in image.keys:
                    with reader.read(LMDBImage(image.directory, (key,))) as decoded:
                        if decoded.mode != "RGB":
                            raise ValueError("LMDB image round-trip decode failed")
        marker = {"status": "complete", "format": FORMAT, "sample_kind": job["kind"],
            "dataset": spec["source"], "split": spec["split"], "usage": spec["usage"],
            "signature": signature, "implementation": implementation, "completed_at": now(),
            "images": counts["images"], "questions": counts["questions"], "captions": counts["captions"],
            "counts": dict(counts), "inputs": proofs, "family": job["family"], "subset": job["subset"],
            "files": {f"{component}/data.mdb": {"bytes": (staging / component / "data.mdb").stat().st_size}
                      for component in COMPONENTS},
            "validation": {"all_written_images_decoded": True, "roundtrip_records": len(indices)},
            "deduplication": "Exact encoded image groups and QA/caption pairs within this shard only; cross-shard/source dedup remains pending.",
            "training_ready": False}
        write_json(staging / "COMPLETED.json", marker)
        staging.rename(output)
        checked_source(spec, training=False)
        progress("complete", path=str(output))
        return marker


def publish(root, plan, plan_digest, states, markers, implementation, *, finished=False):
    families = {name: {**value, "members": [], "states": {}, "counts": {}} for name, value in plan["families"].items()}
    totals = Counter()
    for job in plan["jobs"]:
        family = families[job["family"]]
        state = states.get(job["id"], {"state": "pending"})["state"]
        family["states"][state] = family["states"].get(state, 0) + 1
        totals[state] += 1
        if job["id"] in markers:
            marker = markers[job["id"]]
            family["members"].append({"kind": job["kind"], "subset": job["subset"], "spec": specification(root, job),
                                       "images": marker["images"], "pairs": marker["questions"],
                                       "rejected_records": marker["counts"].get("rejected_records", 0)})
    for existing in plan["existing_members"]:
        _, marker = checked_source(existing["spec"], training=False)
        marker_path = Path(existing["spec"]["root"]) / existing["spec"]["split"] / "COMPLETED.json"
        if hashlib.sha256(marker_path.read_bytes()).hexdigest() != existing["marker_sha256"]:
            raise ValueError("existing Cambrian completion marker changed")
        families[existing["family"]]["members"].append({**existing, "reused": True,
            "images": marker["images"], "pairs": marker["questions"]})
    for family in families.values():
        counts = Counter()
        for member in family["members"]:
            counts[f"{member['kind']}_{member['spec']['split']}_pairs"] += member["pairs"]
        family["counts"] = dict(counts)
    state = "complete" if totals["complete"] == len(plan["jobs"]) else "incomplete" if finished else "running"
    write_json(root / "collection.json", {"format": "canonical_image_text_lmdb_v1", "updated_at": now(),
        "state": state, "families": families, "training_ready": False,
        "policy": "One logical dataset per family; immutable LMDB shards are storage units, not independent sampling datasets. Existing train/review boundaries retained."})
    write_json(root / "conversion_status.json", {"updated_at": now(), "state": state, "pid": os.getpid(),
        "host": socket.gethostname(), "implementation": implementation, "plan_sha256": plan_digest,
        "job_counts": dict(totals), "jobs": states})
    print(json.dumps({"updated_at": now(), "jobs": dict(totals)}), flush=True)


def run(plan, workers=8, follow=False, reuse_implementations=()):
    root = checked_path(plan["root"])
    root.mkdir(parents=True, exist_ok=True)
    implementation = implementation_signature()
    plan_digest = digest(plan)
    states, markers = {}, {}
    selected = plan["jobs"]
    roots = {item["root"] for job in selected for item in job["inputs"]}
    with (root / ".conversion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous_path = root / "conversion_status.json"
        if previous_path.exists():
            previous = json.loads(previous_path.read_text())
            if (previous.get("plan_sha256") != plan_digest
                    or previous.get("implementation") not in {implementation, *reuse_implementations}):
                raise ValueError("plan/converter changed; use a new collection version")
        by_family = defaultdict(deque)
        for job in selected:
            by_family[job["family"]].append(job)
        pending = deque()
        while any(by_family.values()):
            for queue in by_family.values():
                if queue:
                    pending.append(queue.popleft())
        active, waiting = {}, []
        receipts = {name: load_receipts(checked_path(name)) for name in roots}
        last_refresh = time.monotonic()
        last_report = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while pending or active or waiting:
                if waiting and time.monotonic() - last_refresh >= 60:
                    receipts = {name: load_receipts(checked_path(name)) for name in roots}
                    pending.extend(waiting)
                    waiting = []
                    last_refresh = time.monotonic()
                while pending and len(active) < workers:
                    job = pending.popleft()
                    proofs = verified_inputs(job, receipts)
                    if proofs is None:
                        states[job["id"]] = {"state": "waiting_download", "family": job["family"]}
                        waiting.append(job)
                        continue
                    future = pool.submit(convert_job, root, job, proofs, implementation, reuse_implementations)
                    active[future] = job
                    states[job["id"]] = {"state": "running", "family": job["family"]}
                completed, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED) if active else (set(), set())
                for future in completed:
                    job = active.pop(future)
                    try:
                        markers[job["id"]] = future.result()
                        states[job["id"]] = {"state": "complete", "family": job["family"]}
                    except Exception as error:
                        states[job["id"]] = {"state": "failed", "family": job["family"],
                                              "error": f"{type(error).__name__}: {error}"}
                        print(json.dumps({"job": job["id"], **states[job["id"]]}), flush=True)
                if time.monotonic() - last_report >= 30 or not (pending or active):
                    publish(root, plan, plan_digest, states, markers, implementation)
                    last_report = time.monotonic()
                if not pending and not active and waiting:
                    if not follow:
                        break
                    live = False
                    for job in waiting:
                        for item in job["inputs"]:
                            status_path = Path(item["root"]) / "download_status.json"
                            if status_path.exists():
                                status = json.loads(status_path.read_text())
                                try:
                                    command = Path(f"/proc/{status.get('pid')}/cmdline").read_bytes()
                                    live |= str(item["root"]).encode() in command
                                except FileNotFoundError:
                                    pass
                    if not live:
                        break
                    time.sleep(5)
        publish(root, plan, plan_digest, states, markers, implementation, finished=True)
    return int(any(state["state"] != "complete" for state in states.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--follow-downloads", action="store_true")
    parser.add_argument("--reuse-implementation", action="append", default=[],
                        help="Explicitly reviewed compatible converter fingerprint; reuse completed shards only.")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 8:
        parser.error("workers must be in [1,8]")
    plan = json.loads(checked_path(args.plan).read_text())
    return run(plan, args.workers, args.follow_downloads, args.reuse_implementation)


if __name__ == "__main__":
    raise SystemExit(main())
