"""Assign untouched queued families to independent publishers without stopping active copies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import time

from data.image_text_lmdb import transfer as tools
from data.juice_pretrain_vqa.download import write_json


def reservation_name(job):
    return hashlib.sha256(str(Path(job["target_spec"]["root"]) / job["target_spec"]["split"]).encode()).hexdigest() + ".json"


def reserve(plan_path, evidence, families):
    plan_path = tools.within(plan_path, tools.SOURCE_ROOT, exists=True)
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    old_status = json.loads((Path(plan["evidence"]) / "status.json").read_text())
    if old_status["plan_sha256"] != hashlib.sha256(plan_bytes).hexdigest():
        raise ValueError("active owner does not match the frozen source plan")
    jobs = [job for job in plan["jobs"] if job["family"] in families]
    if (len(families) != len(set(families)) or set(families) != {job["family"] for job in jobs}
            or set(families) & set(old_status["families"])):
        raise ValueError("handoff requires distinct queued families that the old owner has not started")
    tools.validate_plan({**plan, "jobs": jobs})
    for family in families:
        root = tools.BUCKET_ROOT / family
        if not root.is_dir() or any(root.iterdir()):
            raise FileExistsError(f"queued family root must be precreated and empty: {root}")
    evidence = tools.within(evidence, tools.SOURCE_ROOT, exists=False)
    evidence.mkdir(parents=True, exist_ok=False)
    for family in families:
        root = evidence / family
        (root / "reservations").mkdir(parents=True)

    def claim(job):
        destination = Path(job["target_spec"]["root"]) / job["target_spec"]["split"]
        destination.mkdir(parents=True, exist_ok=False)
        tools.create_json(evidence / job["family"] / "reservations" / reservation_name(job), {
            "destination": str(destination), "name": job["name"], "marker_sha256": job["marker_sha256"],
            "source_plan_sha256": old_status["plan_sha256"],
        })

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(claim, jobs))
    paths = {}
    for family in families:
        path = evidence / family / "plan.json"
        tools.create_json(path, {**plan, "jobs": [job for job in jobs if job["family"] == family],
                                 "evidence": str(path.parent), "source_plan": str(plan_path),
                                 "previous_owner_pid": old_status["pid"]})
        paths[family] = str(path)
    tools.create_json(evidence / "handoff.json", {
        "source_plan": str(plan_path), "source_plan_sha256": old_status["plan_sha256"],
        "previous_owner_pid": old_status["pid"], "families": paths,
        "policy": "All queued member directories reserved; old exclusive mkdir cannot write them.",
    })
    return paths


def run_family(plan_path, bandwidth_kib=65536):
    if type(bandwidth_kib) is not int or bandwidth_kib <= 0:
        raise ValueError("per-family bandwidth must be a positive integer")
    plan_path = tools.within(plan_path, tools.SOURCE_ROOT, exists=True)
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    families = {job["family"] for job in plan["jobs"]}
    if len(families) != 1:
        raise ValueError("one independent publisher per family")
    family = next(iter(families))
    evidence = tools.within(plan["evidence"], tools.SOURCE_ROOT, exists=True)
    handoff = json.loads((evidence.parent / "handoff.json").read_text())
    origin_path = tools.within(plan["source_plan"], tools.SOURCE_ROOT, exists=True)
    origin_bytes = origin_path.read_bytes()
    origin = json.loads(origin_bytes)
    if (handoff["families"].get(family) != str(plan_path)
            or handoff["source_plan"] != str(origin_path)
            or handoff["source_plan_sha256"] != hashlib.sha256(origin_bytes).hexdigest()
            or plan["jobs"] != [job for job in origin["jobs"] if job["family"] == family]
            or plan["scope"] != origin["scope"] or plan["source_snapshot"] != origin["source_snapshot"]):
        raise ValueError("child plan differs from the validated frozen handoff")
    status_path = evidence / "status.json"
    tools.create_json(status_path, {"status": "starting", "pid": os.getpid()})
    state = {"status": "running", "pid": os.getpid(), "family": family, "plan": str(plan_path),
             "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
             "total_members": len(plan["jobs"]), "completed_members": 0, "verified_bytes": 0,
             "workers": 1, "bandwidth_kib_per_worker": bandwidth_kib}
    started = time.monotonic()

    def progress():
        state.update(updated_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started)
        write_json(status_path, state)
        print(json.dumps(state), flush=True)

    results = []
    progress()
    try:
        for job in plan["jobs"]:
            result = tools.copy_one(job, bandwidth_kib,
                                    reservation=evidence / "reservations" / reservation_name(job))
            with (evidence / "verified.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            results.append(result)
            state["completed_members"] += 1
            state["verified_bytes"] += sum(item["bytes"] for item in result["files"])
            progress()
        tools.publish_family(family, plan["jobs"], results, plan)
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        progress()
    return state


def finish_active(plan_path, evidence, family="pixelprose", interval=10):
    plan_path = tools.within(plan_path, tools.SOURCE_ROOT, exists=True)
    plan = json.loads(plan_path.read_text())
    jobs = [job for job in plan["jobs"] if job["family"] == family]
    old_status_path = Path(plan["evidence"]) / "status.json"
    marker = tools.BUCKET_ROOT / family / "TRANSFER_COMPLETED.json"
    evidence = tools.within(evidence, tools.SOURCE_ROOT, exists=True)
    output = evidence / "active-owner-status.json"
    while True:
        status = json.loads(old_status_path.read_text())
        owner = status["pid"]
        command_path = Path(f"/proc/{owner}/cmdline")
        command = command_path.read_bytes().split(b"\0") if command_path.exists() else []
        active = str(plan_path).encode() in command
        if marker.exists():
            completed = json.loads(marker.read_text())
            if completed.get("status") != "complete" or completed.get("source_members") != len(jobs):
                raise ValueError("active-family completion marker does not match the frozen plan")
            if active:
                os.kill(owner, signal.SIGTERM)
            write_json(output, {"status": "complete", "family": family, "old_queue_stopped": active,
                                "scope": "Only after the active family finished; queued families have independent owners."})
            return
        if not active:
            if status["families"].get(family, {}).get("completed_members") != len(jobs):
                raise RuntimeError("old copier stopped before finishing the active family")
            results = {}
            with (Path(plan["evidence"]) / "verified.jsonl").open() as stream:
                for line in stream:
                    result = json.loads(line)
                    if result["family"] == family:
                        if result["name"] in results:
                            raise ValueError("duplicate verified member in old evidence")
                        results[result["name"]] = result
            if set(results) != {job["name"] for job in jobs}:
                raise ValueError("active-family receipts are incomplete")
            for job in jobs:
                result = results[job["name"]]
                if result["target_spec"] != job["target_spec"]:
                    raise ValueError("active-family receipt destination mismatch")
                target = Path(job["target_spec"]["root"]) / job["target_spec"]["split"]
                if tools.digest(target / "COMPLETED.json") != job["marker_sha256"]:
                    raise ValueError("active-family copied completion marker mismatch")
            tools.publish_family(family, jobs, list(results.values()), plan)
        else:
            write_json(output, {"status": "waiting", "family": family, "pid": owner,
                                "completed_members": status["families"].get(family, {}).get("completed_members", 0)})
            time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--reserve", nargs="+")
    parser.add_argument("--evidence")
    parser.add_argument("--finish-active", action="store_true")
    parser.add_argument("--bandwidth-kib", type=int, default=65536)
    args = parser.parse_args()
    if args.reserve:
        if not args.evidence:
            parser.error("--reserve requires --evidence")
        print(json.dumps(reserve(args.plan, args.evidence, args.reserve)), flush=True)
    elif args.finish_active:
        if not args.evidence:
            parser.error("--finish-active requires --evidence")
        finish_active(args.plan, args.evidence)
    else:
        run_family(args.plan, args.bandwidth_kib)


if __name__ == "__main__":
    main()
