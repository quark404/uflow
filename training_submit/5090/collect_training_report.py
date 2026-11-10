"""Read-only snapshots of V0 runs and optional checkpoint downloads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
from pathlib import Path
import re
import shutil
import threading
import urllib.request
from urllib.parse import unquote, urljoin, urlparse

from submit_job import manager


FILES = ("log.jsonl", "validation.jsonl", "config.json", "gpu.csv",
         "validation_split.json", "result.json", "process_exit.json")
SDK_LOCK = threading.Lock()


def filename(address):
    return Path(unquote(urlparse(address).path.rstrip("/"))).name


def links(address):
    with urllib.request.urlopen(address, timeout=180) as response:
        page = response.read().decode()
    return list(dict.fromkeys(urljoin(address, item) for item in
                             re.findall(r'<a[^>]* href=["\']([^"\']+)', page)
                             if not item.startswith(("?", "#"))))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def transfer(address, target):
    digest = hashlib.sha256()
    temporary = target.with_suffix(target.suffix + ".partial")
    with urllib.request.urlopen(address, timeout=300) as response, temporary.open("wb") as output:
        while chunk := response.read(8 * 1024 * 1024):
            output.write(chunk)
            digest.update(chunk)
    temporary.replace(target)
    return {"bytes": target.stat().st_size, "sha256": digest.hexdigest()}


def collect_cluster(root, label, receipt_path, download_checkpoints):
    receipt = json.loads(receipt_path.read_text())
    folder = root / label
    folder.mkdir()
    logging.disable(logging.CRITICAL)
    with SDK_LOCK, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        api = manager()
        job = api.get_job(receipt["job_id"])
        payload = api.rest_fallback.get_job_log_payload(job.job_id)
    observation = {"checked_at": datetime.now(timezone.utc).isoformat(),
                   "job_id": job.job_id, "status": str(job.status),
                   "queue": job.queue_name, "global_batch_size": receipt["global_batch_size"]}
    train_address = next(address for address in links(payload["output"])
                         if filename(address) == "juice_train")
    run_address = next(address for address in links(train_address)
                       if filename(address) == Path(receipt["run_directory"]).name)
    files = {filename(address): address for address in links(run_address)}
    evidence = {}
    for name in FILES:
        if name in files:
            evidence[name] = transfer(files[name], folder / name)
    records = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines() if line.strip()]
    observation["last_step_in_snapshot"] = max(record.get("step", 0) for record in records)
    checkpoints = {filename(address): address for address in links(files["checkpoints"])
                   if filename(address).endswith(".pt")}
    observation["checkpoints"] = sorted(checkpoints)
    save_json(folder / "observation.json", observation)
    save_json(folder / "evidence.json", evidence)
    print(json.dumps({"run": label, **observation}), flush=True)
    if download_checkpoints:
        destination = folder / "checkpoints"
        destination.mkdir()
        for name, address in sorted(checkpoints.items()):
            evidence[f"checkpoints/{name}"] = transfer(address, destination / name)
            save_json(folder / "evidence.json", evidence)
            print(json.dumps({"run": label, "downloaded": name,
                              **evidence[f"checkpoints/{name}"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download-checkpoints", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    local = Path(".output/v0_five_local4_40k_20261107T015540Z/juice_train/"
                 "v0_five_local4_40k_20261107T015540Z")
    folder = args.output / "local4"
    folder.mkdir()
    evidence = {}
    for name in FILES:
        if (local / name).is_file():
            shutil.copyfile(local / name, folder / name)
            content = (folder / name).read_bytes()
            evidence[name] = {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    save_json(folder / "evidence.json", evidence)
    save_json(folder / "observation.json", {
        "checked_at": datetime.now(timezone.utc).isoformat(), "status": "Completed",
        "job_id": local.name, "global_batch_size": 128, "last_step_in_snapshot": 40000,
        "checkpoints": sorted(path.name for path in (local / "checkpoints").glob("*.pt")),
    })
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                collect_cluster, args.output, label,
                Path(f".output/v0_five_tasks_20261107/cluster_submit/1x8_{label}/accepted_job.json"),
                args.download_checkpoints)
            for label in ("langfang", "aidc")
        ]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
