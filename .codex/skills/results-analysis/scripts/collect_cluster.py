"""Copy a cluster run's analysis files to a new local snapshot."""

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import io
import json
import logging
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import urlopen


FILES = ("config.json", "log.jsonl", "validation.jsonl", "validation_split.json", "result.json")


class DirectoryLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href)


def children(address):
    with urlopen(address, timeout=180) as response:
        parser = DirectoryLinks()
        parser.feed(response.read().decode("utf-8"))
    parent = urlsplit(address)
    parent_path = unquote(parent.path).rstrip("/") + "/"
    result = {}
    for href in parser.hrefs:
        resolved = urlsplit(urljoin(address, href))
        path = unquote(resolved.path)
        relative = path.removeprefix(parent_path)
        if (resolved.scheme, resolved.netloc) != (parent.scheme, parent.netloc):
            continue
        if not path.startswith(parent_path) or not relative.strip("/") or "/" in relative.strip("/"):
            continue
        if relative.strip("/") in (".", ".."):
            continue
        result[relative.strip("/")] = (urljoin(address, href), path.endswith("/"))
    return result


def select_run(entries, run_name=None):
    runs = {name: address for name, (address, directory) in entries.items() if directory}
    if run_name:
        if run_name not in runs:
            raise ValueError(f"Run {run_name!r} is not present in the job output")
        return run_name, runs[run_name]
    if len(runs) != 1:
        raise ValueError(f"Expected one run directory, found {len(runs)}; use --run-name")
    return next(iter(runs.items()))


def transfer(address, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    temporary = target.with_name(target.name + ".partial")
    try:
        with urlopen(address, timeout=300) as response, temporary.open("xb") as output:
            while chunk := response.read(8 * 1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return {"bytes": target.stat().st_size, "sha256": digest.hexdigest()}


def collect(api, job_id, destination, run_name=None):
    if destination.exists():
        raise FileExistsError(f"Snapshot already exists: {destination}")
    job = api.get_job(job_id)
    payload = api.rest_fallback.get_job_log_payload(job.job_id)
    output = payload["output"].rstrip("/") + "/"
    output_entries = children(output)
    train_address, is_directory = output_entries["juice_train"]
    if not is_directory:
        raise ValueError("juice_train is not a directory")
    name, run_address = select_run(children(train_address), run_name)
    run_entries = children(run_address)
    parent_entries = children(urljoin(output, "../"))
    event_entries = {}
    if "tboardlog" in parent_entries:
        event_root, is_directory = parent_entries["tboardlog"]
        if is_directory:
            event_runs = children(event_root)
            if name in event_runs and event_runs[name][1]:
                event_entries = children(event_runs[name][0])

    destination.mkdir(parents=True)
    evidence = {}
    for filename in FILES:
        if filename in run_entries and not run_entries[filename][1]:
            evidence[filename] = transfer(run_entries[filename][0], destination / filename)
    for filename, (address, is_directory) in sorted(event_entries.items()):
        if filename.startswith("events.out.tfevents.") and not is_directory:
            relative = f"tensorboard/{filename}"
            evidence[relative] = transfer(address, destination / relative)
    observation = {
        "job_id": job.job_id, "job_name": job.job_name, "cluster": job.cluster,
        "queue": job.queue_name, "status": str(job.status), "created_at": job.created_at,
        "start_time": job.start_time, "finish_time": job.finish_time,
        "resource_summary": job.resource_summary,
        "resource_description": (getattr(job, "raw", None) or {}).get("resource"),
        "run_name": name,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "AIDI job output/juice_train and sibling tboardlog; GET only",
        "files": evidence,
        "missing_files": [filename for filename in FILES if filename not in evidence],
        "tensorboard_event_count": sum(key.startswith("tensorboard/") for key in evidence),
    }
    (destination / "observation.json").write_text(json.dumps(observation, indent=2, ensure_ascii=False) + "\n")
    return observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JFS snapshot directory")
    parser.add_argument("--run-name", help="Select when the job has multiple runs")
    args = parser.parse_args()
    from aidisdk.infra.session import Session
    from robo_orchard_jobs.job_manager.aidi.manager import AIDIJobManager

    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        api = AIDIJobManager(token=Session().token)
        observation = collect(api, args.job_id, args.output, args.run_name)
    print(json.dumps({"job_id": observation["job_id"], "status": observation["status"],
                      "run_name": observation["run_name"], "files": len(observation["files"]),
                      "tensorboard_event_count": observation["tensorboard_event_count"],
                      "missing_files": observation["missing_files"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
