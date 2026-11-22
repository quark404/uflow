"""Build a resumable, expert-verified instruction cache without a model."""

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from evaluation.outputs import writable_output_path
from evaluation.simulation.runners.campaign import _work, _write
from evaluation.simulation.runners.process import stop_process_tree
from evaluation.simulation.runners.renderer import preflight_renderer
from evaluation.simulation.runners.shard_queue import ShardQueue


def cache_rows(queue, manifest):
    results = {}
    episodes = {(row["mode"], row["task"], row["seed"]): row for row in manifest["episodes"]}
    for path in sorted(queue.receipts.glob("*/*.json")):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        key = (receipt["mode"], receipt["task"], receipt["seed"])
        if key not in episodes or receipt["shard_id"] != episodes[key]["shard_id"]:
            raise ValueError(f"cache receipt is not in the manifest: {path}")
        if receipt["status"] == "success":
            previous = results.get(key)
            if previous and previous["status"] == "success" and (
                    previous["actual_seed"], previous["instruction"]) != (
                        receipt["actual_seed"], receipt["instruction"]):
                raise ValueError(f"conflicting successful cache receipts for {key}")
            results[key] = receipt
        elif key not in results:
            results[key] = receipt
    return [results.get((item["mode"], item["task"], item["seed"]),
                        {**item, "status": "pending", "actual_seed": None})
            for item in manifest["episodes"]]


def publish_cache(path, manifest, rows):
    if any(row["status"] != "success" for row in rows):
        raise ValueError("cache is incomplete; resume failed or missing entries before publishing")
    tasks = {}
    for row in rows:
        key = f'{row["mode"]}/{row["task"]}'
        tasks.setdefault(key, []).append({"seed": row["actual_seed"], "instruction": row["instruction"],
                                          "planned_seed": row["seed"]})
    for key, entries in tasks.items():
        if (len({item["seed"] for item in entries}) != len(entries)
                or any(not item["instruction"].strip() for item in entries)):
            raise ValueError(f"duplicate seed or missing instruction in cache: {key}")
    document = {"version": 1, "instruction_rng": "episode_identity_python_numpy_v1",
                "seed_policy": manifest["seed_policy"],
                "partial": any(len(entries) != 100 for entries in tasks.values()), "tasks": tasks}
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != document:
            raise FileExistsError(f"refusing to overwrite a different frozen cache: {path}")
        return
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as output:
            json.dump(document, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_cache(root, manifest, settings, gpus, *, clients_per_gpu=4, resume=False,
                client_python=sys.executable, preflight=preflight_renderer,
                client_module="evaluation.simulation.runners.cache_client", output_file=None):
    root = writable_output_path(root)
    if output_file is not None:
        output_file = writable_output_path(output_file)
        if not output_file.parent.is_dir():
            raise FileNotFoundError(f"cache output parent is not accessible: {output_file.parent}")
    if resume:
        if not root.is_dir():
            raise FileNotFoundError(f"cache workspace does not exist: {root}")
    else:
        root.mkdir(parents=True, exist_ok=False)
    workers, logs = [], []
    with (root / "controller.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another controller is building this cache") from error
        manifest_path, settings_path = root / "manifest.json", root / "settings.json"
        if resume:
            frozen = json.loads(manifest_path.read_text())
            if manifest is not None and manifest != frozen:
                raise ValueError("resume manifest differs from the frozen cache plan")
            manifest = frozen
            if settings != json.loads(settings_path.read_text()):
                raise ValueError("resume settings differ from the frozen cache settings")
        else:
            _write(manifest_path, manifest)
            _write(settings_path, settings)
        queue = ShardQueue(root, [])
        rows = cache_rows(queue, manifest)
        work_rows = [{**row, "status": "success" if row["status"] == "success" else "pending"} for row in rows]
        queue.recover_claims()
        work = _work(manifest, work_rows)
        if work:
            environment = preflight(gpus, python=client_python) if preflight else dict(os.environ)
            run_id = uuid.uuid4().hex
            plan_path = root / f"work-{run_id}.json"
            _write(plan_path, {"root": str(root), "work": work, "seed_policy": manifest["seed_policy"],
                               "cached_seed_max_retries": settings["cached_seed_max_retries"],
                               "settings": settings})
            previous = {}

            def interrupted(signum, _frame):
                raise InterruptedError(f"received signal {signum}")

            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, interrupted)
            try:
                for index, gpu in enumerate(gpus):
                    for client in range(clients_per_gpu):
                        name = f"{run_id}-gpu{index}-client{client}"
                        log = (root / f"worker-{name}.log").open("w")
                        logs.append(log)
                        command = [sys.executable, "-u", "-m", "evaluation.simulation.runners.worker",
                                   "--plan", str(plan_path), "--worker", name, "--port", "0",
                                   "--client-module", client_module, "--client-python", client_python]
                        workers.append(subprocess.Popen(
                            command, env={**environment, "CUDA_VISIBLE_DEVICES": str(gpu),
                                          "UFLOW_CONTROLLER_LOCK_FD": str(lock.fileno())},
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                            pass_fds=(lock.fileno(),)))
                while any(worker.poll() is None for worker in workers):
                    if any(worker.poll() not in (None, 0) for worker in workers):
                        raise RuntimeError("cache worker failed; inspect worker logs")
                    time.sleep(0.1)
                if any(worker.returncode for worker in workers):
                    raise RuntimeError("cache worker failed; inspect worker logs")
            finally:
                for process in workers:
                    stop_process_tree(process)
                for log in logs:
                    log.close()
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
        rows = cache_rows(queue, manifest)
        completed = sum(row["status"] == "success" for row in rows)
        result = {"completed": completed, "total": len(rows), "failed": len(rows) - completed}
        _write(root / "summary.json", result)
        if completed == len(rows):
            output = root / "frozen.json"
            publish_cache(output, manifest, rows)
            if output_file is not None:
                publish_cache(output_file, manifest, rows)
                output = output_file
            result["cache"] = str(output)
        return result
