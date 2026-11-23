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
from types import SimpleNamespace

from evaluation.outputs import writable_output_path
from evaluation.simulation.runners.campaign import _work, _write
from evaluation.simulation.runners.process import stop_process_tree
from evaluation.simulation.runners.renderer import preflight_renderer
from evaluation.simulation.runners.shard_queue import ShardQueue


def cache_rows(queue, manifest, patch_keys=None):
    results = {}
    episodes = {(row["mode"], row["task"], row["seed"]): row for row in manifest["episodes"]}
    for path in sorted(queue.receipts.glob("*/*.json")):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        key = (receipt["mode"], receipt["task"], receipt["seed"])
        if key not in episodes or receipt["shard_id"] != episodes[key]["shard_id"]:
            raise ValueError(f"cache receipt is not in the manifest: {path}")
        if receipt["status"] == "success":
            actual = receipt.get("actual_seed")
            instruction = receipt.get("instruction")
            if (type(actual) is not int or actual < 0 or not isinstance(instruction, str)
                    or not instruction.strip()
                    or (manifest["seed_policy"] == "strict" and actual != receipt["seed"]
                        and key not in (patch_keys or set()))):
                raise ValueError(f"invalid successful cache receipt: {path}")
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


def inspect_resume(root, manifest, settings=None):
    root = Path(root)
    frozen = json.loads((root / "manifest.json").read_text())
    if frozen != manifest or frozen["seed_policy"] != "strict":
        raise ValueError("fallback patch requires the matching frozen strict manifest")
    if not (root / "receipts").is_dir():
        raise FileNotFoundError("resume receipt directory is missing")
    if settings is not None:
        expected = dict(settings)
        saved = json.loads((root / "settings.json").read_text())
        expected.pop("output_file", None)
        saved.pop("output_file", None)
        if expected != saved:
            raise ValueError("resume settings differ from the frozen cache settings")
    patch_path = root / "fallback_patch.json"
    patch_keys = ({tuple(key) for key in json.loads(patch_path.read_text())["episodes"]}
                  if patch_path.exists() else set())
    valid = {(row["mode"], row["task"], row["seed"]) for row in frozen["episodes"]}
    if not patch_keys <= valid:
        raise ValueError("fallback patch contains episodes outside the manifest")
    queue = SimpleNamespace(receipts=root / "receipts")
    rows = cache_rows(queue, frozen, patch_keys)
    if not patch_path.exists():
        return {"strict_success": sum(row["status"] == "success" for row in rows),
                "fallback_pending": sum(row["status"] != "success" for row in rows)}
    strict_success = sum(row["status"] == "success" and
                         (row["mode"], row["task"], row["seed"]) not in patch_keys for row in rows)
    fallback_success = sum(row["status"] == "success" and
                           (row["mode"], row["task"], row["seed"]) in patch_keys for row in rows)
    return {"strict_success": strict_success, "fallback_success": fallback_success,
            "fallback_pending": len(rows) - strict_success - fallback_success}


def publish_cache(path, manifest, rows, patch_keys=None):
    if any(row["status"] != "success" for row in rows):
        raise ValueError("cache is incomplete; resume failed or missing entries before publishing")
    tasks = {}
    for row in rows:
        key = f'{row["mode"]}/{row["task"]}'
        item = {"seed": row["actual_seed"], "instruction": row["instruction"], "planned_seed": row["seed"]}
        if patch_keys is not None:
            identity = (row["mode"], row["task"], row["seed"])
            item.update(actual_seed=row["actual_seed"],
                        policy="hwm_fallback" if identity in patch_keys else "strict")
        tasks.setdefault(key, []).append(item)
    for key, entries in tasks.items():
        if (len({item["seed"] for item in entries}) != len(entries)
                or any(not item["instruction"].strip() for item in entries)):
            raise ValueError(f"duplicate seed or missing instruction in cache: {key}")
    document = {"version": 1, "instruction_rng": "episode_identity_python_numpy_v1",
                "seed_policy": manifest["seed_policy"],
                "partial": any(len(entries) != 100 for entries in tasks.values()), "tasks": tasks}
    if patch_keys is not None:
        document.update(seed_policy="strict_with_fallback_patch", strict_count=len(rows) - len(patch_keys),
                        fallback_count=len(patch_keys),
                        replaced_count=sum(row["actual_seed"] != row["seed"] for row in rows))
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
                client_module="evaluation.simulation.runners.cache_client", output_file=None,
                resume_fallback_failed=False):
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
            frozen_settings = json.loads(settings_path.read_text())
            compared_settings = dict(settings)
            if resume_fallback_failed:
                compared_settings.pop("output_file", None)
                frozen_settings.pop("output_file", None)
            if compared_settings != frozen_settings:
                raise ValueError("resume settings differ from the frozen cache settings")
        else:
            _write(manifest_path, manifest)
            _write(settings_path, settings)
        queue = ShardQueue(root, [])
        patch_path = root / "fallback_patch.json"
        patch_keys = None
        if resume_fallback_failed:
            if not resume or manifest["seed_policy"] != "strict":
                raise ValueError("fallback patch requires resuming a strict manifest")
            if patch_path.exists():
                patch_keys = {tuple(key) for key in json.loads(patch_path.read_text())["episodes"]}
        elif patch_path.exists():
            raise ValueError("resume this mixed cache with --resume-fallback-failed")
        rows = cache_rows(queue, manifest, patch_keys)
        if resume_fallback_failed and patch_keys is None:
            patch_keys = {(row["mode"], row["task"], row["seed"]) for row in rows
                          if row["status"] != "success"}
            _write(patch_path, {"episodes": sorted(patch_keys)})
        work_rows = [{**row, "status": "success" if row["status"] == "success" else "pending"} for row in rows]
        queue.recover_claims()
        work = _work(manifest, work_rows)
        if work:
            environment = preflight(gpus, python=client_python) if preflight else dict(os.environ)
            run_id = uuid.uuid4().hex
            plan_path = root / f"work-{run_id}.json"
            _write(plan_path, {"root": str(root), "work": work,
                               "seed_policy": "hwm_fallback" if patch_keys is not None else manifest["seed_policy"],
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
        rows = cache_rows(queue, manifest, patch_keys)
        completed = sum(row["status"] == "success" for row in rows)
        result = {"completed": completed, "total": len(rows), "failed": len(rows) - completed}
        _write(root / "summary.json", result)
        if completed == len(rows):
            output = root / "frozen.json"
            publish_cache(output, manifest, rows, patch_keys)
            if output_file is not None:
                publish_cache(output_file, manifest, rows, patch_keys)
                output = output_file
            result["cache"] = str(output)
        return result
