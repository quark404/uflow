"""Single-node multi-GPU campaign controller and receipt reconciliation."""

import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

from evaluation.outputs import writable_output_path
from evaluation.simulation.runners.ledger import Ledger
from evaluation.simulation.runners.process import stop_process_tree
from evaluation.simulation.runners.renderer import preflight_renderer
from evaluation.simulation.runners.shard_queue import ShardQueue, pending_shards
from evaluation.simulation.runners.summary import summarize


def _write(path, value):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _ports(count):
    reservations = []
    try:
        for _ in range(count):
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            reservations.append(sock)
        return [sock.getsockname()[1] for sock in reservations]
    finally:
        for sock in reservations:
            sock.close()


def _reconcile(queue, ledger):
    for path in sorted(queue.receipts.glob("*/*.json")):
        ledger.apply_receipt(path)


def _server_log_tail(path):
    limit = 8192
    with path.open("rb") as stream:
        end = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, end - limit))
        tail = stream.read(limit).decode("utf-8", errors="replace").strip()
    return f"log: {path}\n{tail or '(empty)'}"


def _ready(process, port, deadline, log_path):
    from deployment.model_server.protocol import PolicyConnection

    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"policy server on port {port} exited with {process.returncode}; {_server_log_tail(log_path)}")
        try:
            connection = PolicyConnection("127.0.0.1", port, timeout=1)
            connection.close()
            return
        except (OSError, TimeoutError):
            time.sleep(0.1)
    raise TimeoutError(f"policy server on port {port} did not become ready; {_server_log_tail(log_path)}")


def _work(manifest, rows):
    pending = pending_shards(manifest, rows)
    all_by_shard = {}
    for episode in manifest["episodes"]:
        all_by_shard.setdefault(episode["shard_id"], []).append(episode)
    row_by_key = {(row["mode"], row["task"], row["seed"]): row for row in rows}
    work = []
    for shard in manifest["shards"]:
        shard_id = shard["id"]
        if shard_id not in pending:
            continue
        all_episodes = all_by_shard[shard_id]
        completed = [row_by_key[(item["mode"], item["task"], item["seed"])] for item in all_episodes]
        work.append({"id": shard_id, "shard": shard, "episodes": pending[shard_id],
                     "all_episodes": all_episodes,
                     "used_seeds": [row["actual_seed"] for row in completed
                                    if row["status"] in ("success", "policy_fail")]})
    return work


def run_campaign(root, manifest, settings, gpus, *, clients_per_gpu=4, resume=False,
                 cached_seed_max_retries=3, server_python=sys.executable, client_python=sys.executable,
                 server_module="evaluation.simulation.server.server_policy",
                 client_module="evaluation.simulation.runners.client", preflight=preflight_renderer,
                 startup_timeout=1200, summary_fn=summarize, report_writer=None, simulator_env=None,
                 worker_module="evaluation.simulation.runners.worker", worker_python=sys.executable):
    root = writable_output_path(root)
    if resume:
        if not root.is_dir():
            raise FileNotFoundError(f"campaign does not exist: {root}")
    else:
        root.mkdir(parents=True, exist_ok=False)
    servers, workers, logs = [], [], []
    with (root / "controller.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another controller is running this campaign") from error
        manifest_path, settings_path = root / "manifest.json", root / "settings.json"
        if resume:
            frozen = json.loads(manifest_path.read_text())
            if manifest is not None and manifest != frozen:
                raise ValueError("resume manifest differs from the frozen campaign")
            manifest = frozen
            frozen_settings = json.loads(settings_path.read_text())
            for name, default in (("max_batch_size", 1), ("batch_wait_ms", 15)):
                if name in settings:
                    frozen_settings.setdefault(name, default)
            if settings != frozen_settings:
                raise ValueError("resume settings differ from the frozen campaign")
        else:
            _write(manifest_path, manifest)
            _write(settings_path, settings)
        queue = ShardQueue(root, [])
        with Ledger(root / "ledger.sqlite", manifest) as ledger:
            _reconcile(queue, ledger)
            ledger.recover_interrupted()
            if resume:
                ledger.retry_errors()
            queue.recover_claims()
            work = _work(manifest, ledger.rows())
            if not work:
                report = summary_fn(ledger.rows(), manifest)
                _write(root / "summary.json", report)
                if report_writer:
                    report_writer(root, report)
                return report
            environment = preflight(gpus, python=client_python) if preflight else dict(os.environ)
            run_id = uuid.uuid4().hex
            plan_path = root / f"work-{run_id}.json"
            _write(plan_path, {"root": str(root), "work": work, "seed_policy": manifest["seed_policy"],
                               "cached_seed_max_retries": cached_seed_max_retries, "settings": settings})
            previous = {}

            def interrupted(signum, _frame):
                raise InterruptedError(f"received signal {signum}")

            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, interrupted)
            try:
                ports = _ports(len(gpus))
                server_logs = [root / f"server-{run_id}-{index}.log" for index in range(len(gpus))]
                for gpu, port, log_path in zip(gpus, ports, server_logs):
                    log = log_path.open("w")
                    logs.append(log)
                    command = [server_python, "-u", "-m", server_module, "--checkpoint", settings["checkpoint"],
                               "--weights", settings["weights"], "--steps", str(settings["steps"]),
                               "--device", "cuda", "--host", "127.0.0.1", "--port", str(port)]
                    if settings["unnorm_key"]:
                        command += ["--unnorm-key", settings["unnorm_key"]]
                    if "max_batch_size" in settings:
                        command += ["--max-batch-size", str(settings["max_batch_size"]),
                                    "--batch-wait-ms", str(settings["batch_wait_ms"])]
                    servers.append(subprocess.Popen(
                        command, env={**environment, "CUDA_VISIBLE_DEVICES": str(gpu)},
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                        pass_fds=(lock.fileno(),)))
                deadline = time.monotonic() + startup_timeout
                for server, port, log_path in zip(servers, ports, server_logs):
                    _ready(server, port, deadline, log_path)
                for index, (gpu, port) in enumerate(zip(gpus, ports)):
                    for client in range(clients_per_gpu):
                        name = f"{run_id}-gpu{index}-client{client}"
                        log = (root / f"worker-{name}.log").open("w")
                        logs.append(log)
                        command = [worker_python, "-u", "-m", worker_module,
                                   "--plan", str(plan_path), "--worker", name, "--port", str(port),
                                   "--client-module", client_module, "--client-python", client_python]
                        workers.append(subprocess.Popen(
                            command, env={**environment, "CUDA_VISIBLE_DEVICES": str(gpu),
                                          **(simulator_env or {}).get(str(gpu), {}),
                                          "UFLOW_CONTROLLER_LOCK_FD": str(lock.fileno())},
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                            pass_fds=(lock.fileno(),)))
                while any(worker.poll() is None for worker in workers):
                    if any(server.poll() is not None for server in servers):
                        raise RuntimeError("policy server exited while workers were active")
                    if any(worker.poll() not in (None, 0) for worker in workers):
                        raise RuntimeError("simulation worker failed; inspect worker logs")
                    time.sleep(0.1)
                if any(worker.returncode for worker in workers):
                    raise RuntimeError("simulation worker failed; inspect worker logs")
            finally:
                for process in workers + servers:
                    stop_process_tree(process)
                for log in logs:
                    log.close()
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
                _reconcile(queue, ledger)
                report = summary_fn(ledger.rows(), manifest)
                _write(root / "summary.json", report)
                if report_writer:
                    report_writer(root, report)
            return report
