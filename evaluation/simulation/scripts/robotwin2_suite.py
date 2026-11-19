"""Run the HWM RoboTwin client against a separately deployed JUICE policy."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from evaluation.outputs import writable_output_path


DONE = re.compile(
    r"^\[EPISODE_DONE\] episode=(\d+)/(\d+) seed=(\d+) "
    r"source=(\w+) cache_index=(\d+) attempt=(\d+)/(\d+) success=([01])$"
)
STEP = re.compile(r"^step: (\d+) / \d+$")
HERE = Path(__file__).resolve().parent
HWM_CLIENT = Path("examples/simBenchmarks/Robotwin/eval_horizon/common")

# The 50-task RoboTwin 2.0 benchmark shared by the HWM seed cache and runtime.
ROBOTWIN_TASKS = (
    "adjust_bottle", "beat_block_hammer", "blocks_ranking_rgb", "blocks_ranking_size",
    "click_alarmclock", "click_bell", "dump_bin_bigbin", "grab_roller", "handover_block",
    "handover_mic", "hanging_mug", "lift_pot", "move_can_pot", "move_pillbottle_pad",
    "move_playingcard_away", "move_stapler_pad", "open_laptop", "open_microwave",
    "pick_diverse_bottles", "pick_dual_bottles", "place_a2b_left", "place_a2b_right",
    "place_bread_basket", "place_bread_skillet", "place_burger_fries", "place_can_basket",
    "place_cans_plasticbox", "place_container_plate", "place_dual_shoes", "place_empty_cup",
    "place_fan", "place_mouse_pad", "place_object_basket", "place_object_scale",
    "place_object_stand", "place_phone_stand", "place_shoe", "press_stapler",
    "put_bottles_dustbin", "put_object_cabinet", "rotate_qrcode", "scan_object",
    "shake_bottle", "shake_bottle_horizontally", "stack_blocks_three", "stack_blocks_two",
    "stack_bowls_three", "stack_bowls_two", "stamp_seal", "turn_switch",
)


def build_plan(cache, tasks, modes, episodes, offset):
    available = {mode: {key.split("/", 1)[1] for key in cache["tasks"] if key.startswith(f"{mode}/")}
                 for mode in modes}
    selected = sorted(available[modes[0]]) if tasks == ["all"] else tasks
    valid = (selected and len(selected) == len(set(selected)) and episodes > 0 and offset >= 0
             and all(set(selected) <= available[mode] for mode in modes)
             and (tasks != ["all"] or all(available[mode] == set(selected) for mode in modes)))
    if not valid:
        raise ValueError("select distinct cached tasks, positive episodes and a nonnegative seed offset")
    plan = []
    for mode in modes:
        for task in selected:
            seeds = cache["tasks"][f"{mode}/{task}"]
            if isinstance(seeds, dict):
                seeds = seeds["seeds"]
            seeds = seeds[offset:offset + episodes]
            if (len(seeds) != episodes or len(set(seeds)) != episodes
                    or any(type(seed) is not int or seed < 0 for seed in seeds)):
                raise ValueError(f"{mode}/{task}: insufficient or invalid fixed evaluation seeds")
            plan.append({"mode": mode, "task": task, "seeds": seeds})
    return plan


def prepared_to_fixed(cache):
    from evaluation.simulation.robotwin2.seeds import plan_shards

    plan_shards(cache, gpus=1)
    return {"tasks": {key: [entry["seed"] for entry in entries] for key, entries in cache["tasks"].items()}}


def verify_prepared_environment(cache, runtime, tasks, modes):
    from evaluation.simulation.robotwin2.prepare import fingerprint

    metadata = cache["metadata"]
    if os.environ.get("ROBOTWIN_CLIENT_IMAGE_ID") != metadata["image_id"]:
        raise ValueError("simulator image ID differs from the seed screening image")
    current = fingerprint(runtime, tasks, modes)
    if any(metadata["runtime_hashes"].get(path) != value for path, value in current.items()):
        raise ValueError("simulator files differ from seed screening")
def validate_task_selection(plan, tasks, modes):
    canonical = set(ROBOTWIN_TASKS)
    if tasks != ["all"]:
        unknown = set(tasks) - canonical
        if unknown:
            raise ValueError(f"unknown RoboTwin 2.0 benchmark tasks: {sorted(unknown)}")
        return
    for mode in modes:
        selected = {job["task"] for job in plan if job["mode"] == mode}
        missing, extra = canonical - selected, selected - canonical
        if missing or extra:
            raise ValueError(f"{mode}: fixed 50-task suite mismatch; missing={sorted(missing)}, extra={sorted(extra)}")


def instruction_split(mode, requested):
    return ("seen" if mode == "demo_clean" else "unseen") if requested == "auto" else requested


def describe_protocol(plan, train_domain, offset, *, instruction_type="auto", fixed_instruction=False):
    modes = {}
    for mode in sorted({job["mode"] for job in plan}):
        jobs = [job for job in plan if job["mode"] == mode]
        eval_domain = "clean" if mode == "demo_clean" else "randomized"
        label = None
        if train_domain in ("clean", "randomized"):
            train_label = "clean" if train_domain == "clean" else "random"
            eval_label = "clean" if eval_domain == "clean" else "random"
            label = f"{train_label}2{eval_label}"
        modes[mode] = {
            "evaluation_domain": eval_domain,
            "train_to_eval": label,
            "instruction_type": instruction_split(mode, instruction_type),
            "task_count": len(jobs),
            "planned_episodes": sum(len(job["seeds"]) for job in jobs),
            "full_50x100_coverage": (offset == 0 and {job["task"] for job in jobs} == set(ROBOTWIN_TASKS)
                                      and len(jobs) == 50 and all(len(job["seeds"]) == 100 for job in jobs)),
        }
    return {"training_domain": train_domain,
            "training_domain_source": "not_provided" if train_domain == "unknown" else "user_declared",
            "fixed_instruction": fixed_instruction, "modes": modes}


def parse_episodes(text, job, offset, *, allow_partial=False):
    rows, steps, replans, near_zero_skips, short_path_fallbacks = [], None, 0, 0, 0
    markers = ("[SEED_FALLBACK]", "[CACHED_SEED_SKIP]")
    if not allow_partial:
        markers += ("[EPISODE_SKIP]",)
    if any(marker in text for marker in markers):
        raise ValueError("RoboTwin skipped/replaced a planned seed; this run is not comparable")
    for line in text.splitlines():
        if line.startswith("[EPISODE_START]"):
            steps, replans, near_zero_skips, short_path_fallbacks = None, 0, 0, 0
        if line.startswith("[POLICY_REPLAN]"):
            replans += 1
        if line.startswith("[TOPP_NEAR_ZERO_SKIPPED]"):
            near_zero_skips += 1
        if line.startswith("[TOPP_SHORT_PATH_FALLBACK]"):
            short_path_fallbacks += 1
        step = STEP.fullmatch(line)
        if step:
            steps = int(step[1])
        done = DONE.fullmatch(line)
        if done:
            episode, count, seed, source, cache_index, attempt, max_attempts, success = done.groups()
            index = len(rows)
            if (int(episode) != index + 1 or int(count) != len(job["seeds"]) or source != "cached"
                    or index >= len(job["seeds"]) or int(seed) != job["seeds"][index]
                    or int(cache_index) != offset + index or steps is None):
                raise ValueError("RoboTwin episode receipts do not match the fixed seed plan")
            rows.append({"category": "simulation", "benchmark": "robotwin",
                         "mode": job["mode"], "task": job["task"], "episode": index,
                         "seed": int(seed), "success": success == "1", "steps": steps,
                         "attempt": int(attempt), "max_attempts": int(max_attempts),
                         "replans": replans, "topp_near_zero_skips": near_zero_skips,
                         "topp_short_path_fallbacks": short_path_fallbacks})
    if not allow_partial and len(rows) != len(job["seeds"]):
        raise ValueError("missing RoboTwin episode receipts; do not score a partial run")
    return rows


def summarize(rows, plan):
    def counts(items):
        successes = sum(row["success"] for row in items)
        return {"episodes": len(items), "successes": successes, "success_rate": successes / len(items)}

    modes = {}
    for mode in sorted({job["mode"] for job in plan}):
        tasks = {job["task"]: counts([row for row in rows
                                     if row["mode"] == mode and row["task"] == job["task"]])
                 for job in plan if job["mode"] == mode}
        modes[mode] = {**counts([row for row in rows if row["mode"] == mode]), "tasks": tasks,
                       "task_macro_success_rate": sum(item["success_rate"] for item in tasks.values()) / len(tasks)}
    return {"category": "simulation", "benchmark": "robotwin", "modes": modes,
            "overall": counts(rows)}


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2, allow_nan=False)


def run_benchmark(args, plan, seed_cache, driver):
    from evaluation.simulation.benchmark.robotwin2 import ModelClient

    runtime = Path(args.runtime).resolve()
    runtime_driver = runtime / "script/eval_policy.py"
    required = [runtime_driver, runtime / "assets/objects/objaverse/list.json", driver]
    required += [runtime / f"task_config/{mode}.yml" for mode in args.modes]
    if not all(path.is_file() for path in required):
        raise FileNotFoundError("use the HWM starvla-robotwin:20260806 runtime with installed assets")
    prepared = json.loads(seed_cache.read_text()) if getattr(args, "prepared_seeds", None) else None
    if prepared is not None:
        verify_prepared_environment(prepared, runtime, sorted({job["task"] for job in plan}), args.modes)
    result_root = writable_output_path(args.result_root)
    result_root.mkdir(parents=True, exist_ok=False)
    instruction_type = getattr(args, "instruction_type", "auto")
    protocol = describe_protocol(plan, getattr(args, "train_domain", "unknown"), args.seed_offset,
                                 instruction_type=instruction_type, fixed_instruction=args.instruction is not None)
    manifest = {**vars(args), "status": "running", "plan": plan, "protocol": protocol,
                "seed_cache_sha256": hashlib.sha256(seed_cache.read_bytes()).hexdigest(),
                "client_image_id": os.environ.get("ROBOTWIN_CLIENT_IMAGE_ID")}
    skip_wrist_rgb = prepared is not None and not getattr(args, "keep_wrist_images", False)
    manifest["skip_wrist_rgb"] = skip_wrist_rgb
    if prepared is not None:
        manifest["screening_source_hashes"] = prepared["metadata"]["source_hashes"]
        manifest["evaluation_protocol"] = "prepared-success-state-v1"
    rows = []
    started = time.monotonic()
    try:
        client = ModelClient(args.host, args.port,
                             execute_horizon=args.execute_horizon, max_joint_step=args.max_joint_step)
        try:
            metadata = client.client.metadata
            if metadata.get("proprio_enabled"):
                manifest["simulator_state_source"] = args.experimental_state_source
                if metadata.get("default_unnorm_key") == "robotwin2_clean_2500":
                    manifest["training_state_physical_provenance"] = "unknown"
            write_json(result_root / "manifest.json", manifest)
            write_json(result_root / "policy_metadata.json", client.client.metadata)
        finally:
            client.close()
        if not args.skip_render_check:
            import sapien

            renderer = sapien.SapienRenderer()
            del renderer
        for number, job in enumerate(plan, 1):
            job_root = result_root / job["mode"] / job["task"]
            job_root.mkdir(parents=True)
            entrypoint = HERE.parent / "robotwin2/policy.py" if prepared else HERE / "robotwin2_cached_driver.py"
            command = [sys.executable, "-u", "-B", "-m", "evaluation.simulation.scripts.run_robotwin",
                       "--runtime", str(runtime), "--driver", str(entrypoint),
                       "--result-root", str(job_root / "native"), "--",
                       "--config", str(HERE.parent / "configs/robotwin2.yaml"),
                       "--policy_ckpt_path", "served-remotely", "--overrides",
                       "--task_name", job["task"], "--task_config", job["mode"],
                       "--ckpt_setting", "juice", "--seed", str(args.seed),
                       "--policy_name", "uflow", "--host", args.host, "--port", str(args.port),
                       "--instruction_type", instruction_split(job["mode"], instruction_type),
                       "--execute_horizon", str(args.execute_horizon)]
            if args.max_joint_step is not None:
                command += ["--max_joint_step", str(args.max_joint_step)]
            environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                           "ROBOTWIN_TEST_NUM": str(args.episodes),
                           "ROBOTWIN_DISABLE_EVAL_VIDEO": "0" if args.save_video else "1",
                           "ROBOTWIN_EXPERT_CHECK": "1", "ROBOTWIN_SKIP_SAPIEN_TEST": "1",
                           "UFLOW_ROBOTWIN_CACHED_DRIVER": str(driver),
                           "ROBOTWIN_SEED_CACHE_PATH": str(seed_cache),
                           "ROBOTWIN_SEED_CACHE_KEY": f"{job['mode']}/{job['task']}",
                           "ROBOTWIN_SEED_CACHE_OFFSET": str(args.seed_offset),
                           "ROBOTWIN_SEED_CACHE_COUNT": str(args.episodes),
                           "UFLOW_ROBOTWIN_IK_FAILURE_PATH": str(job_root / "ik_failures.jsonl"),
                           "UFLOW_ROBOTWIN_IK_TRANSITION_PATH": str(job_root / "ik_transitions.jsonl"),
                           "UFLOW_ROBOTWIN_TOPP_FAILURE_PATH": str(job_root / "topp_failures.jsonl"),
                           "UFLOW_ROBOTWIN_STATE_SOURCE": args.experimental_state_source}
            environment["UFLOW_ROBOTWIN_SKIP_WRIST_RGB"] = "1" if skip_wrist_rgb else "0"
            if prepared is not None:
                # Do not let a parent shell silently enable experimental behavior.
                for name in ("UFLOW_ROBOTWIN_SHORT_PATH_FALLBACK", "UFLOW_ROBOTWIN_SELF_COLLISION_GUARD",
                             "UFLOW_ROBOTWIN_CHUNK_BLEND_STEPS", "UFLOW_ROBOTWIN_INSTRUCTION",
                             "UFLOW_ROBOTWIN_INSTRUCTION_SEED"):
                    environment.pop(name, None)
                entries = prepared["tasks"][f"{job['mode']}/{job['task']}"]
                selected = entries[args.seed_offset:args.seed_offset + args.episodes]
                environment["UFLOW_ROBOTWIN_PREPARED_EPISODES"] = json.dumps([
                    {**item, "offset": args.seed_offset + index} for index, item in enumerate(selected)])
                environment["ROBOTWIN_EXPERT_CHECK"] = "0"
            if args.trace_actions:
                environment["UFLOW_ROBOTWIN_ACTION_TRACE_PATH"] = str(job_root / "actions.jsonl")
            if args.trace_physics is not None:
                environment["UFLOW_ROBOTWIN_PHYSICS_TRACE"] = json.dumps(
                    [str(job_root / "physics.jsonl"), *args.trace_physics])
            if args.physics_summary:
                environment["UFLOW_ROBOTWIN_PHYSICS_SUMMARY_PATH"] = str(job_root / "physics_summary.jsonl")
            if args.experimental_self_collision_guard:
                environment["UFLOW_ROBOTWIN_SELF_COLLISION_GUARD"] = "1"
            if args.experimental_short_path_fallback:
                environment["UFLOW_ROBOTWIN_SHORT_PATH_FALLBACK"] = "1"
            if args.experimental_chunk_blend_steps:
                environment["UFLOW_ROBOTWIN_CHUNK_BLEND_STEPS"] = str(args.experimental_chunk_blend_steps)
            if args.instruction is not None:
                environment["UFLOW_ROBOTWIN_INSTRUCTION"] = args.instruction
            if args.instruction_seed is not None:
                environment["UFLOW_ROBOTWIN_INSTRUCTION_SEED"] = str(args.instruction_seed)
            print(f"[{number}/{len(plan)}] {job['mode']}/{job['task']} → {job_root}", flush=True)
            job_start = time.monotonic()
            with (job_root / "client.log").open("x", encoding="utf-8") as output:
                subprocess.run(command, env=environment, stdout=output, stderr=subprocess.STDOUT,
                               timeout=args.task_timeout, check=True)
            episode_rows = parse_episodes((job_root / "client.log").read_text(), job, args.seed_offset)
            with (job_root / "episodes.jsonl").open("x", encoding="utf-8") as output:
                for row in episode_rows:
                    output.write(json.dumps(row) + "\n")
            rows.extend(episode_rows)
            write_json(job_root / "summary.json", {
                "elapsed_seconds": time.monotonic() - job_start,
                "protocol": describe_protocol([job], getattr(args, "train_domain", "unknown"), args.seed_offset,
                                              instruction_type=instruction_type,
                                              fixed_instruction=args.instruction is not None),
                **summarize(episode_rows, [job])})
        report = summarize(rows, plan)
        report["protocol"] = protocol
        report["elapsed_seconds"] = time.monotonic() - started
        write_json(result_root / "metrics.json", report)
        write_json(result_root / "status.json", {"status": "complete", "episodes": len(rows)})
        print(json.dumps(report, indent=2))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        write_json(result_root / "status.json", {"status": "failed", "error": str(error),
                                                "completed_episodes": len(rows)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwm-root", help="read-only HWM checkout; no installation into JUICE")
    parser.add_argument("--prepared-seeds", help="screened seed/instruction cache; do not rerun expert")
    parser.add_argument("--runtime", default="/opt/RoboTwin")
    parser.add_argument("--result-root")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5694)
    parser.add_argument("--tasks", nargs="+", default=["all"])
    parser.add_argument("--modes", nargs="+", choices=("demo_clean", "demo_randomized"),
                        default=["demo_clean", "demo_randomized"])
    parser.add_argument("--train-domain", choices=("clean", "randomized", "mixed", "unknown"), default="unknown",
                        help="declare checkpoint training domain; does not change model or evaluation scene")
    parser.add_argument("--instruction-type", choices=("auto", "seen", "unseen"), default="auto",
                        help="auto: clean=seen and randomized=unseen; override both when comparing other splits")
    parser.add_argument("--episodes", type=int, default=100, help="episodes per task per mode")
    parser.add_argument("--seed-offset", type=int, default=0, help="fixed HWM seed-cache slice")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--execute-horizon", type=int, default=16)
    parser.add_argument("--max-joint-step", type=float, help="experimental EEF7 joint displacement limit in radians")
    parser.add_argument("--trace-actions", action="store_true", help="record predicted, commanded and observed actions")
    parser.add_argument("--trace-physics", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="record simulator substeps for an inclusive zero-based action-step range")
    parser.add_argument("--physics-summary", action="store_true",
                        help="summarize joint speeds and contact impulses for each action")
    parser.add_argument("--experimental-self-collision-guard", action="store_true",
                        help="experimentally reject newly sampled self-collisions")
    parser.add_argument("--experimental-short-path-fallback", action="store_true",
                        help="experimentally parameterize short paths when TOPP fails")
    parser.add_argument("--experimental-chunk-blend-steps", type=int, default=0,
                        help="experimentally blend chunk starts from observed pose over N actions")
    parser.add_argument("--experimental-state-source", choices=("actual", "drive_target"), default="actual",
                        help="select EEF8 model state joints; IK always uses actual joints")
    parser.add_argument("--instruction", help="fix the English instruction for a controlled comparison")
    parser.add_argument("--instruction-seed", type=int, help="seed RoboTwin instruction generation")
    parser.add_argument("--task-timeout", type=int, default=14400, help="seconds per task/mode subprocess")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--keep-wrist-images", action="store_true",
                        help="retain wrist RGB in prepared evaluation for comparison")
    parser.add_argument("--skip-render-check", action="store_true", help="only after separately proving rendering")
    parser.add_argument("--list-tasks", action="store_true", help="list the fixed 50-task suite without a runtime")
    parser.add_argument("--dry-run", action="store_true", help="no service connection, GPU or output writes")
    args = parser.parse_args()
    if args.list_tasks:
        print(json.dumps({"benchmark": "robotwin2", "task_count": len(ROBOTWIN_TASKS),
                          "tasks": ROBOTWIN_TASKS}, indent=2))
        return
    if (not args.hwm_root and not args.prepared_seeds) or not args.result_root:
        parser.error("--result-root and either --hwm-root or --prepared-seeds are required")
    if (len(set(args.modes)) != len(args.modes) or args.execute_horizon <= 0
            or (args.max_joint_step is not None and not 0 < args.max_joint_step <= 0.5)
            or (args.instruction is not None and not args.instruction.strip())
            or (args.trace_physics is not None
                and (args.trace_physics[0] < 0 or args.trace_physics[1] < args.trace_physics[0]))
            or not 0 <= args.experimental_chunk_blend_steps <= args.execute_horizon
            or args.task_timeout <= 0 or not 0 < args.port < 65536):
        parser.error("use distinct modes, a positive horizon/timeout and a valid server port")
    if args.prepared_seeds:
        if args.save_video or args.instruction is not None or args.instruction_seed is not None or args.instruction_type != "auto":
            parser.error("prepared seeds use cached instructions, auto split and no video")
        seed_cache = Path(args.prepared_seeds).resolve()
        cache = json.loads(seed_cache.read_text())
        if cache["metadata"]["run_seed"] != args.seed:
            parser.error("--seed must match the prepared cache run seed")
        fixed = prepared_to_fixed(cache)
        driver = HERE.parent / "robotwin2/policy.py"
    else:
        common = Path(args.hwm_root).resolve() / HWM_CLIENT
        seed_cache = common / "valid_seed_cache.json"
        fixed = json.loads(seed_cache.read_text())
        driver = common / "eval_policy_cached.py"
    plan = build_plan(fixed, args.tasks, args.modes, args.episodes, args.seed_offset)
    validate_task_selection(plan, args.tasks, args.modes)
    if args.dry_run:
        print(json.dumps({"simulation_started": False, "result_root": args.result_root,
                          "server": f"{args.host}:{args.port}", "tasks_per_mode": len(plan) // len(args.modes),
                          "planned_episodes": len(plan) * args.episodes,
                          "protocol": describe_protocol(plan, args.train_domain, args.seed_offset,
                                                        instruction_type=args.instruction_type,
                                                        fixed_instruction=args.instruction is not None),
                          "plan": plan}, indent=2))
        return
    run_benchmark(args, plan, seed_cache, driver)


if __name__ == "__main__":
    main()
