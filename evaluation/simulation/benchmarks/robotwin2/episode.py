"""One strict RoboTwin episode, using the runtime's expert and instruction generator."""

import json
import random
import subprocess
import time
from contextlib import contextmanager

from evaluation.simulation.benchmarks.robotwin2.camera import (
    can_defer_observations, configure_camera_capture, policy_camera_args, selected_camera_metadata,
)
from evaluation.simulation.benchmarks.robotwin2.success_state import initialize_success_state


@contextmanager
def timed(timings, name):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] += time.perf_counter() - start


def episode_instruction(upstream, episode, info):
    identity = json.dumps([episode["mode"], episode["task"], episode["seed"],
                           episode["instruction_type"]], ensure_ascii=True, separators=(",", ":"))
    local = random.Random(identity)
    python_state = random.getstate()
    numpy_state = upstream.np.random.get_state()
    try:
        random.seed(local.getrandbits(128))
        upstream.np.random.seed(local.getrandbits(32))
        descriptions = upstream.generate_episode_descriptions(
            episode["task"], [info], episode["instruction_candidate_limit"])
        return str(upstream.np.random.choice(descriptions[0][episode["instruction_type"]]))
    finally:
        random.setstate(python_state)
        upstream.np.random.set_state(numpy_state)


def run_episode(task, args, model, upstream, episode, *, episode_index, count, video_size=None,
                online_expert_check=False, defer_observations=True):
    episode_start = time.perf_counter()
    receipt = {key: episode[key] for key in ("mode", "task", "seed", "shard_id")}
    receipt.update(actual_seed=episode["seed"], instruction=None)
    timings = {name: 0.0 for name in ("t_worker_startup", "t_env_setup", "t_expert_check",
                                      "t_env_step_render", "t_rpc_infer", "t_server_forward", "t_server_queue_wait",
                                      "t_episode_total")}
    receipt["timings"] = timings
    receipt["inference_metrics"] = {"rpc_count": 0, "get_obs_count": 0,
                                    "server_batch_size_sum": 0, "server_batch_size_max": 0}
    model._simulation_timings = timings
    model._simulation_metrics = receipt["inference_metrics"]
    render_freq = args["render_freq"]
    phase = "env_error"
    error_phase = "expert"
    active = False
    video = False
    try:
        args["eval_mode"] = True
        instruction = episode.get("instruction")
        if not instruction or online_expert_check:
            args["render_freq"] = 0
            active = True
            with timed(timings, "t_env_setup"):
                task.setup_demo(now_ep_num=episode_index, seed=episode["seed"], is_test=True, **args)
            with timed(timings, "t_expert_check"):
                info = task.play_once()
                if not task.plan_success:
                    raise RuntimeError("expert_check failed: plan_success=False")
                if not task.check_success():
                    raise RuntimeError("expert_check failed: plan_success=True, check_success=False")
            if not instruction:
                instruction = episode_instruction(upstream, episode, info["info"])
            task.close_env()
            active = False
        args["render_freq"] = render_freq
        error_phase = "policy_setup"
        active = True
        metadata = selected_camera_metadata(model.client.metadata, getattr(model, "unnorm_key", None))
        policy_args = policy_camera_args(args, metadata)
        with timed(timings, "t_env_setup"):
            task.setup_demo(now_ep_num=episode_index, seed=episode["seed"], is_test=True, **policy_args)
        configure_camera_capture(task.cameras, metadata, policy_args.get("data_type", {}))
        if episode.get("instruction") and not online_expert_check:
            initialize_success_state(episode["task"], task)
        receipt["instruction"] = instruction
        task.set_instruction(instruction=instruction)
        if task.eval_video_path is not None:
            process = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                 "-video_size", video_size, "-framerate", "10", "-i", "-", "-pix_fmt", "yuv420p",
                 "-vcodec", "libx264", "-crf", "23", f"{task.eval_video_path}/episode{episode_index}.mp4"],
                stdin=subprocess.PIPE,
            )
            try:
                task._set_eval_video_ffmpeg(process)
            except Exception:
                process.stdin.close()
                process.terminate()
                process.wait()
                raise
            video = True
        phase = "execution_error"
        error_phase = "policy"
        model.start_episode(episode["model_seed"])
        upstream.eval_function_decorator(args["policy_name"], "reset_model")(model)
        evaluate = upstream.eval_function_decorator(args["policy_name"], "eval")
        defer = (defer_observations and can_defer_observations(metadata)
                 and task.eval_video_path is None and not task.render_freq
                 and not task.crazy_random_light and not any(
                     policy_args.get("data_type", {}).get(name) for name in
                     ("third_view", "depth", "mesh_segmentation", "actor_segmentation", "pointcloud")))
        while task.take_action_cnt < task.step_lim:
            observations = []

            def get_observation():
                if not observations:
                    receipt["inference_metrics"]["get_obs_count"] += 1
                    with timed(timings, "t_env_step_render"):
                        observations.append(task.get_obs())
                return observations[0]

            observation = get_observation if defer else get_observation()
            evaluate(task, model, observation)
            if task.eval_success:
                break
        receipt["status"] = "success" if task.eval_success else "policy_fail"
    except (Exception, SystemExit) as error:
        receipt.update(status=phase, error_phase=error_phase, error=f"{type(error).__name__}: {error}")
    finally:
        args["render_freq"] = render_freq
        errors = []
        if video:
            try:
                task._del_eval_video_ffmpeg()
            except Exception as error:
                errors.append(f"video {type(error).__name__}: {error}")
        if active:
            try:
                task.close_env(clear_cache=True)
            except Exception as error:
                errors.append(f"environment {type(error).__name__}: {error}")
        if errors:
            receipt.update(status="env_error", error_phase="cleanup", cleanup_error="; ".join(errors))
        timings["t_episode_total"] = time.perf_counter() - episode_start
        metrics = receipt["inference_metrics"]
        metrics["server_batch_size_mean"] = (
            metrics["server_batch_size_sum"] / metrics["rpc_count"] if metrics["rpc_count"] else None)
    return receipt
