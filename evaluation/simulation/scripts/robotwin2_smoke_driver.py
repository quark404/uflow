"""HWM driver hook: real observation, one policy request, one take_action call."""

import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image


def local_embodiment(args, root):
    source = Path(args["left_robot_file"]).resolve()
    destination = root / "runtime" / source.name
    destination.mkdir(parents=True)
    for path in source.iterdir():
        target = destination / path.name
        if path.name.startswith("curobo") and path.suffix == ".yml":
            content = path.read_text()
            old_root = "/horizon-bucket/robot_lab/users/sen.wang-labs/starVLA/RoboTwin"
            target.write_text(content.replace(old_root, str(Path.cwd())))
        else:
            target.symlink_to(path)
    args.update(left_robot_file=str(destination), right_robot_file=str(destination))


def one_action(task_name, task_env, args, model, st_seed, test_num=1,
               video_size=None, instruction_type=None):
    root = Path(os.environ["ROBOTWIN_EVAL_RESULT_ROOT"])
    seed = int(os.environ["ROBOTWIN_SMOKE_SEED"])
    receipt = {"benchmark": "robotwin2", "scope": "one_action_connectivity_only",
               "cross_source": model.smoke_abc, "task": task_name, "mode": args["task_config"],
               "seed": seed, "status": "running", "executed_actions": 0, "policy_requests": 0,
               "task_success_rate": None, "policy_metadata": model.client.metadata}
    started = time.monotonic()
    initialized = False
    before = None
    try:
        args.update(eval_mode=True, collect_data=False)
        local_embodiment(args, root)
        task_env.suc, task_env.test_num = 0, 0
        task_env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
        initialized = True
        task_env.set_instruction(instruction="Adjust the bottle.")
        observation = task_env.get_obs()
        before = np.array(task_env.robot.get_left_arm_real_jointState()
                          + task_env.robot.get_right_arm_real_jointState())
        image = observation["observation"]["head_camera"]["rgb"]
        Image.fromarray(image).save(root / "before.png")
        example = {"lang": task_env.get_instruction(), "image": [image]}
        inference_start = time.monotonic()
        if model.eef_solver is not None:
            from evaluation.simulation.benchmark.robotwin2 import observed_qpos

            before = np.array(observed_qpos(task_env.robot))
        action = model.step(example, step=task_env.take_action_cnt,
                            current_qpos=before if model.eef_solver is not None else None)
        receipt.update(policy_requests=1, inference_seconds=time.monotonic() - inference_start,
                       instruction=example["lang"], instruction_source="fixed_smoke_not_official_scoring",
                       observation_shape=list(image.shape), requested_qpos=action.tolist(),
                       predicted_chunk_shape=list(model.chunk.shape))
        if model.last_ik is not None:
            receipt.update(predicted_eef7=model.chunk[0].tolist(), ik=model.last_ik)
        execution_start = time.monotonic()
        initial_count = task_env.take_action_cnt
        task_env.take_action(action, action_type="qpos")
        observation = task_env.get_obs()
        after = np.array(task_env.robot.get_left_arm_real_jointState()
                         + task_env.robot.get_right_arm_real_jointState())
        Image.fromarray(observation["observation"]["head_camera"]["rgb"]).save(root / "after.png")
        np.savez(root / "action_trace.npz", before=before, requested=action, after=after,
                 predicted_chunk=model.chunk)
        count = task_env.take_action_cnt - initial_count
        moved = float(np.max(np.abs(after - before)))
        receipt.update(executed_actions=count, execution_seconds=time.monotonic() - execution_start,
                       observed_joint_before=before.tolist(), observed_joint_after=after.tolist(),
                       joint_observation_source="get_left/right_arm_real_jointState",
                       maximum_joint_change=moved, simulator_success_at_stop=bool(task_env.eval_success))
        if count != 1 or moved <= 1e-6:
            raise RuntimeError("one-action smoke did not produce exactly one action and observed robot movement")
        receipt["status"] = "passed"
        return seed, 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
        if before is not None and np.isfinite(before).all():
            receipt["observed_joint_before"] = before.tolist()
        if model.chunk is not None and np.isfinite(model.chunk).all():
            receipt["predicted_chunk"] = model.chunk.tolist()
        raise
    finally:
        receipt["elapsed_seconds"] = time.monotonic() - started
        with (root / "smoke.json").open("x") as output:
            json.dump(receipt, output, ensure_ascii=False, indent=2, allow_nan=False)
        model.close()
        if initialized:
            task_env.close_env()


if __name__ == "__main__":
    import sys

    import eval_policy as upstream

    upstream.eval_policy = one_action
    upstream.main(upstream.parse_args_and_config())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
