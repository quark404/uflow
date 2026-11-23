"""RoboTwin2 adapter: named RGB observations, language and absolute dual-arm controls."""

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from deployment.model_server.protocol import PolicyConnection
from evaluation.simulation.benchmarks.robotwin2.camera import SINGLE_TOP, T_MOSAIC, camera_input_contract, named_rgb
from evaluation.simulation.core.base import PolicyClient


class ModelClient:
    def __init__(self, host="127.0.0.1", port=5694, *, unnorm_key=None, execute_horizon=None,
                 connection: PolicyClient | None = None, smoke_abc=False, max_joint_step=None):
        self.client = connection if connection is not None else PolicyConnection(host, port)
        metadata = self.client.metadata
        keys = metadata.get("available_unnorm_keys", [])
        self.unnorm_key = unnorm_key or metadata.get("default_unnorm_key")
        if self.unnorm_key not in keys:
            raise ValueError("select an explicit RoboTwin unnorm_key from server metadata")
        self.camera_layout, self.cameras = camera_input_contract(metadata, self.unnorm_key)
        contract = metadata.get("action_contracts", {}).get(self.unnorm_key)
        action_format, width = metadata.get("action_format"), metadata.get("action_native_dim")
        self.smoke_abc = smoke_abc
        self.eef_solver = None
        self.eef8 = False
        self.proprio_enabled = bool(metadata.get("proprio_enabled"))
        if contract is not None:
            expected_fields = [f"{arm}_{field}" for arm in ("left", "right")
                               for field in [*(f"joint_{number}" for number in range(1, 7)), "gripper"]]
            semantics = ("absolute_observed_joint_target_with_master_gripper" if smoke_abc
                         else "absolute_observed_joint_target")
            valid = (contract.get("fields") == expected_fields
                     and contract.get("semantics") in (semantics, f"hwm_joint_target:joint:{semantics}"))
            action_format, width = ("holobrain_joint_qpos" if valid else "source_native"), len(contract["scale"])
            eef_fields = [f"arm_{arm}_{field}" for arm in (0, 1)
                          for field in ("x", "y", "z", "rotvec_x", "rotvec_y", "rotvec_z", "gripper")]
            if (self.unnorm_key == "robotwin2_0" and not smoke_abc and contract.get("fields") == eef_fields
                    and contract.get("semantics") == "hwm_joint_target:eef7:absolute_observed_joint_target"
                    and width == 14):
                from evaluation.simulation.benchmarks.robotwin2.kinematics import RobotwinEEF7

                urdf = os.environ.get("UFLOW_ROBOTWIN_EEF_URDF")
                if not urdf:
                    raise ValueError("EEF7 requires UFLOW_ROBOTWIN_EEF_URDF and a verified simulator")
                RobotwinEEF7.verify_simulator()
                self.eef_solver = RobotwinEEF7(urdf)
                action_format = "robotwin_eef7"
            eef8_fields = [f"arm_{arm}_{field}" for arm in (0, 1)
                           for field in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")]
            eef8_contracts = {
                "robotwin2_0": ("hwm_joint_target:eef8:absolute_observed_joint_target",
                                "actual_observed_state_at_t_not_master_or_command"),
                "robotwin2_clean_2500": ("hwm_joint_target:eef8:lerobot_action_from_previous_observation",
                                         "source_observation_state_at_t_physical_provenance_unknown"),
            }
            expected_eef8 = eef8_contracts.get(self.unnorm_key)
            if (expected_eef8 and not smoke_abc and contract.get("fields") == eef8_fields
                    and contract.get("semantics") == expected_eef8[0]
                    and width == 16):
                from evaluation.simulation.benchmarks.robotwin2.kinematics import RobotwinEEF7

                urdf = os.environ.get("UFLOW_ROBOTWIN_EEF_URDF")
                if not urdf:
                    raise ValueError("EEF8 requires UFLOW_ROBOTWIN_EEF_URDF and a verified simulator")
                RobotwinEEF7.verify_simulator()
                self.eef_solver = RobotwinEEF7(urdf)
                self.eef8 = True
                action_format = "robotwin_eef8"
                if self.proprio_enabled:
                    state_contract = contract.get("state_normalization") or {}
                    if (state_contract.get("fields") != eef8_fields
                            or state_contract.get("semantics") != expected_eef8[1]):
                        raise ValueError("EEF8 state requires the matching observed-state normalization contract")
        source_valid = self.unnorm_key == "abc130k" if smoke_abc else self.unnorm_key.startswith("robotwin")
        if (not source_valid or action_format not in ("holobrain_joint_qpos", "robotwin_eef7", "robotwin_eef8")
                or width != (16 if self.eef8 else 14) or (self.proprio_enabled and not self.eef8)):
            raise ValueError("RoboTwin requires its own verified absolute qpos, EEF7 or EEF8 profile; no delta/ABC conversion")
        horizon = metadata["action_chunk_size"]
        self.execute_horizon = horizon if execute_horizon is None else execute_horizon
        if type(self.execute_horizon) is not int or not 0 < self.execute_horizon <= horizon:
            raise ValueError("execute_horizon must lie within the server action horizon")
        if max_joint_step is not None and not 0 < max_joint_step <= 0.5:
            raise ValueError("max_joint_step must be in (0, 0.5] radians")
        if max_joint_step is not None and self.eef_solver is None:
            raise ValueError("max_joint_step requires an EEF7 policy")
        self.max_joint_step = max_joint_step
        self.blend_steps = int(os.environ.get("UFLOW_ROBOTWIN_CHUNK_BLEND_STEPS", "0"))
        self.executed_actions = 0
        self.episode_seed = None
        self.replan_idx = 0
        self.reset("")

    def start_episode(self, episode_seed):
        self.episode_seed = episode_seed
        self.replan_idx = 0
        self.reset("")

    def reset(self, task_description=""):
        self.task_description, self.chunk, self.offset, self.last_step = task_description, None, 0, None
        self.last_ik = None
        self.last_action_trace = None
        self.transition_steps = 0
        self.blend_origin = None

    def close(self):
        self.client.close()

    def step(self, example, step=0, current_qpos=None, state_qpos=None):
        if self.smoke_abc and self.executed_actions:
            raise RuntimeError("ABC cross-source smoke permits only one action, not a RoboTwin benchmark rollout")
        instruction = example["lang"]
        if instruction != self.task_description or (self.last_step is not None and step != self.last_step + 1):
            self.reset(instruction)
        new_chunk = self.chunk is None or self.offset >= self.execute_horizon
        if new_chunk:
            image_key = "images_by_camera" if self.camera_layout == T_MOSAIC else "image"
            if callable(example.get(image_key)):
                example = {**example, image_key: example[image_key]()}
            if getattr(self, "proprio_enabled", False):
                if current_qpos is None:
                    raise ValueError("EEF8 state conditioning requires observed simulator joints")
                state_qpos = state_qpos() if callable(state_qpos) else state_qpos
                state_qpos = current_qpos if state_qpos is None else state_qpos
                example = {**example, "state": self.eef_solver.eef8_from_joints(state_qpos)}
                self.last_state_input = np.asarray(example["state"]).tolist()
                self.last_state_qpos = np.asarray(state_qpos).tolist()
            request = {"examples": [example], "unnorm_key": self.unnorm_key}
            if self.episode_seed is not None:
                request.update(episode_seed=self.episode_seed, replan_idx=self.replan_idx)
            started = time.perf_counter()
            response = self.client.predict_action(request)
            if hasattr(self, "_simulation_timings"):
                self._simulation_timings["t_rpc_infer"] += time.perf_counter() - started
                previous = self._simulation_timings["t_server_forward"]
                forward = response.get("timings", {}).get("t_server_forward")
                self._simulation_timings["t_server_forward"] = (
                    previous + forward if previous is not None and forward is not None else None)
                if "t_server_queue_wait" in self._simulation_timings:
                    self._simulation_timings["t_server_queue_wait"] += response.get("timings", {}).get(
                        "t_server_queue_wait", 0.0)
            if hasattr(self, "_simulation_metrics"):
                metrics = self._simulation_metrics
                size = response.get("timings", {}).get("server_batch_size", 1)
                metrics["rpc_count"] += 1
                metrics["server_batch_size_sum"] += size
                metrics["server_batch_size_max"] = max(metrics["server_batch_size_max"], size)
            if response.get("ok") is not True:
                raise RuntimeError(response.get("error", {}).get("message", "policy server failed"))
            actions = np.asarray(response["data"]["actions"])
            if actions.shape != (1, self.client.metadata["action_chunk_size"], 16 if getattr(self, "eef8", False) else 14) or not np.isfinite(actions).all():
                raise ValueError("policy server returned invalid physical qpos chunk")
            if self.episode_seed is not None:
                self.replan_idx += 1
            self.chunk, self.offset = actions[0], 0
        chunk_offset = self.offset
        action = self.chunk[self.offset].copy()
        if self.eef_solver is not None:
            if current_qpos is None:
                raise ValueError("EEF7 IK requires current observed simulator joint positions")
            if getattr(self, "eef8", False):
                action = self.eef_solver.eef8_to_eef7(action)
            predicted_grippers = action[[6, 13]].copy()
            action[[6, 13]] = np.clip(predicted_grippers, 0.0, 1.0)
            if getattr(self, "blend_steps", 0):
                if new_chunk:
                    self.blend_origin = self.eef_solver.pose_from_joints(current_qpos)
                action = self.eef_solver.blend_pose(
                    self.blend_origin, action, min(1.0, (chunk_offset + 1) / self.blend_steps))
            commanded_eef7 = action.copy()
            try:
                action, diagnostics, fraction = self.eef_solver.solve_transition(action, current_qpos)
                ik_action = action.copy()
                joint_fraction = 1.0
                if self.max_joint_step is not None:
                    joint_indices = [*range(6), *range(7, 13)]
                    delta = action[joint_indices] - np.asarray(current_qpos)[joint_indices]
                    largest = float(np.max(np.abs(delta)))
                    if largest > self.max_joint_step:
                        joint_fraction = self.max_joint_step / largest
                        action[joint_indices] = np.asarray(current_qpos)[joint_indices] + delta * joint_fraction
                        action[[6, 13]] = np.clip(np.asarray(current_qpos)[[6, 13]], 0, 1)
                partial = fraction < 1 or joint_fraction < 1
                if partial and self.transition_steps >= 8:
                    print(f"[POLICY_REPLAN] step={step} chunk_offset={self.offset} reason=transition_limit",
                          flush=True)
                    self.reset(instruction)
                    return self.step(example, step, current_qpos=current_qpos, state_qpos=state_qpos)
            except ValueError as error:
                trace_path = os.environ.get("UFLOW_ROBOTWIN_IK_FAILURE_PATH")
                if trace_path:
                    trace = {"step": step, "chunk_offset": self.offset, "instruction": instruction,
                             "predicted_eef7": (self.eef_solver.eef8_to_eef7(self.chunk[self.offset])
                                                if getattr(self, "eef8", False)
                                                else self.chunk[self.offset]).tolist(),
                             "commanded_eef7": commanded_eef7.tolist(),
                             "current_qpos": np.asarray(current_qpos).tolist(), "error": str(error)}
                    if getattr(self, "eef8", False):
                        trace["predicted_eef8"] = self.chunk[self.offset].tolist()
                    with Path(trace_path).open("a", encoding="utf-8") as output:
                        output.write(json.dumps(trace, ensure_ascii=False) + "\n")
                raise
            self.last_ik = {"predicted_grippers": predicted_grippers.tolist(),
                            "commanded_grippers": action[[6, 13]].tolist(), "arms": diagnostics,
                            "target_fraction": fraction, "joint_fraction": joint_fraction}
            self.last_action_trace = {"step": step, "chunk_offset": chunk_offset, "new_chunk": new_chunk,
                                      "predicted_eef7": (self.eef_solver.eef8_to_eef7(self.chunk[chunk_offset])
                                                         if getattr(self, "eef8", False)
                                                         else self.chunk[chunk_offset]).tolist(),
                                      "current_qpos": np.asarray(current_qpos).tolist(),
                                      "ik_qpos": ik_action.tolist(), "commanded_qpos": action.tolist(),
                                      "target_fraction": fraction, "joint_fraction": joint_fraction}
            if self.eef8:
                self.last_action_trace["predicted_eef8"] = self.chunk[chunk_offset].tolist()
            if new_chunk and self.proprio_enabled:
                self.last_action_trace.update(state_qpos=self.last_state_qpos, state_eef8=self.last_state_input)
            if partial:
                self.transition_steps += 1
            else:
                self.transition_steps = 0
        elif current_qpos is not None:
            self.last_action_trace = {"step": step, "chunk_offset": chunk_offset, "new_chunk": new_chunk,
                                      "predicted_qpos": action.tolist(),
                                      "current_qpos": np.asarray(current_qpos).tolist(),
                                      "commanded_qpos": action.tolist()}
        if self.eef_solver is None or not partial:
            self.offset += 1
        self.last_step = step
        self.executed_actions += 1
        return action


def get_model(usr_args):
    return ModelClient(host=usr_args.get("host", "127.0.0.1"), port=usr_args.get("port", 5694),
                       unnorm_key=usr_args.get("unnorm_key"), execute_horizon=usr_args.get("execute_horizon"),
                       smoke_abc=usr_args.get("smoke_abc", False),
                       max_joint_step=usr_args.get("max_joint_step"))


def reset_model(model):
    model.reset("")


def observed_qpos(robot):
    names = [[joint.get_name() for joint in joints] for joints in (robot.left_arm_joints, robot.right_arm_joints)]
    if names != [[f"{arm}_joint{index}" for index in range(1, 7)] for arm in ("fl", "fr")]:
        raise ValueError("simulator joint order differs from RoboTwin EEF7 training")
    return robot.get_left_arm_real_jointState() + robot.get_right_arm_real_jointState()


def short_path_trajectory(path, step, velocity_limits, acceleration_limits):
    path = np.asarray(path, dtype=np.float64)
    velocity = np.asarray(velocity_limits, dtype=np.float64)
    acceleration = np.asarray(acceleration_limits, dtype=np.float64)
    if (path.ndim != 2 or path.shape[0] != 2 or velocity.shape != path.shape[1:]
            or acceleration.shape != velocity.shape or not np.isfinite(path).all()
            or not np.isfinite(velocity).all() or not np.isfinite(acceleration).all()
            or np.any(velocity <= 0) or np.any(acceleration <= 0) or not np.isfinite(step) or step <= 0):
        raise ValueError("short-path fallback requires finite two-point paths and positive planner limits")
    delta = path[1] - path[0]
    duration = max(0.1, float(np.max(3 * np.abs(delta) / velocity)),
                   float(np.max(np.sqrt(12 * np.abs(delta) / acceleration))))
    times = np.linspace(0, duration, max(2, int(np.ceil(duration / step)) + 1))
    phase = times / duration
    position = path[0] + (3 * phase**2 - 2 * phase**3)[:, None] * delta
    speed = ((6 * phase - 6 * phase**2) / duration)[:, None] * delta
    accel = ((6 - 12 * phase) / duration**2)[:, None] * delta
    return times, position, speed, accel, duration


def trace_planner_errors(robot):
    for arm in ("left", "right"):
        planner = getattr(robot, f"{arm}_mplib_planner")
        if getattr(planner, "_uflow_traced", False):
            continue
        original = planner.TOPP

        def traced(*args, original=original, arm=arm, planner=planner, **kwargs):
            try:
                return original(*args, **kwargs)
            except Exception as error:
                path = np.asarray(args[0])
                movement = float(np.max(np.abs(path[-1] - path[0])))
                print(f"[TOPP_ERROR] arm={arm} max_delta={movement:.6f} "
                      f"type={type(error).__name__} error={error}", file=sys.stderr, flush=True)
                trace_path = os.environ.get("UFLOW_ROBOTWIN_TOPP_FAILURE_PATH")
                if trace_path:
                    trace = {"arm": arm, "path": path.tolist(), "max_delta_rad": movement,
                             "error": str(error)}
                    with Path(trace_path).open("a", encoding="utf-8") as output:
                        output.write(json.dumps(trace, ensure_ascii=False) + "\n")
                if (os.environ.get("UFLOW_ROBOTWIN_SHORT_PATH_FALLBACK") == "1"
                        and isinstance(error, RuntimeError) and str(error) == "Fail to parameterize path"
                        and path.ndim == 2 and path.shape[0] == 2 and 1e-6 < movement <= 0.005):
                    try:
                        limits = planner.planner
                        result = short_path_trajectory(path, args[1] if len(args) > 1 else kwargs.get("step", 0.1),
                                                       limits.joint_vel_limits, limits.joint_acc_limits)
                    except (AttributeError, TypeError, ValueError) as fallback_error:
                        raise SystemExit(f"RoboTwin {arm} short-path fallback failed") from fallback_error
                    print(f"[TOPP_SHORT_PATH_FALLBACK] arm={arm} max_delta={movement:.6f} "
                          f"duration={result[-1]:.6f}", flush=True)
                    return result
                if isinstance(error, RuntimeError) and str(error) == "Fail to parameterize path" and movement > 1e-6:
                    # The pinned RoboTwin take_action catches this exception
                    # and leaves this arm stationary for the current action.
                    print(f"[TOPP_FAILED_SKIPPED] arm={arm} max_delta={movement:.6f}", flush=True)
                    raise
                if movement > 1e-6:
                    raise SystemExit(f"RoboTwin {arm} arm TOPP failed for a nonzero command") from error
                print(f"[TOPP_NEAR_ZERO_SKIPPED] arm={arm} max_delta={movement:.6f}", flush=True)
                raise

        planner.TOPP = traced
        planner._uflow_traced = True


@contextmanager
def trace_physics(task_env, step):
    setting = os.environ.get("UFLOW_ROBOTWIN_PHYSICS_TRACE")
    if not setting:
        yield
        return
    path, first, last = json.loads(setting)
    if not first <= step <= last:
        yield
        return
    robot, scene = task_env.robot, task_env.scene
    original = scene.step
    substep = 0

    def snapshot():
        arms = {}
        for arm in ("left", "right"):
            entity = getattr(robot, f"{arm}_entity")
            joints = getattr(robot, f"{arm}_arm_joints")
            active = entity.get_active_joints()
            indices = [active.index(joint) for joint in joints]
            arms[arm] = {"qpos": np.asarray(entity.get_qpos())[indices].tolist(),
                         "qvel": np.asarray(entity.get_qvel())[indices].tolist(),
                         "drive_target": [float(joint.get_drive_target()[0]) for joint in joints],
                         "drive_velocity": [float(joint.get_drive_velocity_target()[0]) for joint in joints]}
        return arms

    with Path(path).open("a", encoding="utf-8") as output:
        def traced_step():
            nonlocal substep
            before = snapshot()
            original()
            contacts = []
            for contact in scene.get_contacts():
                impulse = sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
                if impulse > 1e-8:
                    contacts.append({"bodies": [body.get_name() for body in contact.bodies],
                                     "impulse": impulse})
            contacts.sort(key=lambda contact: contact["impulse"], reverse=True)
            output.write(json.dumps({"step": step, "substep": substep, "before": before,
                                     "after": snapshot(), "contacts": contacts[:20]}) + "\n")
            substep += 1

        scene.step = traced_step
        try:
            yield
        finally:
            scene.step = original


@contextmanager
def summarize_physics(task_env, step):
    path = os.environ.get("UFLOW_ROBOTWIN_PHYSICS_SUMMARY_PATH")
    if not path:
        yield
        return
    robot, scene = task_env.robot, task_env.scene
    original = scene.step
    indices = {
        arm: [getattr(robot, f"{arm}_entity").get_active_joints().index(joint)
              for joint in getattr(robot, f"{arm}_arm_joints")]
        for arm in ("left", "right")
    }
    summary = {"step": step, "substeps": 0, "max_joint_speed": {"left": 0.0, "right": 0.0},
               "max_contact_impulse": 0.0, "max_contact_bodies": []}

    def measured_step():
        original()
        summary["substeps"] += 1
        for arm in ("left", "right"):
            velocity = np.asarray(getattr(robot, f"{arm}_entity").get_qvel())[indices[arm]]
            summary["max_joint_speed"][arm] = max(summary["max_joint_speed"][arm],
                                                  float(np.max(np.abs(velocity))))
        for contact in scene.get_contacts():
            impulse = sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
            if impulse > summary["max_contact_impulse"]:
                summary["max_contact_impulse"] = impulse
                summary["max_contact_bodies"] = [body.get_name() for body in contact.bodies]

    scene.step = measured_step
    try:
        yield
    finally:
        scene.step = original
        with Path(path).open("a", encoding="utf-8") as output:
            output.write(json.dumps(summary) + "\n")


def eval(task_env, model, observation):
    get_observation = observation if callable(observation) else lambda: observation
    if getattr(model, "camera_layout", SINGLE_TOP) == T_MOSAIC:
        image_key = "images_by_camera"
        image = lambda: named_rgb(get_observation(), model.cameras)
    else:
        image_key = "image"
        image = lambda: [get_observation()["observation"]["head_camera"]["rgb"]]
    example = {"lang": task_env.get_instruction(),
               image_key: image if callable(observation) else image()}
    if task_env.take_action_cnt == 0:
        print(f"[POLICY_INSTRUCTION] {json.dumps(example['lang'], ensure_ascii=False)}", flush=True)
    current_qpos = None
    action_trace_path = os.environ.get("UFLOW_ROBOTWIN_ACTION_TRACE_PATH")
    if model.eef_solver is not None or action_trace_path:
        current_qpos = observed_qpos(task_env.robot)
    if model.eef_solver is not None:
        trace_planner_errors(task_env.robot)
    planner_start_qpos = None
    if action_trace_path and current_qpos is not None:
        planner_start_qpos = (task_env.robot.get_left_arm_jointState()
                              + task_env.robot.get_right_arm_jointState())
    state_qpos = None
    if model.proprio_enabled and os.environ.get("UFLOW_ROBOTWIN_STATE_SOURCE") == "drive_target":
        state = lambda: get_observation()["joint_action"]["vector"]
        state_qpos = state if callable(observation) else state()
    step = task_env.take_action_cnt
    action = model.step(example, step, current_qpos=current_qpos, state_qpos=state_qpos)
    if os.environ.get("UFLOW_ROBOTWIN_SELF_COLLISION_GUARD") == "1":
        from evaluation.simulation.benchmarks.robotwin2.collision import SelfCollisionGuard

        if model.eef_solver is None:
            raise ValueError("experimental self-collision guard requires EEF7")
        if getattr(model, "collision_guard", None) is None or model.collision_guard.robot is not task_env.robot:
            model.collision_guard = SelfCollisionGuard(task_env.robot)
        action, guard = model.collision_guard.filter(current_qpos, action)
        model.last_action_trace["collision_guard"] = guard
        model.last_action_trace["commanded_qpos"] = action.tolist()
    with summarize_physics(task_env, step), trace_physics(task_env, step):
        started = time.perf_counter()
        try:
            task_env.take_action(action, action_type="qpos")
        finally:
            if hasattr(model, "_simulation_timings"):
                model._simulation_timings["t_env_step_render"] += time.perf_counter() - started
    if action_trace_path and model.last_action_trace is not None:
        trace = {**model.last_action_trace,
                 "planner_start_qpos": np.asarray(planner_start_qpos).tolist(),
                 "observed_after_qpos": np.asarray(observed_qpos(task_env.robot)).tolist()}
        if type(task_env).__name__ == "adjust_bottle":
            trace["bottle_functional_point"] = np.asarray(task_env.bottle.get_functional_point(0)).tolist()
            trace["bottle_target_side"] = "right" if task_env.qpose_tag == 1 else "left"
            trace["right_tcp_pose"] = np.asarray(task_env.robot.get_right_tcp_pose()).tolist()
        with Path(action_trace_path).open("a", encoding="utf-8") as output:
            output.write(json.dumps(trace, ensure_ascii=False) + "\n")
    trace_path = os.environ.get("UFLOW_ROBOTWIN_IK_TRANSITION_PATH")
    if trace_path and model.last_ik is not None and model.last_ik["target_fraction"] < 1:
        trace = {"step": step, "chunk_offset": model.offset, "fraction": model.last_ik["target_fraction"],
                 "transition_steps": model.transition_steps, "diagnostics": model.last_ik["arms"],
                 "current_qpos": np.asarray(current_qpos).tolist(), "commanded_qpos": action.tolist(),
                 "observed_after_qpos": np.asarray(observed_qpos(task_env.robot)).tolist()}
        with Path(trace_path).open("a", encoding="utf-8") as output:
            output.write(json.dumps(trace, ensure_ascii=False) + "\n")
