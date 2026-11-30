"""RoboTwin runtime adaptation: cameras, embodiment, success state and collision guard."""

from pathlib import Path

import numpy as np

from juice.utils.mosaic import SINGLE_TOP, T_MOSAIC, source_camera_contract


ROBOTWIN_RGB = {"top": "head_camera", "left_wrist": "left_camera", "right_wrist": "right_camera"}


def named_rgb(observation, cameras):
    views = observation["observation"]
    if missing := [name for name in cameras if "rgb" not in views.get(ROBOTWIN_RGB[name], {})]:
        raise ValueError(f"RoboTwin is missing RGB camera slots: {missing}")
    return {name: views[ROBOTWIN_RGB[name]]["rgb"] for name in cameras}


def camera_input_contract(metadata, source=None):
    return source_camera_contract(metadata, source)


def selected_camera_metadata(metadata, source):
    if source not in metadata.get("source_camera_layouts", {}):
        return metadata
    layout, cameras = camera_input_contract(metadata, source)
    return {**metadata, "camera_layout": layout, "cameras": list(cameras),
            "camera_roles": ["main", *cameras[1:]], "image_count": len(cameras)}


def can_defer_observations(metadata):
    return (metadata.get("camera_layout") == T_MOSAIC
            or (metadata.get("camera_roles") == ["main"] and metadata.get("image_count") == 1))


def policy_camera_args(args, metadata):
    if metadata.get("camera_layout") != T_MOSAIC:
        return args
    return {**args,
            "camera": {**args.get("camera", {}), "collect_head_camera": True, "collect_wrist_camera": True},
            "data_type": {**args.get("data_type", {}), "rgb": True}}


def configure_camera_capture(camera, metadata, data_type):
    if (metadata.get("camera_layout") == T_MOSAIC or metadata.get("camera_roles") != ["main"]
            or metadata.get("image_count") != 1
            or any(data_type.get(name) for name in
                   ("third_view", "depth", "mesh_segmentation", "actor_segmentation", "pointcloud"))):
        return

    def main_only(method):
        def capture(*args, **kwargs):
            enabled = camera.collect_wrist_camera
            cameras, names = camera.static_camera_list, camera.static_camera_name
            camera.collect_wrist_camera = False
            selected = [(item, name) for item, name in zip(cameras, names) if name == "head_camera"]
            camera.static_camera_list = [item for item, _ in selected]
            camera.static_camera_name = [name for _, name in selected]
            try:
                return method(*args, **kwargs)
            finally:
                camera.collect_wrist_camera = enabled
                camera.static_camera_list, camera.static_camera_name = cameras, names
        return capture

    camera.update_picture = main_only(camera.update_picture)
    camera.get_rgba = main_only(camera.get_rgba)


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


def initialize_success_state(task_name, task_env):
    if task_name not in ("put_object_cabinet", "place_object_scale", "open_laptop"):
        return
    from envs.utils import ArmTag, get_face_prod

    if task_name == "open_laptop":
        face = get_face_prod(task_env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
        task_env.arm_tag = ArmTag("left" if face > 0 else "right")
    else:
        pose = task_env.object.get_pose().p
        task_env.arm_tag = ArmTag("right" if pose[0] > 0 else "left")
        if task_name == "put_object_cabinet":
            task_env.origin_z = pose[2]


class SelfCollisionGuard:
    def __init__(self, robot, *, spacing=0.03):
        self.robot = robot
        self.planner = robot.left_mplib_planner.planner
        self.spacing = spacing
        joints = robot.left_entity.get_active_joints()
        names = [joint.get_name() for joint in joints]
        if robot.left_entity is not robot.right_entity or set(names) != set(self.planner.user_joint_names):
            raise ValueError("self-collision guard requires the same complete dual-arm articulation")
        self.source_indices = [names.index(name) for name in self.planner.user_joint_names]
        self.arm_indices = [
            [self.planner.user_joint_names.index(f"{prefix}_joint{index}") for index in range(1, 7)]
            for prefix in ("fl", "fr")
        ]

    def collisions(self, state):
        return {tuple(sorted((collision.link_name1, collision.link_name2)))
                for collision in self.planner.check_for_self_collision(state)}

    def filter(self, current, action):
        full = np.asarray(self.robot.left_entity.get_qpos(), dtype=np.float64)[self.source_indices]
        start_collisions = self.collisions(full)
        safe = np.asarray(action, dtype=np.float64).copy()
        fractions = []
        blocked = []
        for arm, offset in enumerate((0, 7)):
            indices = self.arm_indices[arm]
            start = full.copy()
            delta = safe[offset:offset + 6] - start[indices]
            accepted = 0.0
            rejected = set()
            for fraction in (1.0, 0.5, 0.25, 0.125):
                samples = max(1, int(np.ceil(np.max(np.abs(delta)) * fraction / self.spacing)))
                for distance in np.linspace(0, fraction, samples + 1)[1:]:
                    candidate = start.copy()
                    candidate[indices] += distance * delta
                    new_collisions = self.collisions(candidate) - start_collisions
                    if new_collisions:
                        rejected.update(new_collisions)
                        break
                else:
                    accepted = fraction
                    break
            full[indices] = start[indices] + accepted * delta
            safe[offset:offset + 6] = full[indices]
            if accepted < 1:
                safe[offset + 6] = current[offset + 6]
            fractions.append(accepted)
            blocked.append(sorted(rejected))
        return safe, {"fractions": fractions, "new_collision_pairs": blocked}
