"""Initialize success-check fields normally set by the expert."""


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
