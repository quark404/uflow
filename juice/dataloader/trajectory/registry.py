"""Declarative trajectory source registrations."""

from juice.dataloader.trajectory.sources.base import PendingLeRobotSource

RH20T_NAMES = (
    "rh20t_flexiv", "rh20t_flexiv_v2", "rh20t_ur5", "rh20t_ur5_v2",
    "rh20t_franka", "rh20t_kuka", "rh20t_kuka_v2",
)


def sources(source_type, robodojo_type):
    declarations = [
        ("challenge", "agilex", "pretrain", {"task_names": (
            ("倒水-AH202502130001", "water_pouring"), ("叠毛巾-AH202502130002", "towel_folding"),
            ("叠盘子-AH202501130003", "plates_stacking"), ("叠短裤-AH202503060005", "shorts_folding"),
            ("盖笔帽-AH202501250001", "pen_capping"))}),
        ("challenge_finetune", "agilex", "pretrain", {"task_names": (
            ("water_pouring", "water_pouring"), ("towel_folding", "towel_folding"),
            ("plates_stacking", "plates_stacking"), ("shorts_folding", "shorts_folding"),
            ("pen_capping", "pen_capping"))}),
        ("challenge_self_collect", "agilex", "pretrain", {}),
        ("horizon_beijing", "agilex", "pretrain", {}),
        ("horizon_beijing_piper_x", "agilex", "pretrain", {}),
        ("horizon_grasp_anything", "agilex", "pretrain",
         {"instruction_groups": ("agilex", "horizon_piper_grasp_anything_2025")}),
        ("horizon_shanghai", "agilex", "pretrain", {}),
        ("horizon_shanghai_fold_clothes", "agilex", "pretrain", {}),
        ("agilex", "agilex", "pretrain", {}),
        ("robotwin1_0", "robotwin", "pretrain", {}),
        ("table30v2_aloha", "table30v2", "pretrain", {}),
        ("interna1_agile_split_aloha", "interna1", "pretrain", {}),
        *[(name, "agilex", "pretrain", {}) for name in (
            "horizon_pnp", "horizon_shanghai_lowcam", "horizon_shanghai_highcam",
            "horizon_shanghai_piper_x", "horizon_giga_piper", "horizon_giga_piper_x",
            "horizon_agilex_piper", "horizon_wuwen_piper_x")],
        *[(name, "robotwin", "posttrain", {}) for name in (
            "robotwin2_0", "robotwin2_0_piper", "robotwin2_0_ur5_wsg",
            "robotwin2_0_arx_x5a", "robotwin2_0_franka_panda")],
        ("robotwin2_clean_2500", "robotwin", "posttrain_clean",
         {"native_semantics": "lerobot_action_from_previous_observation"}),
        ("abc130k", "abc130k", None,
         {"native_semantics": "absolute_observed_joint_target_with_master_gripper"}),
        *[(name, name, None, {}) for name in ("agibot", "droid", "egodex")],
        ("interna1_arx_lift2", "interna1", None, {}),
        *[(name, "libero", None, {}) for name in ("libero_goal", "libero_object", "libero_spatial", "libero_10")],
        *[(name, "table30v2", None, {}) for name in ("table30v2_ur5", "table30v2_arx5", "table30v2_dos_w1")],
        *[(name, "behavior", None, {}) for name in ("behavior_manipulation", "behavior_navigation")],
        *[(name, "rh20t", None, {}) for name in RH20T_NAMES],
        ("robocasa_pretrain", "robocasa", None, {"record_filters": (("if_mobile", False), ("if_mimicgen", False))}),
        ("robocasa_pretrain_mg", "robocasa", None, {"record_filters": (("if_mobile", False), ("if_mimicgen", True))}),
        ("robocasa_target", "robocasa", None, {"record_filters": (("if_mobile", False),)}),
        ("robodojo_v21", "robotwin", "posttrain_robodojo",
         {"native_semantics": "lerobot_action_from_previous_observation"}),
        *[(name, "robomind2", None, {"native_semantics": "absolute_observed_joint_target_with_master_gripper"})
          for name in ("robomind2_franka_set1", "robomind2_franka_set2", "robomind2_ur01", "robomind2_ur03")],
    ]
    registered = {
        name: (robodojo_type if name == "robodojo_v21" else source_type)(name, family, stage, **options)
        for name, family, stage, options in declarations
    }
    registered["libero_plus"] = PendingLeRobotSource(
        "libero_plus", "libero_plus", native_semantics="native_delta_pose_command")
    return registered
