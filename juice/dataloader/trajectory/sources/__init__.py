"""Explicit dataset interfaces; registration alone never selects a training source."""

from juice.dataloader.trajectory.abc130k import source as abc130k
from juice.dataloader.trajectory.agibot import source as agibot
from juice.dataloader.trajectory.droid import source as droid
from juice.dataloader.trajectory.egodex import source as egodex
from juice.dataloader.trajectory.behavior import behavior_manipulation, behavior_navigation
from juice.dataloader.trajectory.horizon_manipulation import (
    agilex, challenge, challenge_finetune, challenge_self_collect,
    horizon_agilex_piper, horizon_beijing, horizon_beijing_piper_x, horizon_giga_piper,
    horizon_giga_piper_x, horizon_grasp_anything, horizon_pnp, horizon_shanghai,
    horizon_shanghai_fold_clothes, horizon_shanghai_highcam, horizon_shanghai_lowcam,
    horizon_shanghai_piper_x, horizon_wuwen_piper_x,
)
from juice.dataloader.trajectory.interna1 import interna1_agile_split_aloha, interna1_arx_lift2
from juice.dataloader.trajectory.libero import libero_10, libero_goal, libero_object, libero_spatial
from juice.dataloader.trajectory.rh20t import (
    rh20t_flexiv, rh20t_flexiv_v2, rh20t_franka, rh20t_kuka, rh20t_kuka_v2,
    rh20t_ur5, rh20t_ur5_v2,
)
from juice.dataloader.trajectory.robocasa import robocasa_pretrain, robocasa_pretrain_mg, robocasa_target
from juice.dataloader.trajectory.robodojo import source as robodojo
from juice.dataloader.trajectory.robomind2 import franka_set1, franka_set2, ur01, ur03
from juice.dataloader.trajectory.robotwin import (
    robotwin1_0, robotwin2_0, robotwin2_clean_2500, robotwin2_0_arx_x5a, robotwin2_0_franka_panda,
    robotwin2_0_piper, robotwin2_0_ur5_wsg,
)
from juice.dataloader.trajectory.table30 import (
    table30v2_aloha, table30v2_arx5,
    table30v2_dos_w1, table30v2_ur5,
)


MODULES = (
    challenge, challenge_finetune, challenge_self_collect,
    horizon_beijing, horizon_beijing_piper_x, horizon_grasp_anything, horizon_shanghai,
    horizon_shanghai_fold_clothes, agilex, robotwin1_0, table30v2_aloha,
    interna1_agile_split_aloha, horizon_pnp, horizon_shanghai_lowcam,
    horizon_shanghai_highcam, horizon_shanghai_piper_x, horizon_giga_piper,
    horizon_giga_piper_x, horizon_agilex_piper, horizon_wuwen_piper_x,
    robotwin2_0, robotwin2_0_piper, robotwin2_0_ur5_wsg,
    robotwin2_0_arx_x5a, robotwin2_0_franka_panda,
    robotwin2_clean_2500,
    abc130k, agibot, droid, egodex, interna1_arx_lift2,
    libero_goal, libero_object, libero_spatial, libero_10,
    table30v2_ur5, table30v2_arx5, table30v2_dos_w1,
    behavior_manipulation, behavior_navigation, rh20t_flexiv, rh20t_flexiv_v2,
    rh20t_ur5, rh20t_ur5_v2, rh20t_franka, rh20t_kuka, rh20t_kuka_v2,
    robocasa_pretrain, robocasa_pretrain_mg, robocasa_target, robodojo, franka_set1, franka_set2, ur01, ur03,
)
SOURCES = {module.SOURCE.name: module.SOURCE for module in MODULES}
SOURCE_MODULES = {module.SOURCE.name: module.__name__ for module in MODULES}


def get_source(name):
    return SOURCES[name]


def stage_sources(stage):
    return tuple(name for name, source in SOURCES.items() if source.stage == stage)


def action_sources():
    return tuple(name for name, source in SOURCES.items() if source.representations)
