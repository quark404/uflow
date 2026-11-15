from juice.dataloader.trajectory.sources.base import TrajectorySource

SOURCE = TrajectorySource(
    "horizon_grasp_anything", "agilex", "pretrain",
    instruction_groups=("agilex", "horizon_piper_grasp_anything_2025"),
)
