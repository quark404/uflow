from juice.dataloader.trajectory.sources.base import TrajectorySource

SOURCE = TrajectorySource(
    "robocasa_pretrain", "robocasa", record_filters=(("if_mobile", False), ("if_mimicgen", False)))
