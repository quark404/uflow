from juice.dataloader.trajectory.sources.base import TrajectorySource

SOURCE = TrajectorySource("robocasa_target", "robocasa", record_filters=(("if_mobile", False),))
