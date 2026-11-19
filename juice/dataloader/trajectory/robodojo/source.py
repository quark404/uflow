"""RoboDojo source pending verified training representations."""

from juice.dataloader.trajectory.sources.base import TrajectorySource


class RoboDojoSource(TrajectorySource):
    @property
    def representations(self):
        return ()


SOURCE = RoboDojoSource("robodojo_v21", "robotwin", "posttrain_robodojo",
                        native_semantics="lerobot_action_from_previous_observation")
