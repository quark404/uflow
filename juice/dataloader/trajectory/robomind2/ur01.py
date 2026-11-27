"""Source registration for RoboMind2 r8 UR01."""

from juice.dataloader.trajectory.robomind2.source import ACTION_SEMANTICS, FAMILY
from juice.dataloader.trajectory.sources.base import TrajectorySource


SOURCE = TrajectorySource("robomind2_ur01", FAMILY, native_semantics=ACTION_SEMANTICS)
