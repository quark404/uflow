"""Source registration for RoboMind2 r8 Franka Set1."""

from juice.dataloader.trajectory.robomind2.source import ACTION_SEMANTICS, FAMILY
from juice.dataloader.trajectory.sources.base import TrajectorySource


SOURCE = TrajectorySource("robomind2_franka_set1", FAMILY, native_semantics=ACTION_SEMANTICS)
