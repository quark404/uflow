"""Source registration for RoboMind2 r8 Franka Set2."""

from juice.dataloader.trajectory.robomind2.source import ACTION_SEMANTICS, FAMILY, NAME
from juice.dataloader.trajectory.sources.base import TrajectorySource


SOURCE = TrajectorySource(NAME, FAMILY, native_semantics=ACTION_SEMANTICS)
