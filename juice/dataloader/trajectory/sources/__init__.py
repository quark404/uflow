"""Explicit dataset interfaces; registration alone never selects a training source."""

from juice.dataloader.trajectory.registry import sources
from juice.dataloader.trajectory.sources.base import RoboDojoSource, TrajectorySource


SOURCES = sources(TrajectorySource, RoboDojoSource)
SOURCE_MODULES = {name: "juice.dataloader.trajectory.registry" for name in SOURCES}


def get_source(name):
    return SOURCES[name]


def stage_sources(stage):
    return tuple(name for name, source in SOURCES.items() if source.stage == stage)


def action_sources():
    return tuple(name for name, source in SOURCES.items() if source.representations)
