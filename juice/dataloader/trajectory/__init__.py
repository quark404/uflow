"""Read-only source adapters and per-run trajectory task indexes."""

from juice.dataloader.trajectory.common.normalization import normalize_episode_actions, register_action_normalizer

__all__ = ["build_task_dataset", "build_episode_dataset", "normalize_episode_actions", "register_action_normalizer"]


def __getattr__(name):
    """Keep training dataset dependencies out of inference-only submodule imports."""
    if name == "build_task_dataset":
        from juice.dataloader.trajectory.tasks import build_task_dataset

        return build_task_dataset
    if name == "build_episode_dataset":
        from juice.dataloader.trajectory.catalog import build_episode_dataset

        return build_episode_dataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
