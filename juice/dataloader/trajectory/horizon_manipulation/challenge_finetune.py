from juice.dataloader.trajectory.sources.base import TrajectorySource

SOURCE = TrajectorySource("challenge_finetune", "agilex", "pretrain", task_names=(
    ("water_pouring", "water_pouring"), ("towel_folding", "towel_folding"),
    ("plates_stacking", "plates_stacking"), ("shorts_folding", "shorts_folding"),
    ("pen_capping", "pen_capping"),
))
