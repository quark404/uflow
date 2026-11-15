from juice.dataloader.trajectory.sources.base import TrajectorySource

SOURCE = TrajectorySource("challenge", "agilex", "pretrain", task_names=(
    ("倒水-AH202502130001", "water_pouring"), ("叠毛巾-AH202502130002", "towel_folding"),
    ("叠盘子-AH202501130003", "plates_stacking"), ("叠短裤-AH202503060005", "shorts_folding"),
    ("盖笔帽-AH202501250001", "pen_capping"),
))
