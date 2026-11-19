# RoboDojo

HWM 的 `robodojo_v21` 指向
`/horizon-bucket/robot_lab/users/sen.wang-labs/RoboDojo/RoboDojo_lerobot_v21_video`，
为 LeRobot v2.1 的 Parquet + 视频，不是 UFlow 可直接使用的 LMDB。
元数据列出 3,500 条轨迹、35 个任务、1,859,602 帧，全部标注为 train；
同根目录的 language_v1/v2 是其他版本，不能重复作为独立训练集。
这三个版本共用视频，HWM 另有 `RoboDojo_sim_arx-x5_v30` 的仿真注册名，
但现有 v2.1 元数据未注明仿真或真机，不能据此将 v2.1 标为仿真；仿真与真机
来源确认后分别存放，当前 v2.1 先放 `unclassified`。

HWM `examples/simBenchmarks/RoboDojo/train_files/data_registry/data_config.py` 使用双臂 ARX X5，
action 和 state 各为 14 维：左六关节、左夹爪、右六关节、右夹爪；均为连续值。
配置使用绝对关节目标 `abs_qpos`；抽查前 3 条轨迹，非末帧 `action[t] == state[t+1]`，
全集是否一致仍待转换时统计。
原始任务描述来自 `meta/episodes.jsonl`，应每条轨迹固定使用全局描述。
HWM 此配方对 action/state 使用 z-score；不能直接借用 RoboTwin 的归一化或 FK 参数。

转换入口 `python -m scripts.data.trajectory.convert_robodojo --output <JFS目录>
--pack-size 10 --workers 4`，要求 `ffmpeg`、`pyarrow`、`lmdb`；同一参数重跑
复用已完成分片，未完成尝试保留在 `.partial`；`--limit-episodes N` 仅生成小样本。
转换保留源四路视频、源 action、独立 state 和整条轨迹的任务描述；
HWM 训练配置使用其中头部和左右腕三路。
原始 LMDB 接口已注册为 `robodojo_v21`，JFS 待转换路径见
[来源配置](../../../sources/robodojo.yaml)；该接口尚未开放 joint/EEF 训练表示。
2026-11-19：使用 HWM 容器完成 1 条轨迹、579 帧小样本转换，三路图像和原生
action/state 读取通过；输出在 `/jfs-public/smartauto/users/yaoting.huang-labs/robodojo/uflow-smoke-20261119/`。
目标帧 0 无前驱并屏蔽，目标帧 `t+1` 对应源 `action[t]`。

2026-11-19：全量转换已在容器 `uflow-robodojo-v21-20261119` 启动，4 个 worker、
每包 10 条轨迹，输出
`/jfs-public/smartauto/users/yaoting.huang-labs/robodojo/unclassified/v21_20261119/`，
进度见同级 `v21_20261119.log`；仅完整包进入 `packs/`，全量完成时产生根目录
`COMPLETED.json`。源 bucket 只读，不发布 bucket。

**未完成**：全量转换、确认数据类型、验证 action/state 时间对齐和机器人 TCP、
按训练轨迹拟合归一化、关节检测与独立索引、训练加载验证及授权后发布到 bucket。
这些完成前不可用于正式训练，也不得以原始 LeRobot 路径冒充 LMDB。
