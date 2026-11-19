# RoboTwin2 Clean 2500

独立来源 `robotwin2_clean_2500`，不自动加入原来的 `robotwin2_0` 配方。
来源为 HWM 的 LeRobot Clean：2,500 条轨迹、50 个任务、549,787 帧。
与已有 `robotwin2_0` 有潜在重叠，跨来源去重尚未完成。

## 转换与读取

- 已在 JFS 转换一套 HWM 格式 LMDB，并完成 Bucket 迁移与逐文件校验。
- 按任务分成 50 个物理分片，是一个逻辑来源；只读取主相机，原分辨率无损 PNG。
- 每条轨迹固定使用原始 episode 的第一条英文任务描述，不随帧切换；保留原始描述列表以便审计。原始文本可能存在描述或左右臂错误，尚未逐条核验。
- 全部 2,500 条首选描述通过英文检查和 Flan-T5 的 128-token、未知词检查。
- Clean 子集文件编号与原轨迹编号不同；转换使用 `source_episode_index` 核对 Parquet 和视频的原始编号，保留其映射。
- 原始 action 与 `observation.state` 分别保存，joint、EEF7、EEF8 在读取时转换；不会为不同表示复制数据。no-state 不输入 state；state 读取当前帧并使用相同表示、归一化。
- 原始 14 维顺序为左臂六关节、左夹爪、右臂六关节、右夹爪。全量转换检查中非末帧 `action[t] == state[t+1]`，不一致帧数为 0；state 是实测还是控制目标仍为 **TODO**。
- UFlow 以目标帧索引：`target[t+1] = source_action[t]`，目标帧 0 无前驱并屏蔽；末帧 action 不虚构下一帧目标。

## 归一化与状态

- Joint 和夹爪暂按原 RoboTwin2 ALOHA v2 的 HWM 固定 affine 使用；本源的机器人模型、TCP 与该 URDF 的实体一致性仍需核验。
- EEF8：使用此来源专属、排除固定验证轨迹的训练集 XYZ min/max；单位四元数不做 affine，夹爪使用同一 HWM 参数。统计覆盖 2,400 条训练轨迹的 526,752 个有效帧。
- EEF7 沿用已有历史 rotvec/π 方式，正式 norm 仍为 **TODO**；不能称为已完成 min-max。
- 固定留出 100 条完整轨迹，已完成独立 catalog、joint/state 任务索引和本源 XYZ 统计；Bucket CPU 抽样加载通过，完整 GPU 训练尚待验证。
- Bucket 数据：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/robotwin2_clean_2500/v1_20261117T201054`。
- Bucket catalog：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/catalog/robotwin2_clean_2500/v1_20261117T201054`。
- Bucket XYZ 统计：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/xyz_minmax/robotwin2_clean_2500/v1_20261117T201054/stats.json`。
- 2026-11-17：取消本地两卡短训排队；后续在集群验证。
- 2026-11-17：两条真实轨迹的 joint/EEF7/EEF8、state/no-state 和主视角读取通过；51 条轨迹通过 catalog、任务索引、训练集 XYZ 拟合和 EEF8 state/no-state 准备链路。以上均不是全量验收或训练测试。

选源配置：[robotwin2_clean_2500.yaml](../../../sources/robotwin2_clean_2500.yaml)。
