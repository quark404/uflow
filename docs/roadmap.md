# 待办

| 工作 | 完成条件 | 状态入口 |
|---|---|---|
| 全量图文选源与隔离 | 发布与当前来源匹配的去重索引，检查每个 worker 有可用样本及固定留出隔离 | [图文进度](../data/vqa/README.md) |
| 多来源机器人表示 | 各来源 joint/EEF7/EEF8 的动作、state、坐标和固定归一化分别验收 | [轨迹台账](../data/trajectory/README.md) |
| EEF7 固定统计 | 单独生成并验收所选来源统计，不套用 EEF8 表 | [RoboTwin](../data/trajectory/robotwin.md) |
| 全量联合训练 | 使用匹配索引和归一化，短训同时覆盖训练、验证、保存和 TensorBoard | [训练](train.md) |
| 长期质量验证 | 固定解码权重与评测配置，分别观察 VQA 准确率和机器人成功率 | [评测](../evaluation/README.md) |
| bucket 读取长尾 | 区分存储取值、解码和排队，保持采样及训练目标不变做对照 | [加载](loading.md) |

具体实验状态和数值写入 `docs/.report/`，不在此维护另一份进度日志。
新方案通过数据与短训验收后再选入配方；不修改正在运行的训练快照。
