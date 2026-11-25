# 实验尝试台账

日期为录入日期，不代表实验执行日期。

| 日期 | 实验代号 | 所属文件 | 一句话结论 | 处置状态 |
| --- | --- | --- | --- | --- |
| 2026-11-23 | `mix-state` | [RoboTwin2 后训练](robotwin2_posttrain.md) | 五任务加 16D state 作为主干基线。 | 保留 |
| 2026-11-23 | `drop25` | [RoboTwin2 后训练](robotwin2_posttrain.md) | Clean 最佳但 Randomized 退步，只留开关。 | 保留 |
| 2026-11-23 | `l003` | [RoboTwin2 后训练](robotwin2_posttrain.md) | 降低图像损失权重未改善结果，接口保留且默认不变。 | 保留 |
| 2026-11-23 | `vl2a-state` | [RoboTwin2 后训练](robotwin2_posttrain.md) | 纯动作策略保留为对照配方。 | 保留 |
| 2026-11-23 | `rngfixed-conv` | [RoboTwin2 后训练](robotwin2_posttrain.md) | 时序卷积未超过基线。 | 清理 |
| 2026-11-23 | `objective` | [RoboTwin2 后训练](robotwin2_posttrain.md) | 动作 token 任务编号注入在两种模式均退步。 | 清理 |
| 2026-11-23 | `rngfixed-film` | [RoboTwin2 后训练](robotwin2_posttrain.md) | 状态 FiLM 与 role embedding 未改善结果。 | 清理 |
| 2026-11-23 | `rngfixed-vision` | [RoboTwin2 后训练](robotwin2_posttrain.md) | 视觉门控在两种模式均退步。 | 清理 |
| 2026-11-23 | `frequency` | [RoboTwin2 后训练](robotwin2_posttrain.md) | 频域动作消融明显落后于基线。 | 清理 |
| 2026-11-23 | `beta` | [RoboTwin2 后训练](robotwin2_posttrain.md) | 停评后移除动作 Beta 与 V/L Uniform 的耦合配方。 | 清理 |
| 2026-11-23 | `use_objective_embedding=False` | [RoboTwin2 后训练](robotwin2_posttrain.md) | 新训练默认关闭任务编号嵌入，历史权重保持原行为。 | 保留 |
| 2026-11-23 | `pretrain19-clean2500` | [预训练与数据](pretrain_and_data.md) | 新增 Clean2500 全量入训，沿用原固定留出。 | 进行中 |
| 2026-11-23 | `trajectory-source-phase1-2` | [预训练与数据](pretrain_and_data.md) | 轨迹资产可按源组合，保持原训练与留出契约。 | 保留 |
| 2026-11-23 | `defer-render` | [评测与基础设施](evaluation_and_infra.md) | 满足条件时仅在策略重规划时取观测。 | 保留 |
| 2026-11-23 | `server-microbatch` | [评测与基础设施](evaluation_and_infra.md) | Server 微合批提升吞吐，但不保证逐位一致。 | 保留 |
| 2026-11-23 | `prepared-seed-cache-10k` | [评测与基础设施](evaluation_and_infra.md) | 成品已发布，逐条核对 10,000 / 10,000 条（9,804 strict + 196 fallback，123 替换）。 | 保留 |
| 2026-11-25 | 轨迹局部采样 | [预训练与数据](pretrain_and_data.md) | 移除按包切窗，保留全局加权随机采样与 I/O 防护。 | 清理 |

## 记录规范

- 每次尝试只允许 **1 句标题结论 + 1 个紧凑段落**，不写成长实验报告；同时追加一条总表项。处置状态仅用 `保留`、`清理`、`进行中`。
- 段落固定为 `**参考** …｜**做法与结果** …｜**结论与处置** …`。
- 每个指标注明评测口径和样本量；缺失就写「未留档」，不推算、不拿不同协议直接比较。
- 仅引用仓库中已有明确出处的论文，严禁编造。无明确出处统一写 `内部假设 / 待补充 paper`，可附仓库配方或实测记录。
