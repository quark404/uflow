# Pretrain → Posttrain 迁移实验

## 当前状态

多源轨迹＋VQA/Caption Pretrain 尚未完成。2026-11-20 的 Clean2500 架构消融用于选择候选设计，**不是 Pretrain→Posttrain 迁移效果的验证**；最佳设计和 Pretrain checkpoint 均待确定。本目录目前只记录后续方案，不包含训练脚本或已验证的收益。

目标是在适配 RoboTwin 等目标任务时，同时衡量目标成功率和 Pretrain 的视觉语言、跨数据源轨迹能力是否保留，特别关注 randomized 场景。

## 确定基线

1. 汇总 [`clean2500_architecture`](../clean2500_architecture/README.md) 等当日实验，依据验证指标和仿真成功率选择候选 backbone，记录其源码、配置、checkpoint 和选择依据；不要把最低训练 loss 直接当作最佳。
2. Pretrain 完成后，固定一个多源 checkpoint，记录其实际架构、数据、归一化和评测结果，再以同一 checkpoint 开展 Posttrain 对比。候选设计若与该 checkpoint 的架构不一致，须明确新增层初始化、权重加载及兼容性；不能把不同初始化当成单变量迁移对照。
3. 确认 action/state 表示、维度、horizon、时序对齐及归一化一致，固定目标数据划分、训练配置和评测协议。原模型及源码快照保留，新增方案默认关闭，确保基线可复现。

## 候选方向

按顺序单独比较，不预设任何方案已经有效：

| 优先级 | 实验 | 比较与注意事项 |
|---|---|---|
| 1 | Posttrain 差分学习率 | 对 `latent_in`、`txt_blocks` 和浅层 block 探索 `0.1×–0.2×`，动作适配层和其余模块使用 `1×`；与统一 LR 比较。当前 AdamW 每步覆盖所有参数组 LR，实施时需同时支持分组和调度。SigLIP2、T5 编码器本身已冻结。 |
| 2 | Pretrain 数据回放 | Posttrain 中加入少量图文或轨迹数据，与不回放对照；记录数据比例和总训练预算，注意目标数据曝光量变化是混杂因素。 |
| 3 | 条件 role | 对比当前条件与目标均添加 role，和仅目标添加 role；验证 VQA、轨迹及下游效果，不假设删除条件 role 就能完全统一条件空间。 |
| 4 | 视觉门控 | 对比现有门控、仅动作生成任务启用的门控，以及投影前后门控。`world_model` 以动作作为干净条件，不能仅用 action mask 判断是否预测动作；VQA 不直接经过当前门控。 |
| 5 | `joint_va` 信息隔离 | 先测扰动加噪未来图对动作输出的影响，再评估可选隔离方案。当前联合生成使用加噪未来图，不能直接断定泄漏；单层禁止动作直看未来图仍可能经其他 token 跨层传递，需检验完整信息流。 |

`action_layout_ids` 参与结构 mask 的合法性判断，不能直接置为通用 ID 做 dropout；若后续研究 ID dropout，应仅对独立的 ID embedding 设计，并保持真实布局与字段 mask 不变。

## 评测与记录

- 对照组和实验组从同一 Pretrain checkpoint 出发，每次只改一个因素；记录实际训练量、数据、学习率、采样、随机种子、TensorBoard、固定验证和 checkpoint。
- 在 Posttrain 前及相同步数检查点评测 VQA、源轨迹能力、RoboTwin clean 与 randomized；记录成功率、样本数和不确定性，使用相同评测任务与种子，保留独立的 randomized 测试集。
- 有条件时重复多个训练种子；同时报告训练 loss 和验证 loss，但不以 loss 替代成功率或判断泛化。源任务表现下降也需结合数据和表示变化判断，不能单凭目标任务结果认定遗忘。
- 对新增架构验证原 checkpoint 加载、训练与推理一致性、单/双臂 mask 及基线回退；隔离方案还须验证多层间接信息通路和实际注意力后端可运行。

训练日志和分析报告分别按项目约定保存；本目录只维护实验设计和入口，实验完成后再补充结果与选择依据。
