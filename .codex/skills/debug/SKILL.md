---
name: debug
description: Diagnose failing, slow, unstable or abnormal uflow training and simulation runs using logs, process state and checkpoint evidence. Use for OOM, hangs, NaN, unexpected metrics or action execution; use tensorboard for event extraction and results-analysis for comparisons.
metadata:
  upstream: https://github.com/fcakyon/phd-skills/blob/e4e97e0ef29cc81b3309cd7d8e80c091f1d09eef/plugin/skills/debug/SKILL.md
  upstream-sha256: 4577b9681f1cce5cd605f176f545d47c2a8c41bdbb12e192d76ebc34ed063722
  adapted-on: "2026-11-14"
---

# 训练与仿真诊断

基于上游的“证据先于结论”流程，去掉插件 hook 和自动重启假设。
本 skill 定位异常；曲线读取交给 [tensorboard](../tensorboard/SKILL.md)，
多实验统计交给 [results-analysis](../results-analysis/SKILL.md)，不重复生成三份报告。

## 先确认现场

- 确认 run/checkpoint、冻结源码、配置、数据版本和检查时间，区分当前进程与历史快照。
- TensorBoard事件不存在时直接使用原始训练/验证日志，不将event缺失本身误判为训练故障。
- 按症状读取进程/容器状态、GPU占用、日志尾部、checkpoint写入和存储状态；
  内核日志无权限时记录限制，不把权限失败当成故障。
- OOM区分CUDA分配失败、CPU/cgroup OOM和其他进程抢占。NaN检查损失、梯度和输入；
  变慢检查DataLoader等待、编码、前后向、通信、验证和保存，不把总耗时统称为load。
- 使用已有计时口径；累计 `sec_per_step` 不是当步时间，异步/重叠阶段不能直接相加。

## 假设与定位

先写“观测 → 候选解释 → 如何区分”，至少保留尚未排除的替代解释。
需要测试且已获本任务授权时，用最小复现，只改变一个变量并保留对照：

| 症状 | 可选择的对照 |
|---|---|
| 内存不足 | 同一输入减少batch；同时核对OOM日志与内存峰值 |
| 数据等待 | 固定样本、相同bucket读取，CPU-only与训练等待分别测量 |
| 数值异常 | 固定输入，区分编码、前向、loss和optimizer |
| 分布式异常 | 单卡与多卡对照，保留相同模型/数据和NCCL日志 |
| 动作异常 | 比较原始标签、归一化预测、反向归一化和实际执行 |

batch变小后成功不单独证明OOM根因；一个seed成功不证明策略稳定。
没有足够证据就标“尚未确认”，不能把猜测提升为已修复。

## 交付

写一份短报告：结论、证据位置、已执行的定位、剩余风险和下一步。
诊断报告和图表存 [docs/.report/](../../../docs/layout.md#分析与产物)，
原始训练/仿真产物仍留原位置。只读分析不包含重启、改配置或提交集群的授权；
不修改bucket、运行快照、归一化契约或他人的任务。
