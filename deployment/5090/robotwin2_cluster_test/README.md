# RoboTwin 2.0 集群评测

在仓库根目录运行，新模型无需修改代码：

```bash
PY=/home/users/yaoting.huang-labs/miniconda3/envs/juice/bin/python
"$PY" -B -m deployment.5090.robotwin2_cluster_test \
  --checkpoint /horizon-bucket/robot_lab/users/yaoting.huang-labs/<模型目录>/<checkpoint>.pt \
  --run-name <唯一运行名> --cluster project-5090-robot-lab-debug-bcloud-bj --gpus 10
```

也可使用 `project-5090-horizon-labs-aidc`。`--gpus` 是并发上限：每张卡是一个独立集群作业，
运行一个共享模型服务和 4 路仿真。重复相同命令续跑，改集群或卡数只影响后续提交，
不会取消在途作业。入口持续同步收据直至完成或遇到需排查的错误；控制器需持续运行。

checkpoint 必须预先发布到本人 bucket 的新路径，**发布时校验源文件和目标文件的 checksum**；
已有 bucket 对象只读。新 campaign 以该不可变路径区分模型，不再逐卡重读大文件校验。
`--run-name` 对应独立账本和结果目录，续跑时保持模型路径和运行名不变，不能复用已有目录换模型。
已有的运行可继续用 `--model cosine15k` 或 `--model vl2a-cosine15k` 续接。

## 固定清单与统计

- 默认复用历史 **1,000 个已完成回合**的 `(场景, 任务, seed)` 及其指令，
  50 任务 × 2 场景 × 每组 10 次；历史的模型成功和失败都可作为有效种子，旧成绩不会带入新模型。
- 不自动筛 seed，已完成或已分配项不会重复提交。明确的初始化不稳定可从现有清单选未尝试 seed；
  清单不足、未知执行错误或提交状态不明确时停止并报告，不把执行错误算成失败。
- `--episodes 100` 要求每组有足够的现成清单，完整规模为 **10,000 回合**。
  当前默认清单只有每组 10 个；需要更大清单时通过 `--cache` 和 `--screen-source` 指定，
  不会自动补筛。默认清单和筛选来源位于 `config.py` 指定的个人 JFS 路径。
- seed 清单导入时核验并冻结；执行使用固定 seed 和指令，不再复跑专家。源码每轮冻结；
  保留计划/收据身份和模型服务契约检查，避免重复执行和混合结果。
- 汇总自动写入 `evaluation/.result/robotwin2/<运行名>/summary.json` 和 `tasks.csv`；
  包括整体、场景和任务完成数、成功数和成功率。成功率只在对应配额全部完成时给出，
  完成但任务失败计入分母。原始收据和账本保存在个人 JFS。

同一模型、运行名和其他参数后加 `--status` 可只导出本地账本，不连接集群或提交；
`--plan` 同步在途作业并查看待处理数量，但不提交。此实现不是 XPolicyLab 官方排行榜适配器。
