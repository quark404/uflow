# RoboTwin 2.0 集群评测

## 启动和续跑

在仓库根目录运行；新模型不需要修改代码：

```bash
PY=python
"$PY" -B -m deployment.5090.robotwin2_cluster_test \
  --checkpoint /horizon-bucket/robot_lab/users/yaoting.huang-labs/<模型目录>/<checkpoint>.pt \
  --run-name <唯一运行名> --cluster project-h20-robot-lab-acloud-langfang --gpus 3
```

也可选择 `project-5090-horizon-labs-aidc` 或 `project-5090-robot-lab-debug-bcloud-bj`。
`--gpus` 是并发上限，每卡一个集群作业和一个共享模型服务：H20 每卡 10 路，
5090 每卡 4 路仿真。待处理回合不足时部分 worker 空闲。

checkpoint 须预先发布到本人 bucket 的新路径，并在发布时校验源文件和目标文件；
已有 bucket 对象只读。`--run-name` 对应独立账本和结果目录，续跑时使用相同 checkpoint
路径及运行名；更改集群或卡数只影响后续提交，不取消在途作业。历史 campaign 可用
`--model cosine15k` 或 `--model vl2a-cosine15k` 续接。

启动命令是本地控制器：它提交集群任务、同步回执并持续调度，**必须保持运行**。
使用安装了 AIDI SDK 的控制器环境；集群内评测使用作业镜像，不依赖控制器的 PyTorch。
控制器退出或本地会话结束时不会自动保证重启；在途集群任务可能继续执行，但结果同步和
后续调度会暂停。排除错误后使用相同参数恢复，不要重复启动同一控制器。
`--status` 仅从本地账本导出结果；`--plan` 同步在途作业和显示待处理数量，但不提交。
`--once` 仅执行一轮，不会持续监控。

## 评测规则

- 默认清单复用历史 **1,000 个已完成回合**的 `(场景, 任务, seed)` 和指令：
  50 任务 × 2 场景 × 每组 10 次。旧模型的成功或失败不带入新模型。
- 每个任务/场景组内 seed 唯一，已完成或已分配的回合不会重复提交。不自动筛 seed，
  执行时不再运行专家。`--episodes 100` 需要通过 `--cache` 提供足够的现成清单；
  默认清单不足以运行每组 100 次（共 10,000 次）。无需提供筛选源码或重新筛选。
- 未知执行错误会停止对应 worker 并阻断相关任务/场景组；其他可运行的组可以继续。
  清单不足、未知错误或提交状态不明确时需人工排查，执行错误不计为任务失败。
- 每回合仿真限时 4 小时（外层另留 5 分钟收尾），不缩短任务原本的步数上限。
  debug 队列的整个作业也有 4 小时限制，仍可能中断回合，需先核对中断回执。
- 对已终止作业中有完整证据的旧版 1 小时超时、指定 TOPP 和 IK 过渡报错，控制器同步时保留
  旧错误回执并将同一固定 seed 重新列为待评测；已完成的回合不会重跑。其他错误仍阻断。
  更新后的运行再次出错不会自动循环重试。本地账本状态不会因修改代码而自动变化，
  需下次启动控制器时同步集群回执。
- 对 `Fail to parameterize path`，短路径仍沿用原实验性 fallback；其他非零路径交给
  固定 RoboTwin runtime 的 `take_action` 处理，该步对应机械臂保持不动。逐回合记录
  `topp_failed_skips`；这与旧版中止评测不同，续跑结果应注明该执行协议变化。
- EEF 目标不可直接求解时，既有的部分位姿过渡增加 1/32、1/64 两档，保留原
  关节位移上限、IK 误差阈值及部分过渡时的夹爪保持规则。仍无法求解则报执行错误。
- 拉取回执的只读 HTTP 请求对超时、连接错误、429 和 5xx 限次重试；其他错误仍报告。
  重试耗尽后若有 HTTP 状态码，会写入 `controller_status.json`，不记录请求地址。
  作业提交不会自动重试。
- 归一化沿用 checkpoint；`robotwin2_clean_2500` 的 EEF8 state 输入由仿真观测关节状态
  经 FK 转换。训练 state 的物理来源尚未确认，不能声称二者来源一致。
- 新提交的预筛选策略评测保留腕部相机，但默认不采集左右腕部 RGB；头部 RGB 和 state
  路径不变，实际配置记录在各回合仿真输出的 manifest。运行中的冻结源码不受工作树修改影响；
  续跑旧 campaign 应沿用原冻结源码，避免同一 campaign 混用采集模式。该优化尚未验证全部任务。
- 本实现不是 XPolicyLab 官方排行榜适配器。任务与场景定义见
  [RoboTwin 评测说明](../../../evaluation/simulation/benchmarks/robotwin2/README.md)。

## 结果与代码

控制器在运行过程中及完成前自动写入 `evaluation/.result/robotwin2/<运行名>/`：

| 文件 | 内容 |
|---|---|
| `summary.md` | 整体结果、各任务和场景×任务表格 |
| `summary.json` | 整体、场景和任务统计 |
| `tasks.csv` | 场景×任务统计 |
| `manifest.json` | campaign 和 checkpoint 身份 |

成功率只在对应配额全部完成时展示；完成但任务失败计入分母。原始回执和 SQLite 账本
保存在个人 JFS。源码按提交批次冻结，不修改运行中的快照、历史结果或 bucket 对象。
新批次以批次 ID 和回执关联作业，不生成源码或计划的 SHA 清单；旧批次按旧回执格式核对。
预筛选清单沿用其声明的仿真镜像，镜像必须保持一致；不再逐文件计算运行时指纹。

| 模块 | 职责 |
|---|---|
| `__main__.py`、`config.py` | 命令入口、控制循环和配置 |
| `campaign.py` | 固定清单、分配、账本和统计 |
| `cluster.py`、`history.py` | 集群提交、回执同步及历史 campaign 核对 |
| `worker.py`、`policy.py`、`runtime.py` | 集群内仿真、共享模型服务和运行时 |
| `tests/` | 调度、结果及模型服务回归测试 |
