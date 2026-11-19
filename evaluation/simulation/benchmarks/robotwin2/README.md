# RoboTwin 2.0 仿真评测

模型服务负责推理，仿真环境负责执行和真实成功判定。不修改 checkpoint、动作/state
归一化或任务成功阈值；运行结果写入忽略 Git 的 `evaluation/.result/`。
集群一键入口和续跑注意事项见 [集群评测说明](../../../../deployment/5090/robotwin2_cluster_test/README.md)。

| 位置 | 职责 |
|---|---|
| `run.py`、`launcher.py`、`driver.py` | 唯一评测入口、本地容器、内部运行时桥接 |
| `adapter.py`、`kinematics.py`、`collision.py` | 观测、动作、运动学和碰撞处理 |
| `seeds.py`、`prepare.py`、`expert.py`、`policy.py` | 固定清单、专家筛选与免专家回合 |
| `config.yaml`、`historical_1000.json` | 仿真参数与固定 seed/指令 |
| `deployment/5090/robotwin2_cluster_test/` | 5090/H20 共同集群一键调度、断点续跑与报告 |

## 任务与评测域

RoboTwin 2.0 覆盖 **50 个任务**，评测场景为 `demo_clean`、`demo_randomized`。
本地 suite 默认每任务每场景 100 次，共 10,000 回合；集群默认使用既有的 1,000 个
固定回合，新模型不继承旧模型成绩。扩展规则见
[集群评测说明](../../../../deployment/5090/robotwin2_cluster_test/README.md)。
固定回合的 seed/指令清单也保存在 `historical_1000.json`；当前集群
默认仍读取个人 JFS 上的原清单及冻结来源，仓库副本不会自动替代这两个运行依赖。

| checkpoint 训练域 | 评测场景 | 标签 |
|---|---|---|
| clean | `demo_clean` | `clean2clean` |
| clean | `demo_randomized` | `clean2random` |
| randomized | `demo_clean` | `random2clean` |
| randomized | `demo_randomized` | `random2random` |

训练域不是额外任务。`--train-domain` 只记录使用者声明，不改变环境、不验证训练选源；
`unknown`、`mixed` 不生成上述标签。clean 默认使用 seen 指令，randomized 使用 unseen；
语言 split 与环境随机化是两个设置。跨场景总成功率不能替代各场景成绩。
本实现不是 XPolicyLab 原生排行榜 adapter；同任务数/次数不意味着官方协议一致。

## 集群与结果

集群入口、卡数和续跑规则统一见 [集群评测说明](../../../../deployment/5090/robotwin2_cluster_test/README.md)。
每次调度自动导出 `evaluation/.result/robotwin2/<运行名>/summary.json`、`summary.md` 和 `tasks.csv`；
Markdown 包含整体、各任务、场景×任务的结果；JSON 也包含各场景汇总。
成功率仅在对应配额全部完成后展示。`--status` 只读取本地账本并更新这些文件，不连接集群或提交。
已有 JSON 可单独转换（默认不覆盖已存在的 Markdown）：

```bash
python -m evaluation.simulation.core.report <summary.json> [--output <report.md>]
```

## 本地使用

```bash
# 无需仿真即可列出任务
python -m evaluation.simulation.benchmarks.robotwin2.run --list-tasks

# 独立专家筛选：默认全任务清单，不加载模型
python -m evaluation.simulation.benchmarks.robotwin2.run --prepare --sim-gpu <空闲卡> \
  --cache-dir <新的个人可写目录> --parallel 4
```

候选 seed 从 `100000 * (1 + --seed)` 递增；专家必须通过 `plan_success`、
`check_success`，且同 seed 策略场景可初始化。清单保存有效 seed、实际指令和镜像身份；
后续复用，不再调用专家。每个 `(场景, 任务)` 内 seed 不重复，
集群还排除所有已尝试的 seed。未知筛选错误阻断，不静默跳过。
语言生成使用 `seed:0` 随机流，选句使用 `seed:select`；实际选定指令随清单复用。
并行进程使用独立的节点本地编译缓存。策略场景 setup 后初始化所需成功判断状态，
不执行专家动作，不沿用上一回合状态。集群导入清单时校验 seed、指令与镜像身份，
不依赖筛选源码或逐文件 SHA；本地使用时由操作者确保声明的镜像与实际环境一致。

本地闭环先启动独立模型服务，再指定仿真卡；EEF7/EEF8 必须设置
`UFLOW_ROBOTWIN_EEF_URDF` 指向训练使用的 URDF。模型与仿真可共用一张有足够显存的卡：

```bash
CUDA_VISIBLE_DEVICES=<模型卡> python -B -m deployment.model_server.serve \
  --checkpoint <checkpoint.pt> --unnorm-key robotwin2_0 \
  --weights model --device cuda --steps 20 --host 0.0.0.0 --port 5694

UFLOW_ROBOTWIN_EEF_URDF=<训练URDF路径> python -m evaluation.simulation.benchmarks.robotwin2.run --sim-gpu <仿真卡> \
  --prepared-seeds evaluation/simulation/benchmarks/robotwin2/historical_1000.json \
  --result-root evaluation/.result/robotwin/<新运行名> \
  --host 127.0.0.1 --port 5694 --tasks adjust_bottle --modes demo_clean --episodes 10
```

本地和集群均只使用带指令的预筛选清单 `--prepared-seeds`；仓库清单每组仅 10 个 seed，100 次需要用户提供足量清单。`--sim-gpu` 在宿主机启动仿真容器；在已配置好的仿真容器内省略该参数。
预筛选策略评测默认保留腕部相机的创建和姿态更新，但不采集或读取左右腕部 RGB：
前部等其他静态相机保持原样；策略只使用头部 RGB，关节/state 仍按原契约读取。
完整 observation 中腕部相机信息仍在，
但没有腕部 RGB；需要原始观测做对照时使用 `--keep-wrist-images`。该选项和实际
`skip_wrist_rgb` 状态记录在 manifest 中；额外相机模态不支持此优化。专家筛选保留原逻辑。集群预筛选评测也使用此默认行为。
本地结果包含 manifest、逐回合收据和 metrics。缺失、跳 seed、执行错误或超时不报完整
成绩；完成且任务失败计入分母。保留关节/EEF7/EEF8 契约，实验性控制选项默认关闭。
已知 TOPP 参数化失败的非短路径按固定 RoboTwin runtime 的原逻辑跳过该机械臂动作，
并在逐回合收据中记录 `topp_failed_skips`；短路径实验性 fallback 打开时仍优先使用它。
该处理不同于旧版将非零路径失败直接终止，比较和续跑历史结果时需注明。
EEF 目标无法求解时，部分过渡额外尝试 1/32 和 1/64；保持原有 IK 误差和关节位移限制，
仍无法求解时保留执行错误而非算作任务失败。该变化也应在比较历史结果时注明。
模型服务无鉴权/TLS，仅在可信私网使用；单动作或单回合检查不代表成功率或机器人安全。
