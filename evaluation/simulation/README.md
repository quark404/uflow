# 仿真评测

仿真客户端与模型服务分开运行：客户端获取图像、发送英文指令，接收动作后交给环境执行，成功与否由环境判定。评测结果写到 `evaluation/.result/robotwin/`，不提交 Git。

| 位置 | 用途 |
|---|---|
| `benchmark/robotwin2.py`、`benchmark/libero.py` | 各环境观察和动作适配 |
| `benchmark/robotwin_eef7.py`、`benchmark/robotwin_collision.py` | RoboTwin 的 EEF 逆解和可选碰撞检查 |
| `analysis/` | 离线动作轨迹、训练数据对比和去噪步数诊断，不启动评测 |
| `deployment/model_server/` | 仓库内独立的模型推理服务与通信协议 |
| `scripts/robotwin2.sh`、`scripts/robotwin2_suite.py` | RoboTwin 容器入口和批量评测 |
| `scripts/robotwin2_parallel.py` | 逐seed独立执行，回读已完成收据，只补未完成seed |
| `scripts/robotwin2_smoke.py`、`scripts/robotwin2_smoke_driver.py` | 单动作连通性测试 |
| `configs/robotwin2.yaml`、`metrics.py` | 仿真配置和成功率计分 |

`analysis/analyze_robotwin_actions.py` 汇总 EEF7 预测与执行轨迹；
`analyze_robotwin_training.py`、`analyze_robotwin_release.py` 对比训练和抓取过程；
`robotwin_denoise_summary.py` 仅汇总已有的 adjust_bottle 去噪实验结果。
这些诊断不计算完整 benchmark 成绩。

## RoboTwin 范围和限制

- 参考 HWM 的 `examples/simBenchmarks/Robotwin/eval_horizon/`，客户端使用 `docker.hobot.cc/imagesys/starvla-robotwin:20260806`，不需要在训练环境安装仿真依赖。模型服务和仿真均需指定可用 GPU。
- XPolicyLab 是策略接入、服务和评测对接层，不是另一个 RoboTwin 任务集。对照 [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)、
  [RoboTwin 任务列表](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/env_cfg/eval/all_tasks.yml)
  和 [RoboTwin 2.0 论文](https://arxiv.org/abs/2506.18088)，本入口覆盖 50 个任务，每个任务每个评测场景默认 100 次。
  HWM 的固定 seed 清单与此 50 任务清单一致，两个场景各 100 个 seed；`--tasks all` 会检查清单是否完整，不会把缺项误报为完整 50 任务。
- 本仓库使用 HWM 的固定 seed 驱动和 uflow 服务，不是新版 RoboTwin 的 XPolicyLab 原生 adapter 或官方排行榜提交；即使任务数和评测次数相同，也需单独核对模型、动作协议、评测设置与运行时版本。
- 固定 seed 保留专家有效性检查和环境真实成功判定。若计划中的 seed 被跳过、替换、超时或执行报错，本入口不输出完整成绩；与上游动态寻找有效 seed 的行为不同，不能声称逐条 seed 完全一致。
- 最新 RoboTwin 配置默认 clean 使用 **seen** 指令、randomized 使用 **unseen** 指令；本入口的 `--instruction-type auto` 遵循这一拆分。
  旧版 uflow 两个场景均使用 unseen，复现旧实验需显式 `--instruction-type unseen`。固定 seed 不保证指令完全相同，比较实验也要核对 `client.log` 的实际指令。
  对照版本：RoboTwin `ea8b211` 的 [`demo_clean`](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/env_cfg/task_config/demo_clean.yml)
  和 [`demo_randomized`](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/env_cfg/task_config/demo_randomized.yml)。
- 当前仅支持主视角 RGB、英文指令，以及 RoboTwin 的关节、EEF7 和 EEF8 动作契约。EEF8 为 `[xyz, qw, qx, qy, qz, gripper] × 2`；预测四元数单位化后转为旋转向量，再经 IK 执行。EEF8 state 模型使用仿真观测关节的 FK 和 checkpoint 内的 state 归一化参数。
- EEF8 接口已通过 FK 对照和 CPU 测试，闭环表现仍以实际仿真结果为准。
- EEF7 的训练 URDF FK、归一化和仿真反向转换仍需核实。policy 20k 已完成一条 400 步闭环但任务失败，**不能视为评测通过或真实机器人可用**。抓瓶预测与执行分析见 `eef7-diagnosis.md`。
- Action loss、EEF7 归一化和 state 条件的代码对照及后续 review 见 `action-review.md`。
- LIBERO 已有独立动作适配，但尚未以对应 checkpoint 完成真实仿真验收。

## 训练域与评测场景

`clean2clean` 等名字的前半是 **checkpoint 训练数据的域**，后半才是评测环境；
不是额外的任务。`--train-domain` 仅由使用者声明训练来源、写入 manifest 和 metrics，
不会改变 checkpoint、训练数据或仿真环境，也不会自动验证训练来源。默认 `unknown`，
混合 clean/random 数据选 `mixed`，两者均不自动生成 `clean2random` 等标签。
项目的 RoboTwin2 ALOHA v2 catalog 同时含 clean 和 randomized 数据（见 `data/trajectory/robotwin.md`），
但 catalog 内容不证明某个 checkpoint 实际使用了哪部分；需核对该次训练的选源和样本记录。

| 训练数据 | `--train-domain` | `--modes` | 标记 | 含义 |
|---|---|---|---|---|
| clean | `clean` | `demo_clean` | `clean2clean` | clean 训练，clean 场景评测 |
| clean | `clean` | `demo_randomized` | `clean2random` | clean 训练，随机化场景评测 |
| randomized | `randomized` | `demo_randomized` | `random2random` | 随机化数据训练，随机化场景评测 |
| randomized | `randomized` | `demo_clean` | `random2clean` | 随机化数据训练，clean 场景评测 |

容器中的 `demo_clean` 关闭背景、杂物、光照和桌高随机化；
`demo_randomized` 开启背景纹理、桌面杂物和光照随机化，桌高变化为 0.03 米，
仍有 2% clean 背景和 2% 强随机光照。具体以结果 manifest 记录的运行时配置哈希及镜像为准，
不同版本配置可能改变。语言 split 不等于环境随机化开关。

论文的原始设置是每任务单独使用 50 条 clean 专家示范训练，分别以 100 条 clean 和 100 条 randomized rollout 测试。
此处通过模型服务加载的是**同一个 checkpoint**：多任务模型可以一次评测全部任务，
但不能自动变成论文的 50 个单任务模型；若每任务 checkpoint 不同，需要分别启动对应服务并逐任务评测。
`full_50x100_coverage` 仅表示计划覆盖 50 个任务各 100 个固定 seed，不证明训练、模型、语言或控制器符合论文/官方排行榜协议。
完整结果按模式分别报告 `task_macro_success_rate`；跨场景的 `overall` 只是混合统计，不应替代 clean 和 randomized 分别的成绩。

## 使用

先在独立推理环境启动模型服务：

```bash
CUDA_VISIBLE_DEVICES=<模型卡> python -B -m deployment.model_server.serve \
  --checkpoint <RoboTwin的checkpoint.pt> --unnorm-key robotwin2_0 \
  --weights model --device cuda --steps 20 --host 0.0.0.0 --port 5694
```

仅检查计划，不启动 Docker、GPU 或连接服务：

```bash
export HWM_ROOT=/home/users/yaoting.huang-labs/hwm
bash evaluation/simulation/scripts/robotwin2.sh --dry-run \
  --tasks adjust_bottle --modes demo_clean --episodes 1
```

`HWM_ROOT` 必须指向实际 HWM checkout，dry-run 也需要其中的有效 seed 清单。

列出所有任务无需仿真或 seed 清单；也可选择一个或多个任务，未显式给 `--episodes` 时为每任务每场景 100 次：

```bash
bash evaluation/simulation/scripts/robotwin2.sh --list-tasks
export HWM_ROOT=/home/users/yaoting.huang-labs/hwm
# 仅查看完整 clean→clean 和 clean→randomized 的 50×100×2 = 10,000 回合计划
bash evaluation/simulation/scripts/robotwin2.sh --dry-run --train-domain clean
# 示例：同一个 clean 训练 checkpoint，两个任务，randomized 场景，每任务 100 次
SIM_GPU=<仿真卡> bash evaluation/simulation/scripts/robotwin2.sh \
  --tasks adjust_bottle handover_block --modes demo_randomized --train-domain clean
```

完整运行默认串行执行、耗时较长；`--episodes 1` 只适合连通性或调试，不能当作 100 次基准成绩。
`manifest.json` 和 `metrics.json` 分别记录计划与已完成统计；`status.json` 标记成功或失败。
任务子集、不同指令 split、固定指令或实验性控制参数必须随结果披露。

EEF7 的单动作检查及单条闭环：

```bash
export HWM_ROOT=/home/users/yaoting.huang-labs/hwm
export UFLOW_ROBOTWIN_EEF_URDF=/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814/robotwin/aloha/arx5_description_isaac.pruned.urdf
SIM_GPU=<仿真卡> bash evaluation/simulation/scripts/robotwin2.sh --smoke \
  --host 127.0.0.1 --port 5694 --unnorm-key robotwin2_0
SIM_GPU=<仿真卡> bash evaluation/simulation/scripts/robotwin2.sh \
  --host 127.0.0.1 --tasks adjust_bottle --modes demo_clean --episodes 1
```

`--execute-horizon` 设置重新预测间隔，`--save-video` 保存回放，`--trace-actions` 记录预测与执行；需要对照时固定 checkpoint、采样 seed、指令、镜像和控制参数。实验性碰撞检查、融合、短路径兜底均默认关闭，不构成安全保证。服务无鉴权/TLS，只在可信私网使用。

多模型对比复用 `robotwin2_suite`，为每版模型提供独立 checkpoint、端口和结果目录，
保持相同场景、seed、指令与控制参数；不再维护绑定历史模型的专用启动脚本。单条结果不是成功率。

每次运行保留 manifest、模型动作契约、逐任务日志和最终计分；缺失 seed、报错或超时不作为完整成绩。CPU 自检：`python -B -m unittest tests.evaluation.simulation.test_robotwin_benchmark`。

补测使用 `python -m evaluation.simulation.scripts.robotwin2_parallel --checkpoint <原权重>
--history-run <原结果> --source-root <冻结源码> --result-root <新结果> --hwm-root <hwm>
--gpu 6 --parallel 4`；先加 `--dry-run` 查看保留/补测seed。
该工具默认补满单任务 100 条，历史 50 条实验需显式 `--episodes 50`；
它的固定任务/指令是历史专用默认值，必须与原实验一致，并非完整 50 任务评测入口。
每seed独立子进程，IK/TOPP报错保留为执行失败，不阻断后续seed、不替换seed；
`--short-path-fallback`仅为TOPP的微小双点路径使用限速/限加速度时间参数化，
不更改预测末端目标。控制设置变化必须在结果中注明，不能伪装成完全相同的基线。

后续分析报告与汇总图表放 `docs/.report/<日期>/<主题>/`，视频和逐条评测收据仍留 `.result/`；
不将50条单任务测试称为整个RoboTwin benchmark成绩。

ABC 40k checkpoint 曾完成真实环境单动作连通性测试，但不是 RoboTwin 策略，不能报告任务成功率。若需复现，以 `abc130k` 启动对应模型服务，再使用 `--smoke --unnorm-key abc130k --smoke-abc`。
