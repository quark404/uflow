# 仿真评测

仿真客户端与模型服务分开运行：客户端获取图像、发送英文指令，接收动作后交给环境执行，成功与否由环境判定。评测结果写到 `evaluation/.result/robotwin/`，不提交 Git。

| 位置 | 用途 |
|---|---|
| `benchmark/robotwin2.py`、`benchmark/libero.py` | 各环境观察和动作适配 |
| `scripts/serve.py` | 模型推理服务 |
| `scripts/robotwin2.sh`、`scripts/robotwin2_suite.py` | RoboTwin 容器入口和批量评测 |
| `scripts/robotwin2_parallel.py` | 逐seed独立执行，回读已完成收据，只补未完成seed |
| `scripts/robotwin2_smoke.py`、`scripts/robotwin2_smoke_driver.py` | 单动作连通性测试 |
| `configs/robotwin2.yaml`、`protocol.py`、`metrics.py` | 配置、通信与计分 |

## RoboTwin 范围和限制

- 参考 HWM 的 `examples/simBenchmarks/Robotwin/eval_horizon/`，客户端使用 `docker.hobot.cc/imagesys/starvla-robotwin:20260806`，不需要在训练环境安装仿真依赖。模型服务和仿真均需指定可用 GPU。
- HWM 固定 seed 范围为 50 个任务、两种场景、每项 100 条；保留专家有效性检查和环境真实成功判定。固定 seed 不保证英文指令相同，比较实验也要固定实际指令。
- 当前仅支持主视角 RGB、英文指令，以及 RoboTwin 的关节、EEF7 和 EEF8 动作契约。EEF8 为 `[xyz, qw, qx, qy, qz, gripper] × 2`；预测四元数单位化后转为旋转向量，再经 IK 执行。EEF8 state 模型使用仿真观测关节的 FK 和 checkpoint 内的 state 归一化参数。
- EEF8 接口已通过 FK 对照和 CPU 测试，闭环表现仍以实际仿真结果为准。
- EEF7 的训练 URDF FK、归一化和仿真反向转换仍需核实。policy 20k 已完成一条 400 步闭环但任务失败，**不能视为评测通过或真实机器人可用**。抓瓶预测与执行分析见 `eef7-diagnosis.md`。
- Action loss、EEF7 归一化和 state 条件的代码对照及后续 review 见 `action-review.md`。
- LIBERO 已有独立动作适配，但尚未以对应 checkpoint 完成真实仿真验收。

## 使用

先在独立推理环境启动模型服务：

```bash
CUDA_VISIBLE_DEVICES=<模型卡> python -B -m deployment.model_server.serve \
  --checkpoint <RoboTwin的checkpoint.pt> --unnorm-key robotwin2_0 \
  --weights model --device cuda --steps 20 --host 0.0.0.0 --port 5694
```

仅检查计划，不启动 Docker、GPU 或连接服务：

```bash
bash evaluation/simulation/scripts/robotwin2.sh --dry-run \
  --tasks adjust_bottle --modes demo_clean --episodes 1
```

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
每seed独立子进程，IK/TOPP报错保留为执行失败，不阻断后续seed、不替换seed；
`--short-path-fallback`仅为TOPP的微小双点路径使用限速/限加速度时间参数化，
不更改预测末端目标。控制设置变化必须在结果中注明，不能伪装成完全相同的基线。

后续分析报告与汇总图表放 `docs/.report/<日期>/<主题>/`，视频和逐条评测收据仍留 `.result/`；
不将50条单任务测试称为整个RoboTwin benchmark成绩。

ABC 40k checkpoint 曾完成真实环境单动作连通性测试，但不是 RoboTwin 策略，不能报告任务成功率。若需复现，以 `abc130k` 启动对应模型服务，再使用 `--smoke --unnorm-key abc130k --smoke-abc`。
