# uflow 评测

评测独立于训练和 `tests/`。**VQA 报答案得分，仿真报任务成功率，两者不混合。**

| 位置 | 职责 |
|---|---|
| `vqa/benchmark/` | 11 项 VQA benchmark 的定义、评测数据准备和评分 |
| `vqa/run/` | VQA 模型推理和评测任务编排；用法见 [VQA 手册](vqa/README.md) |
| `vqa/analysis/` | 多 checkpoint 与推理参数诊断，不是默认评测入口 |
| `simulation/benchmark/` | RoboTwin、LIBERO 环境与动作适配 |
| `simulation/analysis/` | 已有仿真轨迹的离线诊断 |
| `simulation/scripts/`、`configs/` | 仿真运行、计分和环境配置；用法见 [仿真手册](simulation/README.md) |
| `deployment/model_server/` | 原生 checkpoint 推理服务及通信协议 |
| `outputs.py` | 限制输出位置，禁止写回输入 bucket、覆盖已有结果 |
| `.result/` | 运行时结果与证据，Git 忽略；本机链接到 JFS |
| `results/robotwin2/` | 已提交的 RoboTwin 汇总快照，不是实时结果或续跑账本 |

## VQA

默认读取自己的 bucket，**不在训练 LMDB 上评测，也不要求集群挂载 JFS 数据**。模型必须由调用方明确指定：

```bash
python -m evaluation.vqa.run --bench all \
  --checkpoint /models/uflow/checkpoint.pt \
  --result-root /platform/export/output/vqa --dry-run
```

选择空闲 GPU 后去掉 `--dry-run`。默认只跑 `vqav2_n1000`，其他集合用 `--bench` 选择；数据版本、可用状态和完整命令统一维护在 [VQA 手册](vqa/README.md)。

## RoboTwin 仿真

完整任务批跑、独立仿真镜像、固定 seeds 与成功率汇总见 [RoboTwin benchmark](simulation/README.md)。

### 后续补充评测

- 先查看 [已提交的汇总快照](results/robotwin2/) 和原始 campaign 的最新状态。
  快照是 2026-11-19 从 `.result/robotwin2/` 复制的历史汇总，可能滞后于集群回执，
  不可据此判断全部任务已完成，也不能作为自动续跑账本。
- 固定的 1,000 回合 seed 和指令清单已提交到
  `simulation/configs/robotwin2_historical_1000.json`，为 50 任务 × 2 场景 ×
  每组 10 次；历史完成回合的 seed 不因新模型而需要重新筛选。
- 四个 clean2500 campaign 的账本和分配记录位于
  `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/robotwin2-campaigns/clean2500-<vl2a-none|vl2a-state|mix-none|mix-state>-h20-20261118/`。
  checkpoint 位于本人 bucket 的 `uflow-training/clean2500-eef8-20261118T1206/` 下对应模型目录。
  续跑时保留同一 checkpoint、运行名、账本、输入和原始回执，先核对在途任务并同步回执；
  execution error 不计为任务失败，也不能在不排查的情况下盲目重复提交。
- 集群控制器、命令和 JFS/镜像依赖见
  [集群评测说明](../deployment/5090/robotwin2_cluster_test/README.md)。控制器自动同步和
  汇总，但退出后不会自动重启；不要同时启动多个控制器。
  本地仿真入口目前不读取集群 SQLite 账本，不能声称可在独立 5090 本地自动续跑旧 campaign。
- Git 快照仅便于查看，不含完整逐回合回执和 SQLite。新服务器必须访问原 JFS/bucket
  或另行安全迁移完整状态；模型权重、视频、日志和私有提交信息不要放入 Git。

采用 HWM 的服务与环境分离方式。模型端仅安装 `.[simulation]`，仿真环境放在独立进程或机器，不向训练环境混装 SAPIEN/MuJoCo。

```bash
python -m deployment.model_server.serve \
  --checkpoint /models/uflow/checkpoint.pt --unnorm-key robotwin2_0 \
  --weights ema --device cuda --steps 20 --host 127.0.0.1 --port 5694

python -m evaluation.simulation.scripts.run_robotwin \
  --runtime /opt/RoboTwin --driver /path/to/hwm/eval_policy_cached.py \
  --result-root /platform/export/output/simulation/robotwin --dry-run -- \
  --config /path/to/uflow/evaluation/simulation/configs/robotwin2.yaml --overrides \
  --task_name pick_task --task_config YOUR_ROBOT_CONFIG --seed 0 --policy_name uflow
```

环境端使用 HWM 的 `eval_function_decorator` 接口及支持 `ROBOTWIN_EVAL_RESULT_ROOT` 的 runtime；实际运行前配置服务地址、机器人、任务、seed 和 episode 数。

| 接口 | 约定 |
|---|---|
| 权重 | 原生 `.pt`，明确选择 `model/ema/ema_fast`，默认 EMA |
| 输入 | `head_camera`、英文指令；state 模型额外使用与 checkpoint 对齐的 state |
| 动作 | 对应 `robotwin*` 来源的归一化参数，去除 32D padding 后反归一化 |
| 控制 | 14D 绝对 qpos：左臂 6＋左夹爪＋右臂 6＋右夹爪 |
| 缓存 | 按 `execute_horizon` 执行动作；episode 或指令变化时清空缓存 |

不能把 ABC 的动作参数直接套给 RoboTwin，也不能把 LIBERO 的 7D 增量动作当作同一接口。采样器使用 uflow Euler flow，不因兼容字段 `num_ddim_steps` 改为 DDIM。

外部 driver 的 rollout 需转换为逐 episode JSONL 收据：

```json
{"category":"simulation","benchmark":"robotwin","task":"pick_task","episode":0,"seed":7,"success":false,"steps":120,"elapsed_seconds":20.0,"error":"timeout"}
```

```bash
python -m evaluation.simulation.scripts.score --episodes /results/episodes.jsonl \
  --expected-episodes 100 --out /results/metrics.json
```

失败计入分母，重复或缺失 episode 拒绝汇总。已用本地 40k ABC checkpoint 完成 RoboTwin
真实图像＋文本→动作返回→执行一次的连通性测试；这是跨来源 smoke，**不是任务成功率评测**。

## 结果与维护

- 分析报告与图表统一放 `docs/.report/<日期>/<主题>/`；使用 [.codex分析skill](../docs/layout.md#分析与产物)，不在此堆积历史训练或VQAv2分析报告。
- `vqa/analysis/checkpoints.py`、`vqa/analysis/guidance_ablation.py` 分别用于逐 checkpoint 评测和采样消融；训练曲线分析使用 results-analysis skill。
- 结果默认放 `evaluation/.result/`；集群通过 `--result-root` 或 `UFLOW_EVAL_RESULT_ROOT` 选择可导出的可写位置，禁止写回 bucket。
- 每次运行保留模型、数据版本、推理参数、逐条收据和完成状态；没有执行的评测不记成成绩。
- 仿真依赖与 VQA 依赖分别维护；回归测试留在 `tests/`，不把临时诊断脚本当作正式评测入口。
- 原导出模型的兼容工具仍在 `scripts/eval/`，不与原生 checkpoint 协议混用；当前不新增图像生成或 CLIPScore 评测。
