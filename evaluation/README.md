# uflow 评测

评测独立于训练和 `tests/`。**VQA 报答案得分，仿真报任务成功率，两者不混合。**

| 位置 | 职责 |
|---|---|
| `vqa/` | 11 项单图问答 benchmark；数据、运行和结果说明见 [VQA 手册](vqa/README.md) |
| `simulation/` | 公共服务与协议；`benchmark/` 放环境适配，`scripts/` 放运行脚本，`configs/` 放配置 |
| `policy.py` | 原生 uflow checkpoint 的推理适配 |
| `outputs.py` | 限制输出位置，禁止写回输入 bucket、覆盖已有结果 |
| `.result/` | Git 忽略的真实评测结果与必要运行证据；本机链接到 JFS |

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

采用 HWM 的服务与环境分离方式。模型端仅安装 `.[simulation]`，仿真环境放在独立进程或机器，不向训练环境混装 SAPIEN/MuJoCo。

```bash
python -m evaluation.simulation.scripts.serve \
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
| 输入 | 仅 `head_camera`，与训练相同的 RGB padding 和 224×224；不额外输入 State |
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

- 历史结论入口：[三组40k训练与checkpoint对比](TRAINING_REPORT_20261109.md)、[本地VQAv2诊断](LOCAL_VQAV2_CHECKPOINTS_20261108.md)、[CFG消融](VQAV2_GUIDANCE_ABLATION_20261109.md)、[采样步数消融](VQAV2_W3_STEPS_1_16_20261109.md)。这些是旧训练协议的历史成绩，不是当前 `language_protocol=pre` 配方的验收结果。
- `training_curves.py`、`vqa/checkpoints.py`、`vqa/guidance_ablation.py` 分别重绘日志、逐 checkpoint 评测及运行采样消融；保留复现入口，原始图片/逐题答案不入 Git。
- 结果默认放 `evaluation/.result/`；集群通过 `--result-root` 或 `UFLOW_EVAL_RESULT_ROOT` 选择可导出的可写位置，禁止写回 bucket。
- 每次运行保留模型、数据版本、推理参数、逐条收据和完成状态；没有执行的评测不记成成绩。
- 仿真依赖与 VQA 依赖分别维护；回归测试留在 `tests/`，不把临时诊断脚本当作正式评测入口。
- 原导出模型的兼容工具仍在 `scripts/eval/`，不与原生 checkpoint 协议混用；当前不新增图像生成或 CLIPScore 评测。
