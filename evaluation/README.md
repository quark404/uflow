# uflow 评测

**评测代码独立于训练和回归测试。先分清两条路线：仿真看任务成功率，VQA 看答案准确率，不混成一个分数。**

```text
evaluation/
  .result/                   Git忽略的结果区；本机软链接至JFS
  policy.py                  当前混训 checkpoint 的推理适配
  simulation/
    serve.py                 模型服务，不加载仿真环境
    robotwin.py              RoboTwin 主视角策略插件
    run_robotwin.py           外部仿真驱动桥接
    robotwin.yaml             客户端配置
    metrics.py / score.py     逐 episode 成功率汇总
  vqa/
    build_probes.py           复用已有验证集适配
    run.py                    混训 checkpoint 生成答案
    score.py                  复用已有 VQA 指标
```

## HWM 的做法与本次适配

HWM 的主要链路是：

**checkpoint → 策略服务 → WebSocket 客户端 → 仿真 rollout → 每任务/每分片汇总。**

代码依据：`hwm/deployment/model_server/policy_wrapper.py` 和 `tools/`，以及
`hwm/examples/simBenchmarks/{Robotwin,LIBERO}/eval_horizon/common/`。

- 服务端携带动作窗口、归一化来源、动作格式等元数据，输出已经反归一化的物理动作；客户端负责环境接口和动作缓存。
- RoboTwin 使用环境成功条件；HWM 的 cached driver 支持有效 seed 缓存、失败记录和分片。LIBERO 使用独立环境状态及任务 episode 分片，不是同一个动作接口。
- `hwm/starVLA/eval/eval_policy.py` 是离线轨迹动作误差检查，**不能当作闭环仿真成功率**。
- HWM 还包含 SimplerEnv、RoboCasa、CALVIN、Behavior 等入口。本轮不复制全部环境、容器和启动脚本，只先适配 **RoboTwin**。

uflow 保留同样的服务/环境分离，但不加载 StarVLA 模型：

| 边界 | uflow 约定 |
|---|---|
| 权重 | 当前 `.pt` 内的 `architecture/config`，显式选 `model/ema/ema_fast`；默认 EMA |
| 模态 | V/L/A 骨干不删模态；仿真策略使用 `action_policy`，不需要预测未来图像或答案 |
| 摄像头 | 只取 `head_camera`；与训练相同的 RGB padding，224×224，不拼接腕部视角 |
| 状态 | 当前基线不输入机器人 State，不自行补入 proprioception |
| 动作 | 从 checkpoint 读取对应来源的归一化参数，采样后取原生维度再反归一化；32D 补零不发送给环境 |
| RoboTwin 控制 | 14D 绝对 qpos：左臂6＋左夹爪＋右臂6＋右夹爪；不使用旧 LeRobot 排列转换 |
| 采样 | 当前 uflow Euler flow sampler；协议中的旧 `num_ddim_steps` 仅兼容步数名称，不意味着实现 DDIM |
| 缓存 | `execute_horizon` 可小于预测 H；每个 episode/指令切换重置，不跨轨迹沿用动作 |

**不能拿仅训练 ABC 的 checkpoint 直接宣称已适配 RoboTwin。** 客户端要求对应 `robotwin*` 来源的归一化与动作契约；LIBERO 的7D末端增量、不同机器人夹爪尺度不能靠补零或换名字解决。

## 仿真入口

模型环境只额外需要 `.[simulation]`；不向训练环境安装 SAPIEN/MuJoCo 等仿真依赖。实际环境放在另一进程或机器。

```bash
python -m evaluation.simulation.serve \
  --checkpoint /models/uflow/checkpoint.pt --unnorm-key robotwin2_0 \
  --weights ema --device cuda --steps 20 --host 127.0.0.1 --port 5694
```

环境端使用目标机器已安装的 RoboTwin runtime。桥接器通过 HWM 的
`eval_function_decorator(policy_name, function_name)` 接口接入
`get_model/reset_model/eval`，不复制或修改 runtime：

```bash
python -m evaluation.simulation.run_robotwin \
  --runtime /opt/RoboTwin --driver /path/to/hwm/eval_policy_cached.py \
  --result-root /results/simulation/robotwin/run_name --dry-run -- \
  --config /path/to/uflow/evaluation/simulation/robotwin.yaml --overrides \
  --task_name pick_task --task_config YOUR_ROBOT_CONFIG --seed 0 --policy_name uflow
```

这里是**部署示例，不是已启动任务**。正式执行时去掉 `--dry-run`，在目标环境确认驱动版本、机器人 task_config、有效 seed 列表、episode 数和服务地址。runtime必须支持HWM的 `ROBOTWIN_EVAL_RESULT_ROOT`；桥接器只创建新的可写结果目录并设置该变量，拒绝把结果写回bucket或仓库。`ROBOTWIN_TEST_NUM` 等评测规模参数仍按外部driver设置。

输出按 `simulation/<benchmark>/<run>/` 和 `vqa/<benchmark>/<run>/` 分开，显式放 JFS 或集群可写输出盘；bucket 输入只读。评测协议和 seed 固定后再决定并行度，本轮不提交集群评测。

`score.py` 接受规范化的逐 episode JSONL 收据，每行：

```json
{"category":"simulation","benchmark":"robotwin","task":"pick_task","episode":0,"seed":7,"success":false,"steps":120,"elapsed_seconds":20.0,"error":"timeout"}
```

```bash
python -m evaluation.simulation.score --episodes /results/episodes.jsonl \
  --expected-episodes 100 --out /results/metrics.json
```

失败计入分母，重复或缺失 episode 拒绝汇总；输出总成功率、每任务成功率、任务宏平均和耗时。**外部 driver 的原始日志还需要在目标环境对接为该收据格式**，目前不把没有执行的 episode 或跳过的 seed 编造成结果。

## VQA 入口

完整11项benchmark、固定split/参考数量、整套命令及环境配置统一见 [VQA评测说明](vqa/README.md)。标准结果JSON放`evaluation/.result/vqa/<run>/`，不会进入GitLab。

新混训模型的条件问题和目标答案是独立语言序列，所以生成答案从 **第0个目标槽位** 解码，而不是旧导出模型的“问题前缀后第一个槽位”。只读取 probe 的问题和图片，不把参考答案送入模型。

```bash
python -m evaluation.vqa.build_probes --bench gqa --src /datasets/gqa --out /results/probes
python -m evaluation.vqa.run --checkpoint /models/uflow/checkpoint.pt \
  --text-head /models/text_head --probe /results/probes/gqa/probe_shard0.json \
  --image-root /datasets/images --out /results/vqa/shard0.json --batch 4
python -m evaluation.vqa.score --bench gqa --probe-dir /results/probes/gqa \
  --answers /results/vqa/shard0.json /results/vqa/shard1.json \
  /results/vqa/shard2.json /results/vqa/shard3.json --out /results/vqa/metrics.json
```

VQA 必须有已训练、兼容当前 T5 表示的文本 readout；没有则明确报错，不能把连续语言状态当答案。支持的验证集与原始输入说明见 [评测手册](../docs/EVALUATION.md)。沿用既有 scorer 的软准确率/多选题等定义，所有分片覆盖齐后评分。

旧导出模型仍走 `scripts.eval.run_vqa`，不改动其原协议。这里的新协议不宣称复现原论文成绩，也不更改训练文本长度、答案窗口或训练配方。训练集/验证图像重叠和近重复必须另行隔离。

## 当前边界

本轮完成接口适配与 CPU 验证，包括真实小模型采样和本地 WebSocket 通信；**尚未加载真实大 checkpoint、启动仿真或取得成功率/VQA成绩**。下一步在评测机器配置 runtime、核对机器人与来源、接通 episode 收据，再做有界 rollout 和 VQA 样本验证。
