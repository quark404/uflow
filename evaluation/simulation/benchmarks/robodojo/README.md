# RoboDojo 仿真适配

## 状态与边界

HWM 已有 RoboDojo 客户端，位置为 `examples/simBenchmarks/RoboDojo/eval_horizon/`；
其仿真器和 XPolicyLab 位于客户端镜像 `docker.hobot.cc/imagesys/starvla-robodojo-client:v4.6`。
这里复用镜像内的 RoboDojo/XPolicyLab rollout，而不是复制仿真器或沿用 RoboTwin 评测协议。

当前已实现 **UFlow 模型服务 ↔ XPolicyLab RPC** 桥接，并在该镜像内以模拟模型服务测试了双向 WebSocket、批量观察和动作。单卡 `stack_blocks` 使用模拟策略完成 550 步真实仿真回合，验证了图像、动作和原生回合收尾，**不代表真实模型通过或正式评测可用**：本项目 RoboDojo 训练来源的关节表示、归一化和模型 checkpoint 尚未验收；具体进度见 `data/trajectory/adaptation/posttrain/robodojo/README.md`。不允许借用 RoboTwin 的 checkpoint/统计数据冒充 RoboDojo。当前桥接仅接受显式声明的 `robodojo*` 14D 关节 checkpoint、单头相机、无 state；state 模型暂不支持。

## 协议

- 机器人 `arx_x5`：物理关节动作是左 6 关节、左夹爪、右 6 关节、右夹爪。夹爪连续，不二值化；动作由模型服务按 checkpoint 自身统计反归一化。
- 观察使用环境指令和头部 RGB。HWM 原生 RoboDojo 实现使用三相机与 state；UFlow 当前只消费头部 RGB，因而并非 HWM 模型的同输入设定，不应视作可直接复现 HWM 成绩。
- 模型预测 horizon 由 checkpoint 决定；`--execute-horizon` 指定每次实际执行的长度，不指定时执行整个 chunk。按实际训练/评测配置记录，不可随意等同 HWM 默认值。
- 任务和 episode 数遵循所用镜像/HWM 版本：HWM `FULL_TASKS` 当前列出 54 个运行配置，包含 `_random` 配置；`VALID_TASKS` 有 35 个配置，不能把配置数当作标准任务数。原生 `eval_nums` 通常为 50，部分配置为 25 或其他值，不套用 RoboTwin 的 100 次规则。原生环境决定成功和 score；HWM 汇总会合并同任务的不同配置并按维度平均。
- 这个桥接入口是单次环境任务，不含 HWM 的任务调度、断点续跑或维度聚合；不能直接传给 HWM `run_client.py`，因为后者要求 HWM 模型服务的三相机 raw-observation 元数据。仅使用单项 `_result.json` 时不要将它报作完整 benchmark 成绩。异常/未完成的任务不可记为失败或完整成功率。

## 手工单任务入口（模型验收后）

先启动现有 UFlow 模型服务，指定经验证的 RoboDojo checkpoint 及其 `--unnorm-key`。在 RoboDojo v4.6 镜像中挂载本仓库、HWM、资产及可写结果目录，且模型服务可访问；以下为**容器内部**两个终端的示例。先选择空闲单卡，设置 `CUDA_VISIBLE_DEVICES`；镜像内需提供 NVIDIA/Vulkan、`/dev/dri` 和资产，容器外操作方法可参考 HWM `eval_horizon/local/local_client.sh`（不要执行其中拉取镜像的逻辑）。

```bash
# 终端 1：XPolicyLab RPC 桥接，MODEL_HOST/KEY/TASK 按实际填写
export PYTHONPATH="$UFLOW_ROOT:/workspace/RoboDojo:/workspace/RoboDojo/XPolicyLab"
/opt/robodojo-proxy-env/bin/python -m evaluation.simulation.benchmarks.robodojo.run \
  --unnorm-key "$KEY" --model-host "$MODEL_HOST" --model-port 5694 \
  --task-name "$TASK" --port 20000 --execute-horizon 16
```

```bash
# 终端 2：HWM 仿真入口；终端 1 必须已就绪。
cd /workspace/RoboDojo
export PYTHONPATH="/workspace/RoboDojo:/workspace/RoboDojo/XPolicyLab"
export ROBODOJO_ASSETS_PATH="$ASSETS" ROBODOJO_EVAL_RESULT_ROOT="$RESULT_DIR"
export ROBODOJO_SAVE_VIDEO=0 ROBODOJO_EVAL_BATCH=0
export ROBODOJO_RUN_ID="$RUN_ID"
# 如需覆盖原生每项 episode 数，可显式 export EVAL_NUM；默认不覆盖。
bash "$HWM_ROOT/examples/simBenchmarks/RoboDojo/eval_horizon/common/eval_entry.sh" \
  /opt/robodojo-env/bin/python "$HWM_ROOT/examples/simBenchmarks/RoboDojo/eval_horizon/common/eval_entry.py" \
  --task_name "$TASK" --env_cfg_type arx_x5 --num_envs 1 --device_id 0 \
  --policy_name starVLA --port 20000 --host 127.0.0.1 \
  --additional_info 'ckpt_name=uflow,action_type=joint' --seed 0 --protocol ws \
  --policy_server_url ws://127.0.0.1:20000 --enable_cameras \
  --kit_args ' --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera' --headless
```

`starVLA` 在这里仅选择镜像内现成的 rollout，不使用其模型或归一化。`RESULT_DIR` 必须是新的可写目录（推荐 `evaluation/.result/robodojo/<运行名>`，确保容器内真实挂载可写）。保留原始结果和日志，记录 checkpoint、配置、seed、episode 数和执行 horizon；结束后由操作者停止桥接进程。

离线连通性测试中部分外部材质加载失败；正式评测前需确认使用的资产和渲染画面完整，不能把离线测试画面直接当作标准评测观测。
