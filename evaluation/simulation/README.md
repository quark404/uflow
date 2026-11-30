# 仿真评测使用手册

仿真与 VQA 独立计分。模型服务和 RoboTwin 客户端通过 WebSocket 解耦；动作、state 与归一化严格遵循 checkpoint 契约，不由评测脚本改写。日常集群一键提卡也可直接用 [scripts/launch/README.md](../../scripts/launch/README.md#3-robotwin-20-全量-10k) 中的 `eval_robotwin.sh`。

## 1. 目录职责

| 路径 | 职责 |
| :--- | :--- |
| `server/` | checkpoint 加载、Policy Server 与独立回合推理随机流 |
| `benchmarks/robotwin2/` | 环境适配、观测与动作转换、seed 清单与回合执行 |
| `runners/` | 清单、缓存构建、shard 调度、回执、续跑与集群提交 |
| `core/` | 通用接口与 `summary.json` 报告转换 |
| `benchmarks/{robodojo,libero}/`、`analysis/` | 其他仿真适配与离线轨迹/动作分析 |

## 2. 命令速查

下列 `--dry-run` 仅预检不申请资源；正式集群提交须先获授权并经 `scripts/launch/aidi_common.py` 清除代理。

```bash
# 1. 本地运行（三种预设：local-smoke=8 / cluster-smoke=80 / cluster-full=10,000；去掉 --dry-run 执行）
python -m evaluation.simulation run --checkpoint <ckpt> --preset local-smoke --dry-run

# 2. 单节点多卡集群提交（全量 10k 必须传入 --prepared-seed-cache；--debug 限 240 分钟）
python -m evaluation.simulation submit --checkpoint /horizon-bucket/<ckpt> \
  --run-name <name> --directory ~/uflow-operations/<name> --gpus-per-node 8 \
  --prepared-seed-cache /horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json \
  --preset cluster-full --dry-run

# 3. 消费冻结缓存本地运行与续跑（续跑须保持相同 checkpoint、推理参数与原目录）
python -m evaluation.simulation run --checkpoint <ckpt> --gpus 0,1 \
  --prepared-seed-cache /path/to/frozen.json --result-root /path/to/new-campaign
python -m evaluation.simulation run --checkpoint <ckpt> --gpus 0,1 \
  --result-root /path/to/new-campaign --resume

# 4. 一次性构建冻结 seed + 指令缓存（加 --submit 走集群，加 --resume 补缺口）
python -m evaluation.simulation build-cache --gpus 0,1 \
  --result-root /path/to/new-cache-work --output-file /path/to/frozen.json --dry-run

# 5. 生成报告（不覆盖已有文件）
python -m evaluation.simulation report /path/to/campaign/summary.json \
  --output /path/to/campaign/report-new.md
```

- **任务与种子范围**：预设不可与 `--tasks` / `--modes` / `--seeds` / `--seed-range` / `--seed-file` 混用。默认展开 `50 任务 × clean/randomized × 100 seed = 10,000` 回合，每 shard 10 局、交错为 1,000 shard。

## 3. 评测协议、视角与加速

- **冻结缓存与 Seed 策略**：
  - 内置 `benchmarks/robotwin2/robotwin2_100seeds.json` 仅含 HWM 100 seed（无指令），直接跑会逐局做在线专家检查。
  - 已发布 10k 冻结缓存：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json`（`9,804 strict + 196 fallback`，123 个 seed 替换；首次跨机房使用须核验可读，且不等同原 HWM 固定 seed 协议）。
  - `--seed-policy strict`（默认）不换 seed，初始化/专家异常记 `env_error`；`hwm_fallback` 仅显式开启。命中冻结指令的 `strict` 回合跳过在线专家检查（`--online-expert-check` 可强制重验）。
  - 模型随机流按 `(episode_seed, replan_idx)` 构造，指令按 `(mode, task, seed, instruction_type)` 确定性生成。
- **计分与续跑纪律**：`policy_fail` 计入已完成；`env_error` / `execution_error` 不计完成。`--resume` 只重跑未完成与错误项，**不重跑已完成的 `success` / `policy_fail`**。汇报须同时给出 `success/completed` 与 `completed/total`，仅 10,000 局全完成才报正式成绩。
- **观测布局与延迟渲染**：
  - 按 checkpoint 的 `source_camera_layouts` 与 `unnorm_key` 选择布局：`single_top`（默认）发送 `examples[].image: [head_rgb]`；`t_mosaic_3view` 发送 `examples[].images_by_camera`（`top` / `left_wrist` / `right_wrist` 对应环境 `head_camera` / `left_camera` / `right_camera`，三路须齐备），由 Server 拼成 `224×224` 编码。LIBERO / RoboDojo 仍限单相机。
  - 仅需主相机且无录像/额外视觉模态/动态灯光时，自动将观测采集延迟到重规划步（`--no-defer-observations` 关闭，`--save-video` 开启录像）。

## 4. 并发、环境与产物

| 维度 | 规格与约束 |
| :--- | :--- |
| **并发与合批** | 单节点多卡（拒绝多机提交）；每卡 1 个长驻 Server + 默认 4 client（`--clients-per-gpu`）。Server 默认 `--max-batch-size 4 --batch-wait-ms 15`（`1` 禁用合批；合批与串行可能存在微小浮点差异，旧版无合批 campaign 续跑须传 `--max-batch-size 1`）。 |
| **队列与耗时** | 长队列 `20,160` 分钟；`--debug` 为 `240` 分钟（须有界任务/preset，未指定 `--queue` 时走 bcloud debug）。10k 全量约 33–83 GPU 小时（5090 4 client/卡实测约 30 GiB/卡）。 |
| **运行时与环境变量** | 需 RoboTwin/SAPIEN + Vulkan/EGL（默认 `/opt/RoboTwin`，可用 `--runtime` / `--server-python` / `--client-python` 覆盖）；服务读取 `JUICE_T5_DIR`、`JUICE_SIGLIP2_DIR`，EEF7/EEF8 另需 `UFLOW_ROBOTWIN_EEF_URDF`。启动前逐卡做渲染预检（`--skip-render-check` 仅调试用）。服务无鉴权/TLS，仅限可信内网。 |
| **产物与计时口径** | 本地默认写 `evaluation/.result/robotwin2/<run-name>/`，集群写 `/job_data/uflow/<name>`（严禁写回 Bucket 或覆盖旧目录），含 `manifest.json`、`settings.json`、`receipts/`、`claims/`、`ledger.sqlite`、`summary.json`。私有快照与收据存于 `~/uflow-operations/<name>/`。回执 `timings` 中 `t_server_forward` 是 `t_rpc_infer` 子集不可相加；合批前向耗时按请求重复计入，不代表 GPU 总占用。 |