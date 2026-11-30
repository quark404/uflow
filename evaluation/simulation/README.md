# 仿真评测使用手册

仿真与 VQA 独立计分。模型服务和 RoboTwin 客户端通过 WebSocket 解耦；动作、state
和归一化遵循 checkpoint 契约，不由评测脚本改写。

## 模块

| 路径 | 职责 |
|---|---|
| `server/` | checkpoint 加载、策略服务及独立推理随机流 |
| `benchmarks/robotwin2/` | 环境适配、观测与动作、seed 清单和回合执行 |
| `runners/` | 清单、缓存、领取 shard、回执、续跑与集群提交 |
| `core/` | 通用接口和新旧 summary 的报告转换 |
| `benchmarks/{robodojo,libero}/`、`analysis/` | 其他仿真适配与离线分析 |

RoboTwin campaign 使用本手册中的入口；不要修改历史作业的运行中快照。

## 命令速查

替换尖括号内路径；下列 `--dry-run` 不申请资源。集群提交前须获得授权、清除代理，
并保证输入与输出路径在目标容器内可访问。

```bash
# 三种预设分别为 8、80、10,000 回合；去掉 --dry-run 执行
python -m evaluation.simulation run --checkpoint <ckpt> --preset local-smoke --dry-run
python -m evaluation.simulation run --checkpoint <ckpt> --preset cluster-smoke --dry-run
python -m evaluation.simulation run --checkpoint <ckpt> --preset cluster-full --dry-run

# 单节点多卡集群：指定 --queue 可覆盖默认队列；去掉 --dry-run 才提交
python -m evaluation.simulation submit --checkpoint /horizon-bucket/<ckpt> \
  --run-name <name> --directory ~/uflow-operations/<name> --gpus-per-node 4 \
  --preset cluster-smoke --episode-shard-size 5 --debug --dry-run
python -m evaluation.simulation submit --checkpoint /horizon-bucket/<ckpt> \
  --run-name <name> --directory ~/uflow-operations/<name> --gpus-per-node 8 \
  --prepared-seed-cache /horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json \
  --preset cluster-full --dry-run

# 一次性构建 seed + 指令缓存，不加载 checkpoint；追加 --resume 恢复
python -m evaluation.simulation build-cache --gpus 0,1 \
  --result-root /path/to/new-cache-work --output-file /path/to/frozen.json --dry-run
python -m evaluation.simulation build-cache --submit --run-name <cache-name> \
  --directory ~/uflow-operations/<cache-name> --queue project-5090-robot-lab-bcloud-bj \
  --gpus-per-node 8 --result-root /path/to/new-cache-work \
  --output-file /path/to/frozen.json --dry-run

# 使用隔离的原 strict 回执副本，debug 队列仅补未成功项；不覆盖原目录
python -m evaluation.simulation build-cache --submit --resume --resume-fallback-failed \
  --resume-inspection-root /path/to/local-strict-receipts --run-name <patch-name> \
  --directory ~/uflow-operations/<patch-name> --queue project-5090-horizon-labs-aidc \
  --debug --gpus-per-node 4 --result-root /job_data/uflow/<new-patch-work> \
  --output-file /job_data/uflow/<new-patch-cache>.json --dry-run

# 消费完整冻结缓存；续跑使用相同 checkpoint、推理参数与原目录
python -m evaluation.simulation run --checkpoint <ckpt> --gpus 0,1 \
  --prepared-seed-cache /path/to/frozen.json --result-root /path/to/new-campaign
python -m evaluation.simulation run --checkpoint <ckpt> --gpus 0,1 \
  --result-root /path/to/new-campaign --resume

# 默认写 summary.md；目标已存在时指定新的 --output，不覆盖历史报告
python -m evaluation.simulation report /path/to/campaign/summary.json \
  --output /path/to/campaign/report-new.md
```

预设不可与 `--tasks`、`--modes` 或 seed 覆盖参数混用。局部调试可显式指定
`--tasks adjust_bottle --modes clean randomized --seeds 0,1`；本地 `run` 也支持
`--seed-range START:END`（不含 END）和 `--seed-file`。不指定 preset 或 seed
参数时展开全部 50 任务 × 2 场景 × 100 seed = 10,000 回合，默认每 shard 10 局，
交错排列为 1,000 shard。
全量集群 `submit`（包括未指定 preset/seed 的隐式全量）必须传入可读的
`--prepared-seed-cache`，且所选回合均须有冻结指令；预检会输出源路径和回合数。
不改变本地 `run`、smoke preset 或显式 `--seeds` 调试的原默认行为。

## 协议与加速

- 内置 `benchmarks/robotwin2/robotwin2_100seeds.json` 冻结 HWM 的 100 个 seed，
  不含指令；直接运行仍逐局在线专家检查并确定性选取指令。
- 已发布的 10,000 条 seed + 指令缓存：
  `/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json`。
  其中 strict 9,804 条、fallback 196 条，实际替换 123 个 seed；首次在各机房使用前
  须核验路径可读。该混合清单并非原 HWM 固定 seed 标准协议。
- `build-cache` 预先专家检查并冻结实际指令，全部完成后原子发布 `frozen.json`
  和可选的 `--output-file`，不会覆盖不同缓存。`strict` 原 seed 失败不换 seed；
  按相同输入和设置加 `--resume` 重新处理缺口。仅在目标容器确实挂载并可写时才可
  将输出指向 JFS。评测传入 `--prepared-seed-cache` 后，命中冻结指令的 `strict`
  回合跳过在线专家检查，只 setup 一次；`--online-expert-check` 可显式重验。
- `--resume-fallback-failed` 仅用于续建原 `strict` 清单：成功回执不重跑，
  未成功条目使用 fallback；冻结文件逐项记录 planned/actual seed 和筛选策略，
  顶部记录 strict/fallback/replaced 数量。`--resume-inspection-root` 指向原回执的
  独立本地副本；集群提交时将其放进新快照，并只在新工作目录不存在时复制，续跑仍
  使用同一工作目录。补齐后的混合 seed 缓存并非原 HWM 固定 seed 标准协议。
- `--seed-policy strict` 默认不替换 seed，初始化或专家异常为 `env_error`；
  `hwm_fallback` 显式开启后可重试并更换 seed，不再属于原固定 seed 标准协议。
  回执记录 planned/actual/model seed 与实际指令。模型随机流按
  `(episode_seed, replan_idx)` 构造，指令按 `(mode, task, seed, instruction_type)`
  确定性生成；这不意味着与旧链路指令相同。
- `policy_fail` 是已完成但策略未成功；`env_error` 和 `execution_error` 不计完成。
  `--resume` 不重跑已完成的 `success` 或 `policy_fail`，重试未完成及错误项。
  同时报告 `success/completed` 和 `completed/total`；仅标准 10,000 局全部完成
  才报告正式 `success/10000`，不能以部分结果外推。
- 模型声明仅需主相机 RGB 时跳过无用相机采集；无视频、额外视觉模态、交互渲染及
  动态随机灯光时，延迟中间步观测至策略实际需要，物理步进和成功判定不变。
  否则保持原路径。`--no-defer-observations` 用于对照，`--save-video` 启用视频。

RoboTwin2 按 checkpoint 的 `source_camera_layouts` 和 `unnorm_key` 选择观测协议，
未声明的源沿用 checkpoint 的默认布局。旧 checkpoint
默认 `single_top`，请求仍为 `examples[].image: [head_rgb]`。`t_mosaic_3view` 请求使用
`examples[].images_by_camera`（`top`、`left_wrist`、`right_wrist` → `uint8` RGB `[H,W,3]`，
三路必须齐备且非空），对应环境的 `head_camera`、`left_camera`、`right_camera`。Server 用
训练共用的拼图器合成一张 `224×224` 再编码；每个重规划请求仍可独立入队并合批，延迟观测
只在执行到重规划时采集三路 RGB。LIBERO 和 RoboDojo 仍要求单相机策略。

## 环境与输出

`--gpus auto` 使用全部可见 GPU；每卡启动一个长驻 Server、一个本地空闲端口和默认
4 个 client（`--clients-per-gpu` 可调）。`num_workers × gpu_per_worker` 中 `1 × 8`
是单机 8 卡；多机回执聚合未验证，入口会拒绝。默认长队列 20,160 分钟，`--debug`
为 240 分钟并须使用有界任务/seed 或 smoke preset；未指定队列时 debug 选择 bcloud
debug 队列。按单卡每分钟 2–5 局估计，全量约 33–83 GPU 小时，实际墙钟受卡数、
并发及任务长尾影响。此前 5090 四 client/卡采样约 29.7–30.7 GiB/卡，容量与端口
需预留余量，具体以环境和模型实测为准。
Server 默认 `--max-batch-size 4 --batch-wait-ms 15`，按独立回合随机流合批；
`--max-batch-size 1` 禁用合批。合批与串行的浮点算子可能存在数值差异，
不可假定逐位相同。旧版无合批配置的 campaign 续跑须指定 `--max-batch-size 1`，
以免在同一 campaign 中混用执行协议。

需要 uflow 推理依赖、RoboTwin/SAPIEN 和 Vulkan/EGL；默认运行时 `/opt/RoboTwin`，
可指定 `--runtime`、`--server-python`、`--client-python`。服务使用
`JUICE_T5_DIR`、`JUICE_SIGLIP2_DIR`，EEF7/EEF8 还需要 `UFLOW_ROBOTWIN_EEF_URDF`。
启动前逐卡进行渲染设备预检；`--skip-render-check` 仅用于另行确认环境的调试。
服务不提供鉴权或 TLS，只应在可信网络运行。

新 campaign 默认位于 `evaluation/.result/robotwin2/<run-name>/`，也可用
`--result-root` 指向独立可写目录；不要覆盖历史目录或写 bucket。包含冻结
`manifest.json`、`settings.json`、独立 `receipts/`、`claims/`、worker/server 日志、
控制器 `ledger.sqlite` 和 `summary.json`。单个控制器收集回执，异常退出后可恢复。
集群 `submit` 的结果目录为 `/job_data/uflow/<name>`，跨作业续跑前需将结果放到下个
作业可访问的可写路径。提交的私有快照及脱敏 `accepted_job.json`、`git-head.txt`、
`git-status.txt` 放在 `~/uflow-operations/<name>/`；HEAD 不能单独代表未提交的快照内容。

本地同一 Server 的两个 clean seed 已验证优化前后输入与动作逐位一致；跨 GPU 或
Server 重启仍观察到数值差异，randomized 和完整真实 campaign 尚未获得同等价性验收。
分段耗时写入回执 `timings`，其中 `t_server_forward` 是 `t_rpc_infer` 的子集，
不能相加；未完成的 CUDA 事件可能为 `null`。`inference_metrics` 含 RPC、
观测次数及 batch size；summary 汇总排队、前向和 RPC 耗时，合批前向时间按请求
重复计入，不代表 GPU 总占用时间。
