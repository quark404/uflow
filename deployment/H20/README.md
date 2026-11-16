# H20集群训练提交

本文维护 H20 提交方法与多机验收边界；[训练数据台账](../../data/vqa/README.md)描述当前 V0 数据，不代表历史 H20 集群配方。

## 保留的入口

| 入口 | 用途 |
|---|---|
| `submit_1b_multinode.py`＋`configs/local_1b_bucket.yaml` | 当前约 1B 全量图文＋ABC 配方，提交廊坊 4×8 或北京 2×8 H20 |
| `mixed_h20.py`＋`submit_cfg_mixed_h20_24gpu.json` / `submit_cfg_mixed_h20_32gpu.json` | 历史 3B 全量 VQA＋ABC 配方；3×8 / 4×8 H20 |
| `smoke.py`＋`submit_cfg_smoke_4gpu.json` / `submit_cfg_smoke_8gpu.json` | 可选 V/L 基础环境检查，不是完整三模态混训 |
| `install_runtime.py`＋`constraints-h20.txt` | 安装/检查固定依赖；成品镜像使用 `--check-only`，不在训练节点在线安装 |
| `Dockerfile.h20` | 本地与网页共用的独立构建指令，不需要 `COPY` 或上传文件；依赖版本与约束文件由回归测试校验 |
| `run_local_1b_2gpu.sh`＋`configs/local_1b_bucket.yaml` | 本机两张或四张 H20、约 1B 模型性能测试 |
| `train_robotwin2.py`＋`run_robotwin2_local.sh` | RoboTwin 纯轨迹 pretrain/posttrain；`train_robotwin2.py --mixed-vqa` 额外选择完整图文配方，尚待数据及训练验收 |

训练超参数放 `configs/`；提交 JSON 只管理资源、镜像、上传和启动；所有训练复用 `juice.training.engine.train`，不复制训练循环。开发机使用标准 `scripts.train.train`，不再维护旧 VQA 专用 shell 启动器。

RoboTwin 使用通用 `train_robotwin2.py` / `run_robotwin2_local.sh`，通过参数选择表示、state、任务和训练预算，
不再维护绑定某天模型路径的排队或对比脚本。依赖由 `UFLOW_RUNTIME_SITE`、`UFLOW_EEF_SITE` 指定，
bucket 只读；具体归一化和配方见数据手册。

`train_robotwin2.py --mixed-vqa` 使用 H20 模型及计算设置，并引用当前 21 个图文来源及去重配置；
新去重索引尚未完成并发布，不能以此配方启动完整混训；
pretrain EEF8 必须提供对应 19 来源的固定 XYZ 表。单卡 `micro64 / accum2` 的 batch 为 128，
实际显存尚未验证。纯轨迹默认行为不变。数据缺口及验收进度见 [就绪清单](../../data/readiness.md)；
准备未完成前不要把此入口当作全量训练通过。使用 `--prepare-only` 仅生成并校验配方，不会启动训练。

本机测试入口使用 32 个 CPU 准备 rank、每 rank 16 个 I/O 线程，随后按 `UFLOW_GPU_DEVICES` 中的两张或四张 GPU 训练；默认物理 GPU 6、7。默认每卡每域 `workers16 / prefetch16`，容器共享内存上限 128 GiB，可分别通过 `UFLOW_WORKERS`、`UFLOW_PREFETCH`、`UFLOW_SHM_SIZE` 覆盖。容器打开文件软限制为 65535；输出默认位于按日期划分的 JFS 目录，可自行指定。Bucket 只读挂载，使用已有 ABC 任务索引。当前默认 `micro64 / accum4`，200 step、两卡 global batch 512、四卡 1024；启用轨迹视觉合批，不保存 checkpoint，也不触发验证：

```bash
bash deployment/H20/run_local_1b_2gpu.sh /path/to/jfs/run
```

可通过 `UFLOW_MICROS="64 128" UFLOW_STEPS=100 UFLOW_GPU_DEVICES=4,5,6,7` 调整测试规格；镜像缺少的 APSW 和 TensorBoard 可放在输出目录的 `apsw/`，或通过 `UFLOW_RUNTIME_SITE` 指定已有依赖目录。
省略输出目录时，测试结果自动写入 JFS `uflow-training/YYYY-MM-DD/` 下的独立目录；
运行时依赖需通过 `UFLOW_RUNTIME_SITE` 指定。

本机和 H20 集群配方已设置 `mmrit_sdpa_backend: cudnn` 与 `ddp_bucket_cap_mb: 100`；
只影响 MM-RiT 注意力和 DDP，不影响冻结编码器。本机脚本末尾传入
`mmrit_sdpa_backend=auto ddp_bucket_cap_mb=null mixed_merge_vision=false` 可回退。
视觉合批在本机及新提交的 1B 多机配方中启用，不代表历史 3B 配方已启用。
普通训练配置和 5090 默认不变；当前多机配方尚待运行验证。详细结果见 [H20 优化结论](optimization/README.md)。

镜像与构建方法见[容器环境](../../docs/install.md#集群镜像)。现用 `uflow-h20-20261030-1` 镜像不含 TensorBoard；新 1B 提交入口随源码上传已验证的离线 APSW 和 TensorBoard 依赖，启动前检查导入，不在线安装。旧 3B 模板未携带该附件，不能直接运行启用 TensorBoard 的配方。不要覆盖已有镜像标签。

其他开发机（包括 5090）使用 `scripts.train.train`，先 `--dry-run` 再实机短测；不要删除 `mixed_h20.py` 的 H20/24或32-rank 门槛冒充通用启动器。新机器的显存与分片限制见 [训练手册](../../docs/train.md#启动规则)。

## 历史 3B 混训流程

1. **运行时、资源与数据检查**：检查固定依赖与每节点 8 张 H20。模型、VQA、ABC 清单、LMDB、英文 WAM 均从 bucket 只读加载，不依赖 JFS；每节点验证 `/job_data` 可写且至少剩余 200 GiB。bucket 已有文件禁止覆盖、删除、重命名；获批新增清单使用独立版本路径。
2. **全量准备**：24 / 32 个现有 rank 在 CPU/Gloo 阶段分工读取，每 rank 16 个 I/O 线程，每节点最多 128 个线程。本地四卡用 4 rank×16 I/O，不额外创建 CPU 交接进程。
3. **直接训练**：完整 V/L/A、AdamW、双 EMA，micro4 / accum4，global batch 为 **384 / 512**。只调用一次训练器，从零开始；不跑独立 smoke、不在第 100 步验收或退出、不加载 checkpoint 续训。全量数据在本次启动时只准备一次，不保存过滤索引。
4. **固定预算**：默认 `--num-steps 21900 --hours 24`，训练预算含全量准备、初始化与保存，不含前置环境检查及排队；平台上限 25 小时。每 900 步滚动保存，只保留最新一份；预留最后 600 秒保存。达到步数或时间预算即结束，计划写 `training_plan.json`。不自动重提任务或改变模型规模。

每节点 CPU/内存以平台实际返回为准，不由 GPU 数推断。加载性能见[数据加载报告](../../docs/loading.md)，GPU 性能见[训练性能报告](../../docs/performance.md)；单机短测不替代四节点验收。

预检、数据准备与训练使用 `juice.utils.distributed.init_process_group`，以独立 `PrefixStore` 隔离每次建组，避免读取持久 store 中已关闭的旧端口。

## 多机状态

- 历史记录：2026-11-01 的 `acloud-2df30d4e2fdb` 使用 3×8 H20、五源 VQA＋ABC 七任务，完成从零训练 100 步、均值 3.607 秒/步并保存 checkpoint；随后续训首步 OOM，任务失败。该结论来自 Git 历史数据台账（`55a81b6`），本次未找到原始日志，不能当作当前版本长期验收。后续直接训练任务 `acloud-face352dc775` 的历史记录只确认已启动、当时尚无 step 日志。
- 历史 `mixed_h20.py` 为 3B、五源 VQA＋ABC 七任务，24 卡 `micro4 / accum4 / batch384`；新 `submit_1b_multinode.py` 则使用约 1B、十源图文＋ABC 五任务。不能将本机速度或容量直接外推至多机。
- 每卡一个训练 rank，所有 rank 协同 CPU 数据准备；训练前切换 NCCL，梯度累积的最后一次反向才做 DDP 同步，loss 和验证指标跨 rank 汇总，只有 rank 0 写日志与 checkpoint。2026-11-11 本机 CPU 多进程回归覆盖建组切换、累积梯度和固定验证集分片；不是跨节点 NCCL 验收。
- cuDNN attention 和 DDP 100 MiB bucket 尚未验证历史 3B 多机显存、数值或性能；1B 多机性能、`/job_data` 的最终持久化及 `/job_tboard` 与平台页面映射也需实际确认。
- 2026-11-11 已分别提交廊坊 32 卡 `micro64 / accum2` 和北京 16 卡 `micro64 / accum4` 两组 1B 任务，global batch 均为 4096；每 20 步记录、1000 步验证、5000 步保存。任务使用各自冻结的源码与依赖快照，本地后续修改不会改变已提交任务。排队或提交成功不代表多机训练已通过。

## 提交与输出

当前 1B 入口使用 `langfang` 或 `beijing` 选择目标队列，并需要一个全新的私有提交目录；执行会真实提交任务。**已有同目标活动任务时不要重复提交**：

```bash
conda activate juice
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  python deployment/H20/submit_1b_multinode.py langfang --directory /path/to/private/new-submit-dir
```

16 卡使用 `beijing`；需要先确认提交环境、离线依赖和 bucket 可访问。脚本将源码及依赖快照上传，集群运行时不读取开发机 JFS。

历史 3B 模板默认 `execute=false`、`JUICE_CLUSTER_IO_CONFIRMED=0`，下列命令不会直接申请正式训练资源：

```bash
conda activate juice
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  RoboOrchardJob-AIDISubmit submit_from_config --config deployment/H20/submit_cfg_mixed_h20_24gpu.json
```

提交包上传使用内网 OSS，不能走开发机的外网代理；上述清理只影响本次提交进程，不修改全局环境或其他下载任务。上传失败后先按 run name 查询服务端，确认没有已创建任务再重试。

真实提交使用唯一 run name 和 JFS 私有源码/配置快照，先确认只读输入与资源权限，并查询已有任务避免重复提交。平台已分 rank 时不能在每个 rank 中再启动 torchrun。SDK 上传目录的落点、依赖 user-site 和相对路径由模板处理，不在开发机或 bucket 中安装依赖。

| 证据 | 含义 |
|---|---|
| 冻结源码、实际配置、`run_manifest.json` | 当次代码与数据选择；后续工作树修改不影响它 |
| `log.jsonl`、`result.json` | 实际 step、loss、性能和停止原因，不用 job ID 代替训练验收 |
| `training_plan.json` | 历史 3B 模板生成的步数、时间预算和保存间隔 |
| `checkpoints/` | 训练状态；保留策略以实际配方为准，新 1B 配方设置了 5000 步里程碑 |
| `monitor_summary.json` / `monitor_result.json` | 提交目录中的状态回查 / 终态结果；排队不等于起训 |

可能含密码的 SDK 回执和实际提交配置只放 JFS 私有目录，不进入 Git、不打印凭据。源码快照不是数据索引。环境和模型路径见[安装说明](../../docs/install.md)，通用 CLI、保存恢复语义见[训练手册](../../docs/train.md)。

**运行目录为主节点 `/job_data/uflow/<run_name>/`**；新 1B 入口的缓存及 IPC 临时目录使用 `/tmp`，集群不读取开发机 JFS 快照。仅主节点保存 checkpoint，不创建跨节点恢复副本。`/job_data` 的任务结束保留/导出由平台策略决定，不能当作已持久化到 bucket 或 JFS；结束前需核实导出方式。

## TensorBoard

混训模板设置 `TENSORBOARD_DIR=/job_tboard`，训练配方启用 `tensorboard: true`；仅全局 rank 0 将训练 / 固定验证集 loss、学习率、吞吐和显存写入 `/job_tboard/<run_name>/events.out.tfevents.*`。参考 HWM 使用这一容器入口，网页 `/cpfs/plat_gpu/platform/tensorboard/<job_id>` 的实际挂载对应仍须在集群核实，不把具体 job ID 写死。

新 1B 入口通过随提交上传的离线依赖补充 TensorBoard；导入检查不等于集群网页已验证。旧 3B 模板仍需解决镜像依赖。完整配置、曲线和排查说明见[训练手册](../../docs/train.md#日志与保存)。
