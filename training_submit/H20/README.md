# H20集群训练提交

本文只维护提交方法与运行约定。**每版用了哪些数据、job ID、运行状态及 JFS 证据只在[训练数据台账](../../data/TRAINING_DATASETS.md)维护**，不在多个文档复制状态日志。

## 保留的入口

| 入口 | 用途 |
|---|---|
| `mixed_h20.py`＋`submit_cfg_mixed_h20_24gpu.json` / `submit_cfg_mixed_h20_32gpu.json` | 全量 VQA＋ABC 混训；3×8 / 4×8 H20，从零连续训练，无 pilot、无自动续训 |
| `smoke.py`＋`submit_cfg_smoke_4gpu.json` / `submit_cfg_smoke_8gpu.json` | 可选 V/L 基础环境检查，不是完整三模态混训 |
| `install_runtime.py`＋`constraints-h20.txt` | 安装/检查固定依赖；成品镜像使用 `--check-only`，不在训练节点在线安装 |
| `Dockerfile.h20` | 本地与网页共用的独立构建指令，不需要 `COPY` 或上传文件；依赖版本与约束文件由回归测试校验 |

训练超参数放 `configs/`；提交 JSON 只管理资源、镜像、上传和启动；所有训练复用 `juice.train.trainer.train`，不复制训练循环。开发机使用标准 `scripts.train.train`，不再维护旧 VQA 专用 shell 启动器。

新镜像选用 DLP CUDA 12.8 / Torch 2.8 底座，网页与本地共用同一构建入口，方法及验证边界见 [容器环境](../../docs/INSTALL.md#集群镜像)。**模板仍引用 `yaoting.huang-test:uflow-h20-20261030-1`，该镜像不含 TensorBoard，下一次启用可视化前须发布新标签。** 启动时仅执行 `--check-only`，不在线安装依赖。平台拒绝该镜像的 `@sha256` 引用，实际提交使用标签并归档 digest；不要覆盖旧标签。

其他开发机（包括 5090）使用 `scripts.train.train`，先 `--dry-run` 再实机短测；不要删除 `mixed_h20.py` 的 H20/24或32-rank 门槛冒充通用启动器。新机器的显存与分片限制见 [训练手册](../../docs/TRAIN.md#迁移到-5090-等新机器)。

## 当前混训流程

1. **运行时、资源与数据检查**：检查固定依赖与每节点 8 张 H20。模型、VQA、ABC 清单、LMDB、英文 WAM 均从 bucket 只读加载，不依赖 JFS；每节点验证 `/job_data` 可写且至少剩余 200 GiB。bucket 已有文件禁止覆盖、删除、重命名；获批新增清单使用独立版本路径。
2. **全量准备**：24 / 32 个现有 rank 在 CPU/Gloo 阶段分工读取，每 rank 16 个 I/O 线程，每节点最多 128 个线程。本地四卡用 4 rank×16 I/O，不额外创建 CPU 交接进程。
3. **直接训练**：完整 V/L/A、AdamW、双 EMA，micro4 / accum4，global batch 为 **384 / 512**。只调用一次训练器，从零开始；不跑独立 smoke、不在第 100 步验收或退出、不加载 checkpoint 续训。全量数据在本次启动时只准备一次，不保存过滤索引。
4. **固定预算**：默认 `--num-steps 21900 --hours 24`，训练预算含全量准备、初始化与保存，不含前置环境检查及排队；平台上限 25 小时。每 900 步滚动保存，只保留最新一份；预留最后 600 秒保存。达到步数或时间预算即结束，计划写 `training_plan.json`。不自动重提任务或改变模型规模。

每节点 CPU/内存以平台实际返回为准，不由 GPU 数推断。加载性能见[数据加载报告](../../DATA_LOADING_OPTIMIZATION.md)，GPU 性能见[训练性能报告](../../TRAINING_PERFORMANCE.md)；单机短测不替代四节点验收。

预检、数据准备与训练使用 `juice.distributed.init_process_group`，以独立 `PrefixStore` 隔离每次建组，避免读取持久 store 中已关闭的旧端口。

## 提交与输出

从仓库根目录执行；模板默认 `execute=false`、`JUICE_CLUSTER_IO_CONFIRMED=0`，下列命令不会直接申请正式训练资源：

```bash
conda activate juice
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  RoboOrchardJob-AIDISubmit submit_from_config --config training_submit/H20/submit_cfg_mixed_h20_24gpu.json
```

提交包上传使用内网 OSS，不能走开发机的外网代理；上述清理只影响本次提交进程，不修改全局环境或其他下载任务。上传失败后先按 run name 查询服务端，确认没有已创建任务再重试。

真实提交使用唯一 run name 和 JFS 私有源码/配置快照，先确认只读输入与资源权限，并查询已有任务避免重复提交。平台已分 rank 时不能在每个 rank 中再启动 torchrun。SDK 上传目录的落点、依赖 user-site 和相对路径由模板处理，不在开发机或 bucket 中安装依赖。

| 证据 | 含义 |
|---|---|
| 冻结源码、实际配置、`run_manifest.json` | 当次代码与数据选择；后续工作树修改不影响它 |
| `log.jsonl`、`result.json` | 实际 step、loss、性能和停止原因，不用 job ID 代替训练验收 |
| `training_plan.json` | 从零连续训练的步数、时间预算和保存间隔 |
| `checkpoints/` | 完整训练状态，成功原子保存新文件后删除旧文件，只保留最新一份 |
| `monitor_summary.json` / `monitor_result.json` | 提交目录中的状态回查 / 终态结果；排队不等于起训 |

可能含密码的 SDK 回执和实际提交配置只放 JFS 私有目录，不进入 Git、不打印凭据。源码快照不是数据索引。环境和模型路径见[安装说明](../../docs/INSTALL.md)，通用 CLI、保存恢复语义见[训练手册](../../docs/TRAIN.md)。

**运行目录为主节点 `/job_data/uflow/<run_name>/`**，缓存同样在 `/job_data`，IPC 临时目录保持 `/tmp`；集群不读取开发机 JFS 快照。仅主节点滚动保存最新 checkpoint，不创建跨节点恢复副本。`/job_data` 的任务结束保留/导出由平台策略决定，不能当作已持久化到 bucket 或 JFS；结束前需核实导出方式。

## TensorBoard

混训模板设置 `TENSORBOARD_DIR=/job_tboard`，训练配方启用 `tensorboard: true`；仅全局 rank 0 将训练 / 固定验证集 loss、学习率、吞吐和显存写入 `/job_tboard/<run_name>/events.out.tfevents.*`。参考 HWM 使用这一容器入口，网页 `/cpfs/plat_gpu/platform/tensorboard/<job_id>` 的实际挂载对应仍须在集群核实，不把具体 job ID 写死。

**现用 `uflow-h20-20261030-1` 镜像实测缺少 TensorBoard**。Dockerfile 已加入 `tensorboard==2.21.0`；下一次启用可视化前先构建、发布新的镜像标签并更新私有提交配置，不覆盖旧标签，不在训练节点在线装包。模板仍保留原镜像，不代表新功能已在该镜像通过。未重建前仅测试旧流程可显式设置 `tensorboard: false`；不能因此声称网页可视化可用。完整配置、曲线和排查说明见[训练手册](../../docs/TRAIN.md#tensorboard-可视化)。
