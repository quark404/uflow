# 5090 集群训练与部署指南

本目录维护 NVIDIA RTX 5090 平台的训练配方、集群提交器与本地验证入口。H20 配方独立维护，AIDI 提交工具由两平台共用。

> **架构纪律：** 历史实验过程、消融曲线与运行报告统一归档至 `docs/.report/<date>/<run-id>/`，不在本目录维护流水账或重复双轨脚本。

---

## 1. 目录布局

`deployment/5090/` 按配置、提交、本地工具和性能文档组织：

```text
deployment/5090/
├── configs/                        # 5090 专属训练配方与轨迹任务配置
│   ├── v0_local_4gpu_smoke.yaml    # 混训基线配置（micro=8, checkpoint_every=2）
│   └── trajectory_tasks/           # 轨迹任务混合权重配置
├── submit/                         # 集群任务提交与容器内启动入口
│   ├── submit.py                   # AIDI 集群统一提交入口（支持混训与纯轨迹任务）
│   ├── launcher.py                 # 配方构造与容器内 torchrun 拉起
│   ├── sdk.py                      # 共享 AIDI 提交工具及历史 48 卡内部逻辑
│   └── cluster_storage.sh          # 集群环境变量、编译缓存（/tmp）与存储挂载初始化
├── scripts/                        # 本地验证与数据索引辅助脚本
│   ├── run_local_validation.sh     # 本地双卡独立快照烟雾测试（Smoke Test）
│   ├── run_full_pretrain_smoke.sh  # 全图文 + 多源 RoboTwin Pretrain 双卡验收脚本
│   ├── prepare_image_text.sh       # JFS 图文去重索引构建工具（不自动发布 bucket）
│   └── *.py                        # 预检、索引测速和训练结果分析
├── optimization/                   # 5090 性能优化结论
└── README.md                       # 本使用与布局规范
```

RoboTwin 单作业多卡评测入口和验收状态见 [仿真手册](../../evaluation/simulation/README.md)。

---

## 2. 5090 核心配置基线（V0 选定设置）

| 配置项 | 5090 选定规格与说明 |
| :--- | :--- |
| **数据源与协议** | 20 个已登记 bucket 图文 LMDB（统一 `pre` 协议、`128` 画布 / `12` QA 答案窗、`PAD-tail=0.1`）+ 离线轨迹任务索引；`VisualWebInstruct` 已移出训练 |
| **轨迹任务配比** | `action_policy`、`goal_prediction`、`world_model`、`joint_va`、`world_model_no_language`（权重均等） |
| **DataLoader 并发** | `32` 准备 rank × `16` I/O 线程；单卡每个 DataLoader `num_workers=16`、`prefetch=32` |
| **显存与吞吐优化** | 开启 `torch.compile`、Worker 端分词、文本合批、轨迹批量读图（`batched`）及**轨迹重计算 `trajectory_checkpoint_every=2`**（5090 `micro=8` 必开项，不改变前向数学结果） |
| **通信与内存分配** | BF16 梯度压缩；`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| **Batch 与里程碑** | 默认 `micro_batch_size=8`：<br>• **40k 规格：** `micro=8 / accum=8`（每 1k 验证，每 5k 保存，保留 8 个里程碑）<br>• **32 卡 60k 规格：** `micro=8 / accum=16 / global_batch=4096`（每 5k 保存，保留 12 个里程碑） |
| **学习率调度** | Linear warmup `5,000` 步至 `4e-4`，随后保持恒定（不随 batch size 自动缩放） |
| **镜像补丁与输出** | 提交附件携带 `APSW 3.46.1.0` wheel 在任务内离线安装；编译缓存写节点 `/tmp`，训练输出写 `/job_data/juice_train/<run>/`，TensorBoard 写 `/job_tboard/<run>/` |

- 有效消融与性能基线见 [optimization/README.md](optimization/README.md)，数据版本台账见 [图文数据](../../data/vqa/README.md) 与 [RoboTwin 手册](../../data/trajectory/robotwin.md)。

---

## 3. 集群提交与配置预检

### A. 配置预检（本地 CPU 执行，不读数据、不占 GPU）
```bash
python -m scripts.train.train \
  --config deployment/5090/configs/v0_local_4gpu_smoke.yaml \
  --dry-run --world-size 32 \
  --set micro_batch_size=8 grad_accum_steps=16 batch_size=4096 num_steps=60000
```

### B. AIDI 集群提交
在仓库根目录且**同一 Shell 清除代理环境变量**后执行：

```bash
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

python -m deployment.5090.submit.submit \
  --config deployment/5090/configs/v0_local_4gpu_smoke.yaml \
  --full-nodes 4 --global-batch-size 4096 --num-steps 60000 \
  --apsw-wheel <已验证_apsw_wheel_路径> \
  --directory <新的独立提交目录>
```

- **节点与队列：** `--full-nodes 4` 默认对应 `bcloud-bj` 32 卡，也可显式加 `--full-queue project-5090-robot-lab-acloud-langfang` 使用廊坊 32 卡；`--full-nodes 1` 默认对应廊坊 8 卡（AIDC 队列需显式指定）。省略 `--full-nodes` 时默认启动 4 卡 500 步调试任务。全量任务可用 `--dry-run --run-name <新实验名>` 只检查拓扑和配置。
- **预算与冻结纪律：** 自动重试默认关闭；40k / 60k 任务输出盘预算分别需预留至少 `200 GiB` / `300 GiB`。提交目录自动保存冻结源码、`accepted_job.json` 与实际配置，严禁修改运行中的快照。
- **配置路径：** `--config` 必须位于 `deployment/5090/`，以便提交快照和容器使用相同相对路径。
- **廊坊 4×8 运行时：** 当前固定镜像内置 APSW 3.46.1.0，无需重复提供 `--apsw-wheel`。EEF8 配方通过 `--fk-wheels` 携带已验证的离线 FK wheel 目录，启动时先检查导入。

---

## 4. 本地验证与专用数据接口

- **本地双卡烟雾测试：**
  ```bash
  bash deployment/5090/scripts/run_local_validation.sh
  ```
  使用独立源码快照、两块空闲 GPU、只读 bucket 与可写 `/job_data`（不依赖 JFS），默认跑 `500` 步（`250/500` 验证与保存），用于验证链路连通性（不可替代全量或大 batch 验收）。
- **RoboTwin 2.0 配方：**
  通过 `python -m deployment.5090.submit.launcher robotwin` 指定 `--dataset robotwin2 --stage pretrain|posttrain --action joint|eef7|eef8`（默认 `--state none`），默认与图文混训；`--trajectory-only` 使用纯轨迹配方。`pretrain EEF8` 必须绑定固定 `min/max` 归一化表（`--eef8-xyz-stats`）；全量训练需要已发布的 `--task-cache-dir`，`--episodes-per-source` 仅限小测。冻结后的集群配方使用 `submit.submit robotwin-prepare` / `robotwin-submit`。
- **图文去重索引与全量预演：**
  - `bash deployment/5090/scripts/prepare_image_text.sh <JFS输出目录> <持久化JFS索引目录> [--datasets 来源...]`：构建所选来源去重索引（不自动发布至 bucket）。
  - `bash deployment/5090/scripts/run_full_pretrain_smoke.sh <唯一run名> <bucket任务索引目录>`：执行全图文 + 19 源 RoboTwin EEF8/no_state 双卡 `500` 步验收测试。

---

## 5. 留出验证

- **固定留出集：** 固定留出 `1,000` 条图文样本（按 LMDB 内物理图像隔离，跨库重复需依赖去重索引）与 `100` 条完整轨迹 episode（先隔离再切分窗口）。流式 worker 游标不随 checkpoint 持久化。
- 图文验证按 LMDB 内物理图片隔离；没有跨源去重索引时，不保证跨来源相同图片隔离。
- TensorBoard 事件写 `/job_tboard/<run_name>/`，由 rank 0 写入；空白页面先检查平台 logdir、event 标量及目录权限。`train/loss_{V,L,A}` 和 `validation/` 下对应指标是 flow loss，不等于评测成功率。
