# `submit_cfg.json` 参数说明与 Vision-Language Base 适配记录

> 当前 8 卡集群 smoke 方案见 `training_submit/README.md` 和 `submit_cfg_smoke_8gpu.json`，提交记录见 `submission_log.md`。现已核对 `juice` 的提交器：支持 `torchrun`，`wall_time` 单位为分钟。本文保留早期未核对提交器时的旧 64 卡模板分析，不是本次提交配置。

> 数据入口更新：当前 Base 已切换为 `data/dataset_info.json` 登记的原文件直读方式，不复制、不打包；见 `data/README.md`。本文后面的 WebDataset 分片、manifest 与占位计数说明仅适用于旧数据入口。

核对日期：2026-10-26。当前阶段目标：先跑通 **Vision + Language 两模态、JUICE 主干从零初始化的 Base 训练**，暂不接入 Action；数据集尚未确定。

本文逐项解释 `training_submit/submit_cfg.json`，并记录它与当前代码的对应关系。本次仅新增说明文档，**不修改原提交 JSON，不提交集群任务**。

## 1. 先明确配置的职责与证据边界

当前 JSON 是 **HoloBrain / RoboOrchard 的旧提交模板，不是可直接运行的 JUICE 配置**。仓库中没有找到读取这套 JSON 的集群提交器、平台 SDK 或字段 schema，因此需要区分：

- **代码已确认**：JUICE 训练入口、CLI 参数、双模态分支、数据格式、batch 校验、模型加载与输出结构。
- **模板推断**：JSON 的调度字段用途，以及 `cmd` 在训练前执行的意图。实际默认值、路径转换和执行顺序以提交器为准。
- **平台待确认**：`wall_time` 单位、launcher 支持列表、bucket 权限/归档、上传目录布局、密码用途等。不能把字段名称推测当成平台承诺。

三层配置应分别处理：

```text
training_submit/submit_cfg.json       集群层：镜像、资源、挂载、上传、启动命令
    ↓ 外部提交器（本仓库未提供）
scripts/train/train.py               入口层：--config / --set / --resume / --max-steps
    ↓
configs/base/base_vl.yaml             训练层：数据、目标、batch、学习率、步数、输出
    ↓
juice/train/trainer.py               实际构建模型、读取数据、优化和保存 checkpoint
```

**JUICE 不会自动读取提交 JSON。** 例如 `job_name` 不会自动成为训练的 `run_name`，`input_bucket` 也不会自动成为训练数据集。

现有 `training_submit/training.md` 主要面向三模态 VLA，其 `.pt` 特征缓存、动作参数和 `vla_tasks` 不应直接用于当前 Base 阶段。`readme-base.md` 可作双模态背景材料，但启动细节仍需按本文核对。

## 2. 全部 15 个顶层字段

以下“当前值”来自现有 JSON；涉及平台行为的解释仍受第 1 节证据边界约束。

| 字段 | 类型 / 当前值 | 含义、影响与确认边界 | Vision-Language Base 后续处理 |
|---|---|---|---|
| `job_name` | 字符串；`holobrain_alldata` | 提交给平台的任务名称，通常用于任务识别；命名限制、重名处理需查平台。不是 JUICE 的运行目录名。 | 改成易识别的名称，例如 `juice_base_vl_smoke`；另设 YAML 的 `run_name`。 |
| `workspace_folder` | 字符串；`submit-holobrain` | 按名称推断是提交工作目录/代码打包目录标识。它是本地 staging 目录、远端工作目录，还是两者映射，仓库无法确认；不能认定它等于 `${WORKING_PATH}`。 | 换成 JUICE 专用目录名，确认上传根目录、运行 cwd 和 `${WORKING_PATH}` 的对应关系。 |
| `docker_image` | 字符串；完整镜像见下文 | 任务容器镜像，决定远端 Python、CUDA、PyTorch、通信库等运行环境。不会因为本地有 `conda juice` 就自动采用该环境。 | 先验证镜像中的依赖和硬件兼容性，再决定沿用或重建。 |
| `input_bucket` | 字符串；`robot_lab,robot_lab2` | 按模板意图声明输入 bucket；注意当前是逗号分隔字符串，不是 JSON 数组。`cmd` 假定 bucket 可在 `/horizon-bucket/<名称>` 访问；是否只读、如何挂载需确认。 | 按最终数据与模型所在 bucket 保留所需项；本地模型路径都在 `robot_lab`，数据是否需要 `robot_lab2` 尚未确定。 |
| `output_bucket` | 字符串；`robot_lab,robot_lab2` | 按模板意图声明输出相关 bucket，但不能据此确定写权限、自动回传、归档目标或保留策略。**不会设置 `TrainConfig.output_dir`。** | 确认输出持久化机制和目标路径，另在 YAML/`--set` 指定训练输出目录。 |
| `num_workers` | 整数；`8` | 按现有提交说明表示训练 worker/节点数，通常按机器数使用；精确调度单位待提交器确认。不是 DataLoader 进程数。 | 先单节点验证再扩容；不要直接照搬 8 节点规模。 |
| `gpu_per_worker` | 整数；`8` | 按模板表示每个 worker 申请 8 张 GPU。申请数量与实际启动进程数是两件事，需检查 launcher。 | 与节点数、每节点 rank 数和训练 batch 一起调整。 |
| `wall_time` | 整数；`14400` | 任务墙钟时间上限；**仓库无法确认单位**。若单位是秒，为 4 小时；若单位是分钟，为 10 天。不能直接认定是 4 小时。 | 查平台单位、队列最大时长、计时起点和超时终止行为，再按实测训练耗时设置。 |
| `cmd` | 字符串数组；5 条命令 | 模板意图是在训练前执行 shell 初始化，详见第 3 节。是否逐条执行、共享 shell、失败即退出、每节点执行都待确认。 | 替换数据路径，移除旧项目依赖，补充 JUICE 导入路径和本地模型环境变量。 |
| `python_launcher` | 字符串；`accelerate` | 启动器选择，可能被提交器转换成 `accelerate launch ...` 等实际命令；不是训练目标配置。 | JUICE 原生使用 PyTorch DDP，代码示例使用 `torchrun`；**先确认平台支持才改**。正确配置的 `accelerate` 也可作为启动器。 |
| `python_executable` | 字符串；旧 `train.py` 命令，见第 4 节 | 虽然字段名含 executable，当前内容实际是“脚本路径 + 参数”，不是 Python 解释器路径。如何拼接进 launcher 命令由提交器决定。 | 改成 `scripts/train/train.py --config configs/base/base_vl.yaml ...`，删除不被 JUICE 接受的旧参数。 |
| `to_upload` | 字符串数组；4 个旧项目路径 | 指定需要上传的代码/文件。路径相对哪里解析、是否保留父目录、是否自动附带其他文件均待确认。 | 替换为 JUICE 所需目录和打包元数据，确保远端保留 `juice/`、`scripts/`、`configs/` 层级。 |
| `job_password` | 字符串；仓库模板已移除 | 已核对本地 SDK：可省略，但会采用默认密码；该值写入任务配置及提交快照。不是训练超参数。 | 正式提交应在被 Git 忽略的 `outputs/` 快照或 `training_submit/*.local.json` 中设置独立密码；不要依赖默认值，也不要假定 JSON 支持环境变量替换。 |
| `queue_name` | 字符串；`project-5090-robot-lab-bcloud-bj` | 调度队列选择。名称不能证明实际 GPU 型号、显存、地域或节点间网络配置。 | 确认队列权限、实际 GPU/显存、CPU/内存配额、多机支持及资源可用性。 |
| `project_id` | 字符串；`horizon-labs` | 按名称表示任务所属项目/租户，可能参与权限、资源额度和计费归属，实际规则由平台确定。 | 使用有权限的项目标识，不要把它与 `job_name` 或代码目录混淆。 |

### 镜像字段补充

当前完整值：

```text
docker.hobot.cc/imagesys/robotlab-mani:ubuntu2204-gcc11.4-cu128-nccl2277-torch280-erdma
```

tag 的命名看起来指向 Ubuntu 22.04、GCC 11.4、CUDA 12.8、NCCL 2.27.7、PyTorch 2.8.0 和 eRDMA，但这只是名称信息，**本次未拉取或运行镜像验证**。本地 `juice` 环境的加载成功不能证明该镜像也能运行；还需核对 GPU 驱动、通信设备和依赖版本。

## 3. `cmd` 的 5 条命令逐条说明

### `cmd[0]`：文件描述符上限

```bash
ulimit -n 65536
```

- 意图：将当前 shell 的打开文件数上限设为 65536，便于训练与数据读取。
- 需确认容器 hard limit 是否允许；命令失败时提交器是否停止。
- 只有训练进程继承该 shell 的限制才会生效。若平台为每条命令启动独立 shell，不能假定设置会保留。

### `cmd[1]`：数据目录软链接

```bash
ln -s /horizon-bucket/robot_lab2/datasets/all_data ${WORKING_PATH}/data
```

- 在工作目录下建立 `data` 入口，指向 bucket 中的旧数据目录；**软链接不复制、不转换数据**。
- 当前 JUICE Base YAML 引用 `data/manifests/base_vl_train.txt`；若训练 cwd 为 `${WORKING_PATH}`，则链接目标必须具有对应的 `manifests/` 与 shard 文件布局。
- 不能仅因为目录名是 `all_data` 就认定其中数据适合图文训练；需要检查样本配对、caption 内容和 WebDataset 格式。
- 相对 manifest 文件名从训练 cwd 解析；manifest 内的相对 shard 路径则从 **manifest 所在目录**解析。
- 现有命令不是可靠的幂等初始化：目标已存在时可能失败或产生非预期嵌套链接；源路径不存在也可能建立悬空链接。后续脚本应先检查目标和源，不盲目删除已有 `data`。

### `cmd[2]`：旧机器人的 URDF 目录

```bash
ln -s /horizon-bucket/robot_lab/users/xuewu.lin/urdf ${WORKING_PATH}/urdf
```

这是旧项目的机器人描述资源目录。当前 Base 的图文训练路径未使用 URDF，应移除，不再依赖他人的机器人资源。

### `cmd[3]`：旧 checkpoint 目录

```bash
ln -s /horizon-bucket/robot_lab/users/xuewu.lin/ckpt ${WORKING_PATH}/ckpt
```

只是创建名为 `ckpt` 的链接，**不会让 JUICE 自动加载权重，也不会自动改变保存位置**。加载由 `init_from` / `--resume` 决定，保存由 `output_dir` / `run_name` 决定。当前从零训练不需要这条旧链接。

### `cmd[4]`：旧项目的 Python 搜索路径

```bash
export PYTHONPATH=${WORKING_PATH}/robo_orchard_lab:$PYTHONPATH
```

这条命令针对旧 RoboOrchard 项目。JUICE 应让仓库根目录可导入，例如：

```bash
export PYTHONPATH="${WORKING_PATH}:${PYTHONPATH:-}"
```

后续还需在启动前导出第 6 节的模型路径。`export` 能否影响训练进程同样取决于提交器的 shell 执行方式。应检查平台生成的最终启动脚本，而不是仅看 JSON。

## 4. 启动入口、上传内容与输出目录

### 4.1 拆开旧 `python_executable`

```text
train.py --workspace /job_data --logging_dir /job_tboard --config configs/config_holobrain_common.py
```

| 部分 | 旧模板意图 | 当前 JUICE 对应方式 |
|---|---|---|
| `train.py` | 上传后的旧 HoloBrain 入口 | 仓库根目录没有该入口；使用 `scripts/train/train.py`，或本地 `python -m scripts.train.train`。 |
| `--workspace /job_data` | 向旧脚本传工作/输出目录 | JUICE 不接受 `--workspace`；使用 `--set output_dir=/job_data/outputs/train`，前提是该目录可写且持久化机制已确认。 |
| `--logging_dir /job_tboard` | 向旧脚本传日志目录 | JUICE 不接受 `--logging_dir`；当前写 stdout 与 `log.jsonl`，没有 TensorBoard writer。 |
| `--config configs/config_holobrain_common.py` | 旧 Python 配置文件 | JUICE 用 `TrainConfig.from_yaml` 读取 YAML；当前候选为 `configs/base/base_vl.yaml`。 |

JUICE 入口仅定义以下四项：

| CLI 参数 | 当前实现 |
|---|---|
| `--config` | 必填，加载 YAML。配置只允许 `TrainConfig` 已定义的键，未知键报错。 |
| `--set KEY=VALUE ...` | 按 YAML 语法解析值并覆盖训练配置；与集群 JSON 字段无关。当前实现忽略值为 `None` 的覆盖项，因此不要依靠 `--set init_from=null` 清除已有初始化路径，应直接在 YAML 中清除。 |
| `--resume PATH` | 从训练 checkpoint 恢复 model、两套 EMA、optimizer 和 step；不是从零训练，也不保证精确重放数据顺序。 |
| `--max-steps N` | 限制本次最多执行 N 个优化器 step，同时不超过 `num_steps`；正常到达最后一步会保存 checkpoint。不是仅检查配置的 dry-run。 |

候选 `python_executable` 内容如下，**不是已验证的集群提交方案**：

```text
scripts/train/train.py --config configs/base/base_vl.yaml --set output_dir=/job_data/outputs/train
```

### 4.2 `to_upload` 当前 4 项

| 当前路径 | 旧用途 / 适配意见 |
|---|---|
| `robo_orchard_lab` | 旧项目 Python 包；替换为 JUICE 代码目录。 |
| `projects/holobrain_internal/common/configs` | 旧 HoloBrain 配置；替换为本仓库 `configs`。 |
| `projects/holobrain_internal/common/train.py` | 旧训练入口；替换为本仓库 `scripts` 中的训练入口及其包结构。 |
| `projects/holobrain_internal/common/holobrain_utils.py` | 旧训练辅助函数；JUICE Base 不使用。 |

这些旧路径在当前仓库不存在；提交阶段就可能失败。建议后续上传至少包含：

```text
juice/
scripts/
configs/
pyproject.toml
README.md
```

`README.md` 被 `pyproject.toml` 的 `readme` 字段引用，若在容器中安装包，不应漏传。相对目录必须保留，不能把所有文件扁平化到同一目录。模型权重和数据通过 bucket 访问，不默认随代码上传；若后续添加启动 shell，也需加入上传列表。

若镜像没有安装 JUICE 及训练依赖，可考虑以下初始化命令：

```bash
python -m pip install -e "${WORKING_PATH}[train]"
```

这是待适配方案，不要求每个 GPU 进程都重复安装；需确认安装阶段、可用网络和依赖来源。`[train]` 提供 Base 所需的 `webdataset`。`pyproject.toml` 限制 `transformers>=4.46,<5.14`，不要无约束安装最新版。

注意：`readme-base.md` 旧示例里的 `pip install -e '${WORKING_PATH}[train]'` 使用单引号，常规 shell 中不会展开 `${WORKING_PATH}`；不要原样照抄。上面的双引号写法才会展开变量。

### 4.3 launcher 与多机环境

训练器检查是否存在 `RANK`，再通过 `dist.init_process_group("nccl")` 初始化 DDP，并按 `LOCAL_RANK` 选择 GPU。需由 launcher 正确提供进程拓扑和 rendezvous 环境，包括 `RANK`、`WORLD_SIZE`、`LOCAL_RANK`、`MASTER_ADDR`、`MASTER_PORT`。

- JSON 申请 8 × 8 GPU，**不等于**已经正确启动 64 个协作的训练进程。
- `torchrun` 需正确设置节点数、每节点进程数、node rank 和 rendezvous；平台是否自动生成这些参数待确认。
- 若保留 `accelerate`，应使用与当前原生 DDP 代码兼容的普通多 GPU 启动方式，不假定该入口已经集成 `Accelerator`、DeepSpeed 或 FSDP。
- 如果多节点进程都没有 `RANK`，代码可能把它们各自当单进程训练，无法构成一个分布式任务。

### 4.4 输出与持久化不是一回事

当前训练器仅由 rank 0 写配置、日志和 checkpoint：

```text
<output_dir>/<run_name>/
├── config.json
├── log.jsonl
└── checkpoints/
    └── checkpoint_000001.pt
```

`job_name`、`workspace_folder`、`output_bucket` 均不直接参与这条路径。`/job_data`、`/job_tboard` 在旧模板中只是传给旧脚本的路径；**仓库没有证明它们会自动同步到 bucket**。正式训练前需实测任务结束后输出是否仍可访问。

## 5. 与当前 Vision-Language Base 的对应关系

### 5.1 “从零训练”的范围

当前双模态训练链路已经存在：

```text
图片 + 文本 WebDataset
    → 冻结 SigLIP2 图像 encoder / 冻结 Flan-T5-Small 文本 encoder
    → 连续图像、文本特征
    → 随机初始化的 JUICE MM-RiT 主干
    → joint_flow_loss
```

- `action_dim == 0` 选择双模态；当前 `configs/base/base_vl.yaml` 未写该键，采用默认值 0。
- `init_from` 未设置、启动时不带 `--resume`，训练器调用 `model.init_weights()` 初始化主干。
- “从零”指 **JUICE 主干从零初始化**，不是把 SigLIP2/T5 编码器一起随机初始化或端到端训练。
- 当前训练目标是预训练表示空间中的联合 flow matching，不是单独的图文对比损失，也不是自回归语言建模。
- 训练循环不加载图像 decoder 或文本解码 head；从零训练不依赖完整的预训练 `JUICE-2B-SigLIP2` 权重。

### 5.2 后续修改 JSON 时必须联动的训练参数

这些是 YAML / `TrainConfig` 参数，**不属于提交 JSON 的 15 个字段**：

| 参数 | 当前 Base 配置 / 默认值 | 后续注意点 |
|---|---|---|
| `run_name` | `base_vl` | 控制输出子目录；调试和正式训练建议使用不同名称，避免混用历史日志/checkpoint。 |
| `image_space` | `siglip2` | 决定图像 encoder 和特征维度；当前使用本地 SigLIP2 路径。 |
| `action_dim` | 默认 `0` | 保持 0；设为正数会切换到 VLA 模型、数据和损失分支，不是简单多一个无用字段。 |
| `init_from` | 默认 `None` | 从零训练保持为空，并且不传 `--resume`。 |
| `train_manifests` | `[data/manifests/base_vl_train.txt]` | 最终填写图文 WebDataset 的 shard 清单，不是 VLA `.pt` 清单。 |
| `train_manifest_counts` | `[1000000]` | **现为占位值**；应填每个 manifest 覆盖的真实样本数，不是 shard 数。用于估算各 shard 的样本权重并平衡分配，非严格 epoch 截止条件。 |
| `task_mixture` | `[0.556, 0.222, 0.222]` | 顺序为 `[joint, t2i, i2t]`：图文联合生成、文本条件图像生成、图像条件文本生成。若只想训练联合生成，可明确使用 `[1.0, 0.0, 0.0]`，不必改模型。 |
| `qa_rows_force_i2t` | `true` | 带合法 QA 答案位置标记的样本会被强制分配到 i2t；纯 caption 数据不触发该规则。 |
| `num_workers` | `8` | 每个 GPU 训练进程的 DataLoader worker 数；与提交 JSON 中的同名字段无关。 |
| `micro_batch_size` | `8` | 每 GPU、每次前后向的样本数，直接影响显存。 |
| `grad_accum_steps` | `8` | 每次优化器更新累积的 micro-batch 次数。 |
| `batch_size` | `4096` | 全局有效 batch，必须满足第 5.3 节等式。 |
| `num_steps` | `60000` | 优化器更新步数，不是 epoch 数或 micro-batch 数。 |
| `compile_model` | `true` | 调用 `torch.compile`；首次排障可设 `false`，减少编译环节干扰。 |
| `output_dir` | `outputs/train` | 相对训练 cwd；正式任务应指定确认可持久化的路径。 |
| `log_every` | `50` | 正常每 50 步记日志；最后一步也会记录。 |
| `ckpt_every` / `ckpt_milestones` / `save_keep` | `10000` / 每万步直到 60000 / `3` | 保存周期、永久保留里程碑和滚动保留数。里程碑不受 `save_keep=3` 限制，正常最后一步也会保存；需估算磁盘占用。 |

`task_mixture` 在每个 **micro-batch 内**按整数配额分配，不是每个样本独立抽样。当前比例配合 `micro_batch_size=1` 时，普通 caption 行只分到 joint；梯度累积不会改变这个分配规则。小 batch 可用于验证训练链路，但不能据此声称已经覆盖 t2i/i2t 两种条件任务。

### 5.3 节点数、batch 与数据分片的联动

在“每张 GPU 启动一个训练进程”的前提下：

```text
world_size = 提交 num_workers × gpu_per_worker
batch_size = micro_batch_size × grad_accum_steps × world_size
```

当前模板与 Base YAML 的数值正好对应：

```text
8 节点 × 8 GPU = 64 个训练进程
8 micro × 8 accum × 64 = 4096 全局 batch
```

改变 GPU 数但不修改 YAML 会触发 batch 不匹配异常。举例，保持全局 batch 4096 和 micro 8，改成单机 8 卡时 accum 应为 64；但 smoke test 不需要保留这么大的全局 batch，可同时降低 batch。

数据 loader 另有一个容易忽略的硬约束：

```text
数据分配槽位数 = world_size × max(TrainConfig.num_workers, 1)
可用非空 shard 数至少要覆盖所有槽位
```

当前 64 卡、每卡 8 个 DataLoader worker，需要至少 **512 个非空 `.tar` shard** 才能让每个槽位都有数据，且建议各 shard 样本量接近。否则会报 `shards < ... (rank, worker) slots`，或分配到空 shard 后报无样本错误。若小规模验证数据只有少量 shard，应减少 GPU/worker 数；将 DataLoader `num_workers` 设为 0 时，每个 rank 仍需一个数据槽位。

64 卡 × 8 还意味着总共 512 个 DataLoader 子进程，CPU、内存和存储吞吐也要匹配，不能只看 GPU 数。

### 5.4 数据尚未确定时先约定的接口

Base 先采用成对图文样本，最简单的 shard 内容为：

```text
sample_000001.jpg
sample_000001.txt
sample_000002.jpg
sample_000002.txt
```

图片支持 `jpg/jpeg/png/webp/bmp`；同 key 的 `.txt` 放 caption。普通 caption 不需要 QA sidecar。manifest 每行一个 `.tar` 路径，路径在所有训练节点上都必须可访问。

仓库已有 `scripts/data/pack_base_vl.py`，可作为后续 JSONL 或图片/同名文本目录的打包入口。数据选定后再确定清洗、划分、shard 数和真实样本数；当前不要沿用 `all_data` 路径或占位计数直接启动大任务。

## 6. 本地 `juice` 环境与模型路径

2026-10-26 在本机核对到 `juice` conda 环境存在；通过包元数据读取到 Python 3.11.17、torch 2.5.1、torchvision 0.20.1、transformers 5.13.1、webdataset 0.2.111。`setting.md` 另外记录 torch 的 CUDA build 为 `2.5.1+cu124`；本次没有重新加载大型模型或验证 GPU 训练。

| 资源 | `setting.md` 中的本地路径 | 当前用途 |
|---|---|---|
| Flan-T5-Small | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small` | Base 训练必需，冻结的文本 encoder 和 tokenizer。 |
| SigLIP2 encoder | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224` | Base 训练必需，冻结的图像 encoder。 |
| SigLIP2 decoder | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2_decoder` | 用于图像特征解码/生成结果查看；**当前 Base 训练循环不加载它**。 |
| JUICE-2B-SigLIP2 | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/JUICE-2B-SigLIP2` | `setting.md` 记录完整主干权重不齐；从零训练不需要它，后续加载/推理前另行检查。 |

本地训练前设置：

```bash
conda activate juice
export JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small
export JUICE_SIGLIP2_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224
```

需要解码图像时再设置：

```bash
export JUICE_SIGLIP2_DECODER_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2_decoder
```

这些变量由 `juice/representations.py` 读取；有效本地目录走 `local_files_only=True` 的加载分支，未设置则走默认 Hub 路径。集群训练需让每个节点都看到同样的目录和环境变量；本地 `conda activate juice` 不会自动复制环境到容器。

对 `setting.md` 的一处范围澄清：它把 decoder 列入“Base 训练”准备资源，但按当前 `trainer.py`，**仅计算 Base 训练损失时只需要两个 encoder，不需要 decoder**。后续训练与可视化验证应分开列依赖。

## 7. 后续验证顺序与尚未完成的工作

1. **先确认平台协议**：找到提交脚本/SDK，核实第 2 节所有平台待确认字段，查看其生成的最终 shell 和分布式命令。
2. **确定数据**：准备小规模但有效的图文 WebDataset，填写真实 manifest 和样本数，检查所有路径、分片数和样本配对。
3. **先跑小规模训练**：使用已有 `juice` 环境和本地 encoder，验证一次前向、反向、日志及 checkpoint 保存，再验证 `--resume`。尚未准备数据时不要直接运行下面示例。
4. **再迁移集群**：确认代码上传布局、镜像依赖、bucket 可见性、进程通信与输出持久化，先单节点，再扩大节点规模。
5. **最后调规模**：根据显存和吞吐调整 micro-batch、累积、DataLoader workers、编译、保存频率和 `wall_time`，而非直接沿用 64 卡模板。

数据就绪后的单 GPU 链路验证示例，在仓库根目录、模型环境变量已设置的前提下执行：

```bash
python -m scripts.train.train \
    --config configs/base/base_vl.yaml \
    --max-steps 1 \
    --set run_name=base_vl_smoke \
          batch_size=1 micro_batch_size=1 grad_accum_steps=1 \
          num_workers=0 compile_model=false log_every=1
```

此示例不改变 YAML 中的数据路径和计数，必须先把它们改为实际值；也不是“很小的模型测试”。当前 `build_model` 使用默认约 2B 级 MM-RiT 架构，DDP 不分片参数/优化器，训练还保留两套完整 EMA 和冻结 encoder。**不能保证单卡可容纳**；减小 micro-batch 也不消除这些常驻开销。`TrainConfig` 没有直接暴露 `hidden_size` / `depth` 覆盖项，不能只靠 `--set` 把主干缩小。

`--max-steps 1` 在正常结束时也会保存含主干、两套 EMA 和 optimizer 的完整 checkpoint，应准备足够磁盘空间。此命令仅是链路检查，不代表正式 batch 配方或完整任务覆盖。

### 本次实际验证记录

```bash
conda run --no-capture-output -n juice python -m unittest tests.test_train tests.test_data_packing
```

- 结果：**26 项测试通过**，覆盖已有训练逻辑与数据打包相关单测；不等价于完成真实 GPU 训练或专门验证 `pack_base_vl.py` 的全部行为。
- 加载 `configs/base/base_vl.yaml` 成功，确认 `action_dim=0`、`init_from=None`；按 64 个训练进程计算，batch 等式成立，DataLoader 槽位数为 512。
- 本机检查时 `data/manifests/base_vl_train.txt` **不存在**，因此当前配置仍不能直接启动数据训练。

**当前状态**：完成代码与配置静态核对、环境包版本检查和上述单测；尚未确定训练数据，未执行 GPU smoke test，未验证远端镜像或提交器，未提交集群训练。

## 8. 代码定位索引

以下行号以本次核对版本为准，后续代码修改可能使其偏移：

| 文件位置 | 可核对的信息 |
|---|---|
| `training_submit/submit_cfg.json:1` | 当前旧模板的所有字段和值。 |
| `scripts/train/train.py:25` | CLI 参数定义与 `--set` 解析。 |
| `juice/train/config.py:18` | `TrainConfig` 字段、默认值；`action_dim` 默认 0。 |
| `juice/train/config.py:134` | YAML 加载、覆盖和未知键检查。 |
| `juice/train/trainer.py:47` | `build_model` 传入的模型架构参数。 |
| `juice/train/trainer.py:134` | 分布式初始化、GPU 选择、batch 校验、输出路径及模型初始化分支。 |
| `juice/train/trainer.py:195` | DDP、编译、优化器、双模态/VLA loader 分支。 |
| `juice/train/trainer.py:252` | 日志、最后一步保存、里程碑与滚动 checkpoint 保留逻辑。 |
| `juice/train/data.py:33` | manifest 路径解析与样本数权重。 |
| `juice/train/data.py:213` | rank/worker 槽位和 shard 分配约束。 |
| `juice/train/loss.py:58` | joint/t2i/i2t 的 micro-batch 整数配额分配。 |
| `juice/representations.py:114` | 图像 encoder 与本地模型路径加载分支。 |
| `juice/representations.py:205` | tokenizer、T5 encoder 与本地模型路径加载分支。 |
| `juice/model.py:43` | 默认 MM-RiT 架构，不是小模型 smoke-test 专用架构。 |
| `configs/base/base_vl.yaml:1` | 当前双模态 Base 配方及仍需替换的数据占位值。 |
| `pyproject.toml:5` | 包元数据、README 依赖、基础依赖与 `[train]` 可选依赖。 |
| `setting.md:1` | 本地模型路径和之前的加载验证记录。 |
