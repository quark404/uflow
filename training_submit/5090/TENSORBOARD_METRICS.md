# 5090 混合训练 TensorBoard 指标

V0 流式图文开启验证时，使用 `validation/image_text/loss`、`validation/image_text/loss_V`、`validation/image_text/loss_L` 和各实际出现的 `validation/image_text/loss_task_*`；它们包括 VQA 与 caption，不等同于下方旧版的 `validation/vqa/loss`。轨迹标签保持不变。

当前入口是 `v0_cluster_smoke.py`，基础配置为 `configs/v0_local_4gpu_smoke.yaml`。下方 `validation/vqa/*` 是旧五源训练的兼容标签，不代表当前全量图文只有 VQA。

## 查看前先了解

- 当前正式 `--optimized` 配方 micro=4、accum=8，global batch=GPU数×4×8；全量 VQA+caption 与轨迹混合，每步记录。每点是**该 optimizer step** 的数据，不是滑动均值。
- 正式训练每 1000 步固定留出验证、每 5000 步保存；500 步短测在 250/500 步验证并保存。留出 1000 条图文样本、100 个轨迹 episode；五任务配置对应 500 个轨迹任务样本。实际配置见当次 `run/config`，曲线连线不是中间 step 实测。
- 另有 `run/config` 文本。标签数量由任务配置及实际记录决定；未到验证时不会出现验证标签，V0增加caption后不能沿用旧版固定标签总数。
- 标量写在 `/job_tboard/<run_name>/`；任务文件浏览页面的 `output/` 旁可找到 `tboardlog/<run_name>/`。验收必须查询平台 TensorBoard 的 `/data/plugin/scalars/tags` 和实际曲线，不能只回读下载的事件。
- 标签精简只影响新运行，历史 TensorBoard 事件保留原标签，不会自动更新。
- 已修复同一秒内重建writer的事件文件排序问题：新writer启动时等待至已有事件文件时间戳的下一秒，通常不超过1秒，不增加训练单步开销、不重写历史日志。恢复保留checkpoint步并隐藏之后的废弃步骤；事件时间戳明显超前则报系统时钟错误，避免无限等待。CPU回归覆盖计数9→10边界，完整集群恢复仍需验收。
- loss 是 flow-matching 的误差或其加权结果，通常越低越好，但不等同于 VQA 答案准确率、机器人执行成功率或官方测试集成绩。训练和验证的归一化口径不同，绝对值不要直接当作一一对应。

## 显示故障检查（2026-11-09）

- **平台读权限问题**：成功任务 `bcloud-bj-zone1-525c57239fac` 的平台标量接口返回四条 reference 曲线，而 `aidc01-75c57e063375` 同接口返回 `{}`。两者 `/job_tboard` 均映射平台服务读取的存储位置；区别是 V0 的 `run` 与 `submit` 共用入口，继承了保护提交凭据的 `umask 077`，事件目录/文件成为 `700/600`。成功任务的独立训练入口没有这个设置。现在仅训练运行时改为 `022`，目录/事件为 `755/644`；提交端仍为 `077`，不改历史事件、不改 loss/采样/权重逻辑。启动记录输出实际权限；新任务还需通过平台标量接口验证。
- **启动空白已复现并修复**：旧 writer 首步前只写 `run/config` 文本；V0 新入口也没有调用旧入口的启动检查。现在主节点在 bucket 校验/数据准备之前写入并读回启动标量，再关闭 writer，避免后台写线程跨数据 worker 的 fork。训练 writer 打开时也立即写入并 flush `startup/writer_ready`；没有伪造 step=0 的训练 loss。
- **恢复显示修复补齐**：此前仅测旧 `EventAccumulator`，漏掉了网页后端首次 `SessionLog.START` 不执行清理的情况。现在新日志包含初始 START，恢复时补充 START，兼容缺少初始标记的历史日志。保留 checkpoint 步，隐藏其后的废弃点；不修改/删除任何历史事件文件。同秒文件排序保护仍保留。
- **真实事件核验**：任务 `aidc01-7bc8f4d2baf7` 的 FP32/BF16 两组各 58 个标量标签、500 个 `train/loss` 点，验证点均为 250/500；训练 loss 与 JSONL 逐点一致。下载的真实事件通过 TensorBoard 2.21 普通/快速两种 HTTP 后端的曲线读取。
- **回归范围**：现用训练镜像 CPU 测试覆盖启动检查、实时 HTTP 曲线、恢复清理、同秒排序、训练/验证 JSONL 对齐和 checkpoint 保存；不需要修改镜像。
- **平台页面边界**：任务文件浏览根目录下选择 `tboardlog/<run_name>/`，不是 `output/`；对应容器路径 `/job_tboard/<run_name>/`。BF16 顺序对照使用 `_fp32` / `_bf16` 两个 run。平台页面的实际 logdir、权限和浏览器渲染尚未直接验收；事件检查通过不等于页面已验证。
- 自行启动服务可用 `tensorboard --logdir /job_tboard --samples_per_plugin scalars=100000`。TensorBoard 2.21 中这里设为 `scalars=0` 会返回空曲线，不等于 Python `EventAccumulator` 的无限保留选项；默认展示抽样也不代表事件文件丢点。
- 本次不重启已有任务、不改冻结提交；修复随下次提交生效。

## 两卡集群验收

`v0_cluster_smoke.py submit --tensorboard-2gpu --directory <新目录> --apsw-wheel <已校验wheel>`
默认提交到 `project-5090-horizon-labs-aidc`；添加 `--tensorboard-queue project-5090-robot-lab-debug-bcloud-bj` 可提交相同配方到 debug 队列。两卡 micro=4、accum=2、global batch=16，
DDP BF16 压缩和 compile 开启，全量 V0 VQA+caption+ABC-130K 不变。
按用户要求，本次不遵循 batch4096；跑 500 个 optimizer step，在 250/500 步验证并保存 checkpoint，每步记录标量。
提交前 unset 全部大小写代理变量。验收启动事件、训练/验证曲线和 checkpoint，
不能仅凭 event 文件存在判断平台页面可用。提交成功并落盘回执后自动删除重复上传 tar；
失败提交保留诊断材料。完成后仅清理本次临时下载和临时服务；
保留提交快照、回执、简要结论及全部 checkpoint。

2026-11-09 实测 `aidc01-75c57e063375`：Succeeded、6 步无 OOM，
两份事件共 60 个标量标签，训练点 1–6、验证点 3/6 与 JSONL 一致；
下载的集群事件在普通/快速两种 TensorBoard HTTP 后端均返回完整曲线。
第 6 步 checkpoint 保存成功（19,975,668,397 字节，未下载权重），两次验证使用同一留出 fingerprint。
但平台真实标量接口返回空：此前本地 HTTP 回放通过不能代表平台服务可读。历史记录：
`.output/cluster_submit/tensorboard_2gpu_batch4096_20261109/verification.json`。
清理约 9.3 MB 重复上传包、临时下载及调试日志；保留源码快照和 checkpoint。

## 验证指标

这些用于查看固定留出样本上的表现。`V`、`L`、`A` 分别表示视觉、语言、动作，模态曲线名没有 VQA 或 trajectory 前缀。

| 标签 | 含义 | 主要用途 |
|---|---|---|
| `validation/loss` | VQA 和轨迹域 loss 按当前域比例各 50% 合成。 | 看整体验证趋势。 |
| `validation/vqa/loss` | VQA 验证域 loss；当前只有语言目标，使用语言权重 0.25。 | 看 VQA 验证趋势。 |
| `validation/trajectory/loss` | 轨迹验证域 V、L、A 目标误差按权重 1、0.25、1 合成；当前轨迹任务无语言目标。 | 看轨迹整体验证趋势。 |
| `validation/loss_V` | 轨迹的视觉目标误差，未乘视觉权重。 | 看视觉预测。 |
| `validation/loss_L` | VQA 的语言目标误差，未乘语言权重。 | 看答案语言预测。 |
| `validation/loss_A` | 轨迹的动作目标误差，未乘动作权重；padded 模式下包含有效动作 token 的真实维度和填充维度。 | 看总体动作预测。 |
| `validation/trajectory/loss_A_native` | 只统计轨迹有效动作的真实维度误差，未乘动作权重。 | 区分真实动作与 padding 的影响。 |
| `validation/trajectory/loss_task_action_policy` | `action_policy` 任务的加权目标 loss；目标为动作 A。 | 单独看动作策略。 |
| `validation/trajectory/loss_task_goal_prediction` | `goal_prediction` 任务的加权目标 loss；目标为视觉 V。 | 看目标视觉预测。 |
| `validation/trajectory/loss_task_world_model` | `world_model` 任务的加权目标 loss；以动作等为条件，预测视觉 V。 | 看世界模型视觉预测。 |
| `validation/trajectory/loss_task_joint_va` | `joint_va` 任务视觉 V 与动作 A 的加权目标 loss 之和。 | 看联合预测。 |
| `validation/trajectory/loss_task_world_model_no_language` | `VA→V`任务的视觉目标 loss；当前视觉和动作作条件，不输入语言。 | 与带语言的世界模型任务分别观察。 |
| `validation/seconds` | 本次完整验证耗时，单位秒。 | 看验证开销。 |

验证的 `loss_V` 从轨迹 `loss_target_V` 取值，`loss_L` 从 VQA `loss_target_L` 取值，`loss_A` 从轨迹 `loss_target_A` 取值；它们不把另一域没有对应目标的零值混进来。完整验证明细仍保存在运行目录 `validation.jsonl`，包括任务×模态、目标数量、采样时间和动作 padding 等诊断。

## 训练 loss

训练 loss 用于看优化过程；每点只反映当前记录步的所有累积 microbatch 和分布式汇总，并非全训练集评价。当前模态权重为 V=1、L=0.25、A=1。

### 汇总及模态：8 个

| 标签 | 含义 | 主要用途 |
|---|---|---|
| `train/loss` | 当前步按域比例、目标归一化和模态权重得到的训练总 loss。 | 看优化总体趋势。 |
| `train/loss_vqa` | 当前步 VQA 域条件 loss；已使用模态权重。 | 看 VQA 训练趋势。 |
| `train/loss_trajectory` | 当前步轨迹域条件 loss；已使用模态权重。 | 看轨迹训练趋势。 |
| `train/loss_V` | 视觉目标在当前混合训练 loss 中、乘模态权重之前的归一化贡献。 | 看视觉对训练 loss 的贡献。 |
| `train/loss_L` | 语言目标在当前混合训练 loss 中、乘模态权重之前的归一化贡献。 | 看语言对训练 loss 的贡献。 |
| `train/loss_A` | 动作目标在当前混合训练 loss 中、乘模态权重之前的归一化贡献。 | 看动作对训练 loss 的贡献。 |
| `train/loss_A_native` | 当前步有效动作真实维度的平均误差，未加权。 | 看真实动作维度的训练误差。 |
| `train/loss_A_padding` | 当前步有效动作填充维度的平均误差，未加权。 | 检查 padding 是否影响总体动作 loss。 |

### 目标误差：3 个

这三项是当前步对应模态的**有效目标平均误差**，不乘模态权重；与上面的 `train/loss_V`、`train/loss_L`、`train/loss_A` 归一化口径不同，不应混作同一指标。

| 标签 | 含义 |
|---|---|
| `train/loss_target_V` | 当前步视觉目标的平均误差。 |
| `train/loss_target_L` | 当前步语言目标的平均误差。 |
| `train/loss_target_A` | 当前步动作目标的平均误差；包含 padded 动作维度。 |

### 按任务汇总：5 个

各任务 loss 为该任务的 V、L、A 平均目标误差按模态权重加总；某任务当步未出现时可能为 0，不能理解为任务已经学会。

| 标签 | 含义 |
|---|---|
| `train/loss_task_action_policy` | 动作策略任务，目标 A。 |
| `train/loss_task_goal_prediction` | 目标视觉预测任务，目标 V。 |
| `train/loss_task_world_model` | 世界模型任务，目标 V。 |
| `train/loss_task_joint_va` | 视觉和动作联合预测任务，目标 V、A。 |
| `train/loss_task_world_model_no_language` | 不输入语言的VA→V任务，目标V。 |

### 联合任务模态细分：2 个

联合任务的两个分量都是未加权的有效目标误差；当前步没有该任务时为 0，不代表模型已学会。

| 标签 | 含义 |
|---|---|
| `train/loss_task_joint_va_V` | 联合任务的视觉目标误差。 |
| `train/loss_task_joint_va_A` | 联合任务的动作目标误差。 |

重复加权项和单模态任务细分不再写入 TensorBoard；完整训练记录仍写入 `log.jsonl`，不影响损失计算。

## 数据与采样诊断：7 个

计数均指**当前记录的一个 optimizer step**，不是数据集总大小或整个训练过程的累计量。`active_*` 已按梯度累积和 world size 汇总。

| 标签 | 含义 | 主要用途 |
|---|---|---|
| `train/domain_vqa` | 当前步 microbatch 中 VQA 域的比例；当前正常为 0.5。 | 检查域混合。 |
| `train/active_V` | 当前步有监督的视觉目标 token 数。 | 检查视觉监督是否出现。 |
| `train/active_L` | 当前步有监督的语言目标 token 数。 | 检查语言监督是否出现。 |
| `train/active_A` | 当前步有监督的动作目标 token 数。 | 检查动作监督是否出现。 |
| `train/time_V` | 当前步视觉有效目标的平均 flow 采样时间。 | 排查采样分布，不是运行耗时。 |
| `train/time_L` | 当前步语言有效目标的平均 flow 采样时间。 | 同上。 |
| `train/time_A` | 当前步动作有效目标的平均 flow 采样时间。 | 同上。 |

任务和数据来源的样本数不再写入 TensorBoard，仍保留在 `log.jsonl`。
`train/domain_trajectory` 不再重复输出，其值等于 `1 - train/domain_vqa`。

## 优化与性能：9 个

| 标签 | 含义 | 主要用途 |
|---|---|---|
| `optim/lr` | 当前 optimizer step 学习率；当前配置从 1e-6 线性 warmup 5000 step 至 4e-4，之后保持不变。 | 检查学习率调度。 |
| `optim/grad_norm` | 梯度裁剪前的范数；当前默认裁剪阈值为 1.0。 | 观察梯度异常；高于阈值不自动等于故障。 |
| `performance/sec_per_step` | 本次启动后平均每步秒数，扣除已累计的验证耗时；仍包含训练循环内其他开销。恢复后从恢复点重新计算。 | 看长期平均速度。 |
| `performance/last_step_seconds` | 当前 step 耗时，分布式时取各 rank 最大值，单位秒。 | 看单步慢点。 |
| `performance/elapsed_seconds` | 本次启动以来的总秒数，包含初始化、数据准备与验证等。 | 看实际运行时间。 |
| `performance/validation_seconds` | 截至本次训练日志记录时，已完成验证的累计耗时，单位秒。 | 查看验证累计开销。 |
| `performance/samples_seen` | 本次启动或恢复后完成步数 × global batch；不是去重后的唯一数据数，也不是断点前后累计。 | 看样本曝光量。 |
| `memory/peak_allocated_gib` | 自训练开始重置统计后，所有 rank 中 PyTorch 已分配显存的历史峰值，单位 GiB。 | 观察实际张量分配峰值。 |
| `memory/peak_reserved_gib` | 同期所有 rank 中 PyTorch 缓存分配器保留显存的历史峰值，单位 GiB。 | 观察显存预留峰值和 OOM 风险。 |

`performance/samples_per_second` 不再重复输出，需要时可用 global batch 除以 `performance/last_step_seconds` 计算。

## 启动与文本：2 个标量 + 1 个文本

| 标签 | 类型 | 含义 |
|---|---|---|
| `startup/preflight_ready` | 标量 | 集群启动时 TensorBoard 事件写入和读回检查成功，值为 1；不表示训练已经开始或训练效果。 |
| `startup/writer_ready` | 标量 | 当前 writer 已创建并 flush，值为 1；新运行在 0 步，恢复时在 checkpoint 步，不是训练 loss。 |
| `run/config` | 文本 | 当次实际配置的 JSON 快照，不是曲线。 |

## 核对代码

- 标量标签映射和验证筛选：`juice/train/tensorboard.py`。
- 训练记录、日志时机、计时及显存：`juice/train/trainer.py`。
- 任务定义、目标误差与任务 loss：`juice/train/vla.py`。
- 域比例和来源计数：`juice/train/mixed_data.py`。
- 固定留出与验证 loss 汇总：`juice/train/validation.py`。
- 本文配置：`training_submit/5090/configs/mixed_1b_4gpu_20k.yaml`。
