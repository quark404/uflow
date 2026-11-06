# 历史训练数据版本台账

本页归档整理前的运行记录，保留原配置、任务 ID、证据路径与当时的状态描述，不代表当前任务状态。结论入口见 [训练数据选择](TRAINING_DATASETS.md)；正文中的“最近”“当前”“等待”均按原记录日期理解。

更新日期：**2026-11-01**。本表回答“哪次训练选择了哪些数据”，与 [库存规模](../README.md#数据概况汇报口径)、[来源路径登记](dataset_info.json) 分开维护。下列 D00–D04 是配方编号，不是模型版本号；状态以表内核对时间和运行证据为准。

**最近提交任务 `acloud-face352dc775`，使用 D04：基础四源 VQA＋单图具身 Robo2VLM＋ABC-130K 全 train；不含 Cambrian、RoboVQA、其他轨迹或 caption。** 2026-11-01 10:17（北京时间）核对为 Running，已打印连续训练计划，尚无 optimizer step 日志。24 卡、只读 bucket 输入、`/job_data/uflow` 输出，沿用镜像 `yaoting.huang-test:uflow-h20-20261030-1`。本次从零连续训练，目标 21,900 步、训练预算 24 小时，取消 100 步验收与 checkpoint 续训；不沿用上个失败任务的训练状态。

本地仅作短时开发；本次正式提交不另跑本地或集群 smoke。Robo2VLM 与未选用的视频数据 RoboVQA 是不同来源。任务已提交不等于已完成训练 step，运行状态以服务端日志为准。

## 2026-11-03数据接入验收

**bucket混训短测通过**：在本地1张H20上从bucket读取基础五源VQA、SAT、InfoVQA、单图Docmatix、COCO caption和BLIP3o-Short caption，10个来源各选256条，2.1B VL骨干、AdamW、micro4完成100步；累计曝光400条，图像和文本目标均有执行，未保存checkpoint。选入的是Docmatix和BLIP3o-Short各一个物理分片，此结果不是全量数据、轨迹联合、分布式吞吐或收敛验收；本轮实际选择和结果查 `processing_info.json` 的 `bucket_vqa_caption_smoke_20261103`，不改D04。

本轮独立验收JFS新数据，不修改D04、不提交新集群任务。SAT、InfoVQA、Docmatix、COCO caption、BLIP3o-Short、JourneyDB、BLIP3o-Long、PixelProse、Cambrian10M train QA共9套完成各自1,000条内存池、20步2.1B VL/fused AdamW短训。Caption采用图文pretrain目标，不作为QA别名；没有轨迹或动作目标，不是三模态联合训练性能验收。

大分片集按固定seed选择4个随机完整分片后抽取1k；SAT的micro1曝光20条，其余通过的micro4曝光80条，不声称GPU遍历全部1k或全量。VisualWebInstruct未达到1k数量，RoboPoint准备阶段超时，均保持未通过。Docmatix/COCO的初次资源OOM及换卡成功结果分别留证，不把资源冲突当作数据不兼容。

各次实际配置、来源分片清单、loss/梯度、进程回执与迁移清单统一由 `data/processing_info.json` 的 `dataset_1k_training_v1` 引用；未生成checkpoint或持久训练筛选索引。JUICE Stage 1基础池与尚缺的COCO QA train视图见 [JUICE_PRETRAIN.md](JUICE_PRETRAIN.md)，不把这些扩展候选自动加入原pretrain配方。

## 数据配方

“基础四源”按配置顺序固定为 VQAv2、GQA Balanced、TextVQA、A-OKVQA，登记名分别为 `bucket_vqav2_train`、`bucket_gqa_train`、`bucket_textvqa_train`、`bucket_aokvqa_train`。

| 编号 | 用途 | VQA / Caption 选择 | 轨迹选择 |
|---|---|---|---|
| D00 | 早期小主干流程 smoke | ALLaVA LAION Caption，内存采样 10,000 条；无 VQA | 无 |
| D01 | 2026-10-27 四卡 VQA debug | 基础四源，预算依次 65,536 / 131,072 / 16,384 / 8,192 QA，合计 221,184 | 无 |
| D02 | 2026-10-28 四卡混训 100 步性能验证 | 基础四源，每源 1,024 QA，实际加载共 4,096 | ABC 英文 WAM 有界 debug，只取一条固定轨迹，七任务；不是全量性能验收 |
| D03 | 2026-10-28 提交的 32 卡全量混训 | 基础四源 train 无采样上限，源标注共 1,438,414 QA，最终池以当次过滤结果为准 | ABC 英文 WAM 全 train 候选，106,165 条轨迹，七任务 |
| D04 | 全量混训，本地短测与 32 卡训练 | 基础四源＋`bucket_robo2vlm_train`，五源无限额，源标注共 2,116,448 QA；最终池以当次过滤结果为准 | 与 D03 相同，ABC 全 train、英文 WAM、七任务 |

`train_dataset_samples=0` 表示全候选读取并过滤，不是“选零条”，也不代表有限训练步数内已经看完全部数据。D03 的 ABC 全量构造共 **2,053,865,387 个有效任务窗口**，七任务明细见 [全量任务数量](../README.md#轨迹数据)；这是独立全量构造结果，不是已提交任务的实际曝光量。

## 混训比例与任务规则

D02–D04 共用以下任务规则；两次 D02 性能实验的数据选择相同，但损失归约实现不同，不应视为同一训练结果。

- 域目标比例：`mixed_domain_cycle=[vqa, trajectory]`，按同大小 microbatch 交替，VQA / 轨迹各约 50%。
- VQA 域内：D02 / D03 四源等权；D04 五源等权。不按来源 QA 数直接混合；D04 在总训练样本中的目标比例为通用 VQA 40%、Robo2VLM 10%、ABC 50%。
- 轨迹域内：`action_policy`、`goal_prediction`、`world_model`、`joint_va`、`joint_la`、`joint_lv`、`joint_lva` 的权重均为 1；按任务类型平衡抽样，不按窗口数量比例抽样。实际曝光以日志为准。
- VQA 与轨迹均为有放回抽样；step×global batch 是累计曝光次数，不是不同样本数或完整 epoch。1:1 是当前基线配比，不由原始任务数量决定，也不等于已验证的最优配比。
- 主视角 `top`、224×224、动作/未来帧窗口 H16、anchor stride 1；语言联合任务受英文分段边界约束，目标图像预测使用其独立规则。
- ABC 动作采用 HWM affine 归一化，再补零到 32 维。每次启动执行语言、分词、长度和动作契约过滤，不保存可复用的筛选结果索引；本次连续训练只准备一次，不在第 100 步重新加载。

## 实际运行对应关系

下列本地/JFS证据路径以 `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/` 为根；`config.json` 是当次实际配置，不用今天的 YAML 反推历史运行。历史集群状态不是实时查询结果。

| 运行 / 任务 | 配方 | 已核对的结果 | 证据目录（相对上述根） |
|---|---|---|---|
| `aidc01-3fd55865d784`，2026-10-26 | D00 | 历史记录为 20 步＋恢复 2 步；非当前混训 | 旧 `/job_data` 路径及记录见 [集群历史](../training_submit/H20/README.md#历史验收与故障结论2026-10-26)，未声称文件已迁至 JFS |
| 四卡 VQA，2026-10-27 | D01 | `result.json`：step 233，按停止文件正常退出 | `juice_2p1b_vqa_h20_20261027_172746/` |
| 四卡混训 micro1，2026-10-28 | D02 | `result.json`：完成 100 步；实际来源/任务见 `console.log` | `mixed_vqa_abc_100step_4h20_20261028/` |
| 四卡混训 micro4，新归约，2026-10-28 | D02 | `result.json`：完成 100 步；实际来源/任务见 `console.log` | `domain_window_micro4_100step_20261028/train100/` |
| `acloud-35aa076ca9ed`，2026-10-28 | D03 | 2026-10-29 回查仍未启动，随后停止并确认 `Stopped`；由 D04 替代 | `cluster_mixed_h20_20261028/submission/source/` |
| GPU 6 准备阶段，2026-10-29 | D04 | 串行 VQA 读取较慢，进入 CUDA 前主动停止，训练 0 步；由下一行替代 | `uflow_full_vqa_abc_gpu6_smoke_20261029_191238/` |
| GPU 4 单卡，2026-10-29 | D04 | 失败，0 步：全量准备约 80 分钟后，首个前向 OOM；另一进程占用同卡 51.25 GiB，未生成 checkpoint，不作为 micro4 性能结论 | `uflow_full_vqa_abc_single_gpu_smoke_20261029_193036/` |
| GPU 0/2/3/4 四卡，2026-10-30 | D04 | **未通过**：11:25 正常退出，1 小时预算预留 10 分钟保存，在 step 92 触发 `time_budget`；全量准备 30 分 30 秒，平均 11.73 秒/步，峰值 allocated 88.00 GiB、无 OOM，已保存 step-92 checkpoint。4 rank×16 I/O、micro4 / accum4 / global64；评估见 `smoke_assessment.json`，未自动重启 | `uflow_full_vqa_abc_4gpu_smoke_20261030_103207/` |
| 同四卡随机多轨迹优化，2026-10-30 | D04 有界诊断，不是全量验收 | ABC 全集中随机 2,048 条（188 种原始操作、654 包），五 VQA 源各 16,384 QA；七训练目标、1:1 域配比不变。每域每卡 workers8 / prefetch4，100 步完整循环均值 **2.38 秒**，无 OOM，正常退出、无 checkpoint；对照与统计见 `summary.json` | `step3s_diagnosis_20261030/` |
| 全量读取优化验收，2026-10-30 | D04 全量 | 按窗口读取完成 100 步，完整循环均值 **3.012 秒**，仍未达到严格 <3 秒；无 OOM。之后一次复验因其他任务占用显存，在首步前 OOM，另一次在用户暂停时停止，均非成功结果 | `full_window_20261030/`；失败记录 `full_window_sampler_20261030/`，暂停记录 `full_runtime_20261030/` |
| 首批预取与采样器优化，2026-10-30 | D04 全量 | 全量准备计数不变；15:02 因测试入口等待显存超时退出，训练 0 步，无 checkpoint，不作为性能结果 | `targeted_loading_20261030/` |
| 新流水线四卡复验，2026-10-30 | D04 全量 | **通过**：15:49 完成 100 步，完整均值 **2.547 秒**；GPU 0/2/3/4 首轮无 OOM、无需重试，峰值 allocated/reserved 88.00/88.30 GiB。全量准备 32 分 19 秒；4 rank×16 I/O、workers8/prefetch4、micro4/accum4/global64，VQA/ABC 各曝光 3,200 样本。无 debug checkpoint，进程和四卡显存已释放 | `targeted_loading_retry_20261030_1510/attempt_01/summary.json` |
| `acloud-01e39048a24d`，2026-10-29 | D04 | 10 月 30 日 23:10 确认旧任务尚未开始训练后停止，服务端回查为 `Stopped`；由下一行的已发布镜像版本替代 | `cluster_mixed_h20_d04_20261029_194352/submission/`；替代回执见新版 `superseded_job.json` |
| `acloud-95ce368f14bb`，2026-10-30 | D04 | **Failed**，2026-11-01 01:12:42 启动、01:13:44 结束；shell 检查报 `Required /jfs-public missing`，训练 0 步、无 checkpoint，不是 OOM/loss 问题。4×8 H20、global512；旧冻结配置不修改 | `cluster_mixed_h20_d04_image_20261030_225821/submission/monitor_result.json`、`failure_tail.log` |
| `acloud-856323782c17`，2026-11-01 | D04 | **Failed**，09:00:25–09:01:31；3×8 H20、global384。三节点依赖、bucket、`/job_data` 预检通过，但第二次 Gloo 建组使用旧 rendezvous 键而失败，0 步。已在同镜像复现并用分阶段 `PrefixStore` 修复；不是缺数据或显存问题。修复后 44 项本地及镜像内 16 项测试通过 | `cluster_mixed_h20_d04_24gpu_20261101_085328/submission/monitor_result.json`、`cluster_tail.log`、`gloo-repro.log`、`image-gloo-fix-tests.log` |
| `acloud-2df30d4e2fdb`，2026-11-01 | D04 | **09:42:46 Failed**；3×8 H20、24 rank×16 I/O、micro4 / accum4 / global384。全量准备 644 秒，首 100 步均值 **3.607 秒**，checkpoint 已保存；恢复训练的前向 OOM，未完成第 101 步。原计划总计 21,900 步未实现；本地已调整 AdamW 恢复时机，尚未完成 24 卡恢复复验 | `cluster_mixed_h20_d04_24gpu_20261101_090845/submission/`；运行目录 `/job_data/uflow/uflow_vqa_abc_robo2vlm_24h20_24h_20261101_090845/` |
| `acloud-face352dc775`，2026-11-01 | D04 | **10:16:20 启动，10:17 核对 Running**；连续训练计划已输出，尚无 step 日志。3×8 H20、24 rank×16 I/O、micro4 / accum4 / global384。从零一次连续训练，目标 **21,900 步 / 24 小时预算**，每 900 步保存、只留最新 1 份；无 pilot、无自动续训。未将上次 100 步结果当作本次进度 | `cluster_mixed_h20_d04_24gpu_direct_20261101_101600/submission/`；运行目录 `/job_data/uflow/uflow_vqa_abc_robo2vlm_24h20_direct_20261101_101600/` |

集群 D03 的冻结选择位于证据目录内的 `configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml`、`data/trajectory_tasks/abc130k_wam_full.yaml`、`data/trajectory_datasets/abc130k_wam.yaml`；来源路径在同一冻结目录的 `data/dataset_info.json`。任务预期输出目录为 `juice_vqa_abc130k_32h20_24h_20261028/`，本次检查仅见 `jfs_origin.json`，不能据此宣称已起训或已使用全量数据。

模型仍共用 [H20 配方](../configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml)，24 卡入口将总 batch 适配为 384，micro4 / accum4、24 rank×16 I/O，其余任务与采样比例不变。ABC 清单已完整复制并校验到 bucket，仅改引用；没有接入 JFS 下载/转换的新数据。提交目录保存实际配置、代码哈希与镜像 digest；集群运行产物改在主节点 `/job_data/uflow/<run_name>/`，不再通过开发机 JFS 日志判断运行进度。

发布镜像此前已通过固定依赖检查、两卡 H20 的 BF16/fused AdamW/DDP/NCCL 小模块短测，以及 466 项 CPU 测试（463 通过、3 跳过）。本次不重跑这些测试、不设验收关卡；正式计划以入口参数和 `training_plan.json` 为准，运行结果以实际 step 日志为准，不把 YAML 中的 30,000 当作最终计划。

本次单卡使用独立 `smoke.yaml`，不能用其吞吐代替四卡或 32 卡验收。micro2/4/6/8 等容量试验不是新增数据配方；实际选择仍查各运行目录的 `config.json`，不能把模板当历史证据。

## Cambrian 的位置与后续维护

2026-11-03，COCO补充train分区完成单卡H20的1k/20步验收：选择1,000 QA、micro4、实际曝光80样本，使用原2.1B VL骨干和fused AdamW，无checkpoint，loss/梯度有限。另与旧四源通过正式VQAStream联合加载；这不是全量或VQA＋轨迹GPU混训。报告入口为 `processing_info.json → derived_collections.coco_qa_train_v1`；D04配方不变。

Cambrian 16 个 train 格式 LMDB 已完成转换并登记，但**尚未绑定任何上述 GPU 训练版本**；早期五源直读、前三源与 bucket 的联合读取都只是 CPU 数据检查。COCO review、caption、缺包的其他 19 个前缀均未进入 D03。

下一版加入 Cambrian 前，先完成英文/长度过滤统计、重复及评测隔离检查，明确来源清单和配比，再新增配方编号；不能因为 `dataset_info.json` 多了登记项就称已用于训练。

维护约定：每次正式提交追加“运行→配方”记录；来源、split、预算、比例或任务规则改变时新增配方编号。JFS 同步保留实际配置、来源登记与任务 YAML 的冻结源码、提交 ID；训练启动后的来源过滤统计/任务统计在 `console.log`，逐步曝光在训练日志。**配方归档只保存配置和统计，不保存筛选后的样本列表。** 已提交记录只追加核验结果，不用后续本地配置覆盖。
