# V/L 对齐 JUICE-Code-pre

2026-11-09：以 `JUICE-Code-pre` 的 `juice/train/{trainer,loss}.py`、
`juice/{model,sampling,pipeline}.py` 和 `configs/train/pretrain_siglip2.yaml` 为准，
恢复原图文协议；action 仍走扩展分支，不再为了加入 action 重定义 QA。

## 当前协议

| 环节 | `language_protocol: pre` |
|---|---|
| QA 编码 | 整句 `Question: {question} Answer: {answer}` 联合编码，不单独编码答案 |
| 问题条件 | 单独编码 question prefix + EOS；替换联合序列的 prefix 和 PAD states，防止答案泄漏 |
| 生成范围 | prefix 保持干净；答案窗口 12 槽；后窗干净、隐藏且无 loss |
| 语言 loss | 原 `joint_flow_loss`：content + EOS 的 velocity MSE，窗内 PAD 独立归一化后加权 0.1；`lambda_txt=0.25` |
| Caption | 原三任务分层采样 `[0.556,0.222,0.222]`；span/independent 概率 0.15/0.10；QA 不做这两种扰动 |
| 图像/文本 codec | 原短边 resize + center crop、图像输入 `[-1,1]`；T5-small states / 0.2，训练显式 BF16 |
| 模型 | 图文 microbatch 仅用原 V/L streams，不注入 action、额外问题组、role/objective 或 action-time tokens |
| 问答评测 | 原 `sample_joint`，默认 16 步、time-swap CFG 3，保留问题前缀；按 prefix 偏移、首个 EOS 读出 |
| 文本 head | 原 ParallelTextHead；生成 states 存为 FP16，head 使用 BF16、每批最多 64 条 |
| 权重 | VQA 入口默认 `ema_fast`，可显式选 `model` / `ema`；机器人入口的默认权重不变 |

桥接入口：`juice/training/objectives/pre_vl.py`；训练、固定留出 validation 共用准备及编码逻辑。
validation 按有效 token 汇总 content/EOS 和独立 PAD-tail 分母；
它是 flow loss，不是官方问答准确率，也不保证等于某一步的 microbatch 均值。
现有 bucket 数据源、来源权重、图文/轨迹交替及固定留出方式不变；
窗口和语言过滤对齐后，合格 QA 的数量及留出指纹可能改变，须以新 run 收据为准。
ABC/Robotwin action/state 表示、动作归一化及任务定义未因本次图文修复改变；
新协议下轨迹图像也按冻结编码器契约传入 `[-1,1]`。

## 已验证与尚未证明

- 282 项相关回归：276 通过，6 项因 CUDA/可选依赖/离线 tokenizer 跳过；覆盖两 rank 混合累积、图文/轨迹分别作为最后一次反传、
  VQA + caption + 轨迹联合训练、固定留出 validation、checkpoint 和 TensorBoard。
- 共享 V/L 权重下，前向、共享参数梯度、QA/caption loss 及 16 步 CFG 采样与原双流路径逐元素一致。
- 单 GPU、真实 bucket T5/SigLIP2/head、微型随机模型：3 步有限 loss/梯度、
  原编码器逐元素一致、文本合批差值 0、16 步生成及带诊断解码一致、compile 后前向/反传通过。
- 短测证据：`.output/language_alignment_20261109/` 的 `gpu_smoke.json`、
  `cpu_regression.log`、`gpu_smoke.py` 和 `source.sha256`；
  这不是完整大模型训练、两卡 NCCL+compile 验收或修复后的 VQAv2 准确率。
- 不重写历史结果，不重启已有作业，不覆盖旧 checkpoint。

## 图文桥接与初验

- 已移除 worker 内未使用的问题条件副本及旧 `plan_rows`；问题条件仍由原
  `encode_micro_batch` 统一编码，worker/主进程结果逐元素一致。
- 早期 micro1/accum8 在卡4完成20步、两轮验证及 checkpoint/TensorBoard 回读，
  但 caption 分层取整只覆盖 joint，不作为后续批量配置。首轮默认分配器 OOM、
  expandable 成功的比较混有冷/热缓存差异，后续控制见下节。
  原始收据保留于 `.output/language_alignment_train_gpu4_allocator_20261109T065752Z/acceptance.json`。

## micro4 显存复验（2026-11-09）

- 后续验收恢复 **micro4 / accum8**，不缩模型、canvas、图片、action horizon，
  不关闭 compile、AdamW 或两份 EMA。原四卡总 batch128；单卡32、两卡64，
  仅由卡数相乘得到，不为凑 batch64 修改 accum。
- 旧本地 `v0_five_local4_40k_20261107T015540Z` 确实完成40k步：
  日志累计 allocated/reserved 峰值 **28.985/30.195 GiB**，不能说旧 micro4 不支持。
- 实际前向 hook 核对序列长度：旧图文走三流共796 token，新原版图文路径392；
  轨迹仍为796（视觉512、文本256、时间12、动作16）。不是窗口变长。
  新旧相同架构均为998,729,376参数；BF16 autocast 不变，
  图像 residual FP32、文本 residual BF16 也不是本次新增。
- 主干、两份 EMA、梯度和 Adam 状态的 FP32 张量理论约22.32 GiB，
  尚未计冻结编码器、激活、DDP及分配器空间。减 micro 不能消除这部分常驻开销；
  第一轮之后 Adam 状态已建立，必须覆盖第2步及后续反传。
- 默认分配器下，micro1 的热编译缓存控制仍在第2步 OOM：
  allocated27.78 GiB、reserved-but-unallocated2.86 GiB。
  micro4 的冷、热缓存控制也均在第2步 OOM，DDP 梯度桶本身未解决问题。
- micro4 两个热缓存控制使用相同冻结源码、种子及同源缓存副本，
  默认分配器在卡7失败，expandable 在卡4完成20步及10/20步验证、20步保存；
  首步 loss 均为5.117867。allocated/reserved 峰值 **28.833/28.996 GiB**，
  实际张量峰值未高于旧 micro4。证据支持分配布局/碎片是此次 OOM 的关键因素，
  但未把布局变化进一步归因到某个编译分支或 DDP 开关，也非严格同物理卡 A/B。
- 共享 `cluster_storage.sh` 现默认导出 `expandable_segments:True`，
  保留显式环境覆盖；直接 Python/torchrun 启动须自行导出。只影响后续新进程，
  不重启旧作业、不改训练目标。micro2 历史对照配方不删，正式入口仍用 `--optimized`。
- 本次单卡 checkpoint 已回读：model/两份 EMA 全部有限，optimizer及留出指纹有效；
  TensorBoard 读到20个训练 loss、2个验证 loss；五种轨迹任务、三种 caption及十源均覆盖。
  收据：`.output/language_alignment_micro4_expandable_warm_20261109T071130Z/acceptance.json`。
- 空闲卡4/7的双卡 NCCL+compile 也完成 micro4/accum8 的20步、两轮验证及保存，
  峰值同为28.833/28.996 GiB；验证 loss 4.64289 → 3.76384，checkpoint及TensorBoard回读通过。
  收据：`.output/language_alignment_micro4_2gpu_retry_20261109T072101Z/acceptance.json`。
  首次冷缓存双卡6/7运行被其他用户在卡6的约2.6 GiB占用干扰；成功复验使用热缓存，
  不将受干扰的失败混入空卡结论，也不宣称已完成干净冷启动对照。
- 均为前8条 ABC（6训练、2验证）的小范围验收，不冒充全量初始化或长期稳定性。
- 相关47项回归：42通过，4项无CUDA跳过、1项无提交SDK跳过；共享脚本语法检查通过。

## 全量验收

- 清理仅收敛图文编码参数接口、移除已归档的本地readahead补丁，并更新本地验收入口；
  不修改 `evaluation/`、轨迹索引语义或历史输出。训练相关150项回归149通过，1项缺提交SDK跳过。
- 2026-11-09当时的本地入口使用两卡micro4/accum8/batch64、500步、250/500步验证并保存；
  十源图文无限额候选池及全量ABC配置，32准备rank、workers4/prefetch4、compile、两份EMA不变。
- 当前全量启动记录：`.output/language_alignment_full_2gpu_500_20261109T074411Z/launch.json`。
  首次启动在训练前发现当前源码对应索引缺失，未进入GPU训练。
  现用原离线准备入口生成匹配索引，按新fingerprint文件名独占写入bucket，不覆盖旧索引、不在训练中重建。
  后续状态及实际500步运行目录由同目录 `workflow_status.json` 记录；若卡4/6被占用则等待，不停止评测。
  这不是已完成或准确率验收；20步小集结果不替代本次全量结果。

## 不能混淆的边界

- 老 action checkpoint 缺少协议字段时仍按 `separate_v1` 评测；
  默认禁止它静默恢复到 `pre`。不能只换新 sampler 就声称旧模型已修复。
- 新 run 使用 `pre`；若显式迁移 backbone，那是新的训练初始化，不是等价续训。
- 当前保留约 1B 主干、既定 micro/accum、40k 预算、V0 十源及轨迹混合，
  没有擅自改成 pre 的 2B、batch4096、60k 预训练 + 15k SFT。
  LR 4e-4 / warmup5000 等原预训练设置继续保留；这些预算与数据分布差异仍会影响成绩。
- `16` 是原发布评测配方，不保证新模型在所有步数中以 16 步最优。
  是否恢复能力，需要新协议训练后在同一独立 probe、同一权重版本上验证。
