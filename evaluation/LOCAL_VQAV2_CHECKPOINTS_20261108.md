# 本地 V0 训练：VQAv2 n1000 checkpoint 评测

结果快照：2026-11-08 11:39 UTC。**问答效果仍未通过，不是漏加 EOS。已定位答案生成窗口/尾部监督与原版不同、官方文本 head 与独立答案表示不完全兼容，并确认 SigLIP2 输入范围违反 encoder 契约。单步自由生成明显好于 16 步，但仍低于全答 `yes` 的诊断基线；不能把 loss 下降视为问答成功。** 本轮只读诊断，不修改正在运行的训练。

## 1. 本地训练与已有 validation

- 训练：`v0_five_local4_40k_20261107T015540Z`，ABC-130K + 全量 V0 VQA/caption；本机 GPU 4–7。
- 已完成保存 **5 个 checkpoint**：5k、10k、15k、20k、25k。保存间隔 5k；当前配置保留 8 个，可覆盖完整 40k 训练。
- 本次评测期间训练继续运行；未停止、恢复或修改训练。训练步数以原始 `log.jsonl` 为准，不将旧观测当作实时进度。
- 已有 validation 每 1k step 执行，快照已完成 29 轮；固定留出 1,000 条图文样本和 100 个轨迹 episode × 5 任务，共 500 条轨迹任务。
- 29 轮使用同一划分 fingerprint：`a697fddf87baf42a6413e36bb07b1beeff39747e5e4c454da9a507ea3895a123`。
- validation 评估的是 **当前 `model` 的 flow loss**，不是 EMA 生成答案准确率；图文留出也不等于下面独立的 VQAv2 benchmark。

| step | validation 总 loss | 图文 loss | 轨迹 loss |
|---:|---:|---:|---:|
| 5,000 | 0.756928 | 0.936489 | 0.577366 |
| 10,000 | 0.653324 | 0.828882 | 0.477766 |
| 15,000 | 0.604220 | 0.782033 | 0.426408 |
| 20,000 | 0.579784 | 0.755368 | 0.404199 |
| 25,000 | 0.566941 | 0.742373 | 0.391510 |

总 loss 按现有验证实现对两个域等权汇总，不按 1,000:500 的条目数加权。各行来自同一固定留出集。
29k 最新 validation 总 loss 为 0.554957，图文 0.728112，VQA 答案原始 L loss 为 0.180808；这些是 flow loss，不是生成正确率。checkpoint 问答曲线仍截至 25k。

## 2. 固定 VQAv2 n1000 成绩

使用已发布的 `reference_20261104_v1/probes/vqav2_n1000`，val2014 固定 1,000 题：yes/no 368、number 124、other 508。
probe SHA256：`5f3b70b3659eb6b27052dba285cbe45ade2cac80fbe1c707d3844cb6bbf7ad2c`。

同一 GPU 1 串行评测，batch 32、Euler 16 步、seed 0、CFG 1、BF16 + TF32；问题/答案独立编码，文本画布 128，从槽 0 读最多 32 槽，到首个 EOS 截止。使用 bucket 的同一 T5、SigLIP2 和官方 `ParallelTextHead`。每批按 `seed + start` 固定噪声。

**得分是 VQA soft accuracy × 100，不是仿真任务成功率，也不是简单的整题正确比例。** 每行分母均为 1,000，空答案保留并计错，未通过删除题目提高成绩。

| checkpoint step | `model` 准确率 | `model` 空答案 | 慢 `ema` 准确率 | 慢 `ema` 空答案 |
|---:|---:|---:|---:|---:|
| 5,000 | 0.00% | 4 | 0.00% | 0 |
| 10,000 | 0.00% | 2 | 4.21% | 599 |
| 15,000 | 0.10% | 0 | 0.00% | 0 |
| 20,000 | 2.96% | 57 | 0.00% | 0 |
| 25,000 | 1.72% | 25 | 0.00% | 0 |

每列始终采用同一种权重；没有拼接 `model`/`ema`/`ema_fast` 形成趋势。25k `ema_fast` 补测为 0.20%，空答案 15；不是完整快 EMA 曲线。25k 原始模型重新加载与本次五点 sweep 的 **1,000 条答案逐条一致**，没有证据表明切换 checkpoint 时串用了权重。

**10k 的 4.21% 为什么没有保住：**49 题有非零 soft score，其中回答 `yes` 累计贡献 41.8/1,000，即 **4.18 个百分点，占总得分 99.3%**；`mountains` 贡献另 0.03 个百分点。后期慢 EMA 生成大量 `the/to/of` 重复词，25k 全部 1,000 题在前 32 槽都未预测 EOS，最终整句不匹配答案。它不是“稳定学会了 5% 的题后被加载错权重抹掉”；同一 10k 原始 `model` 本来就是 0%。固定全答 `yes` 的诊断基线为 23.77%，也说明 4.21% 本身不能证明可靠问答能力。

慢 EMA decay 为 0.99995，初始权重系数在 5k 仍为 77.88%、25k 为 28.65%，存在明显滞后；但原始模型同样很低，且 20k→25k 从 2.96% 降至 1.72%，不能只归因于 EMA，也不能称作正常、已通过的训练。

新增对照保持同一 n1000、`model`、batch、seed、文本 head 与输入协议，**只把 Euler 16 步改为 1 步**。生成不使用真实答案或长度；单步等价于纯噪声输入后的第一次 x0 预测。

| step | 16 步准确率 | 1 步准确率 | 1 步 number | 1 步 other | 1 步 yes/no | 1 步空答案 |
|---:|---:|---:|---:|---:|---:|---:|
| 20,000 | 2.96% | 13.06% | 24.44% | 5.00% | 20.35% | 134 |
| 25,000 | 1.72% | 11.88% | 3.39% | 4.31% | 25.19% | 205 |

类型分母分别为 124/508/368，总体分母为 1,000。说明迭代生成在这些 checkpoint 上明显退化，不是把采样步数加大就能修复；1 步也低于同集全答 `yes` 的 23.77%，且 20k→25k 仍未提升。两次原协议复现的前 64 题均与既有结果逐条一致。

## 3. 空答案到底出在哪里

原七组评测和新增五点 `model` 复测均有完整 1,000 题覆盖；预测都有 **128×512 连续语言状态**，状态和 head logits 均有限，没有缺失输出或 NaN/Inf。25k `model` 重复评测不是独立的新数据。模型生成状态，文本 head 再映射为 token，tokenizer 解码后清洗为答案。

| 发生位置 | 实测情况 |
|---|---|
| 10k `ema` | 599 条全部为标点清洗后变空：579 条原文 `. `、11 条 `.`、9 条 `..`；不是缺少生成张量。 |
| 25k `model` | 24 条只有标点，1 条只有特殊 token/空白，清洗或跳过特殊 token 后为空。 |
| 25k `ema_fast` | 14 条只有标点，1 条只有特殊 token/空白。 |
| 非空但错误 | 多次出现 `the/to/of` 等重复词；25k `model` 有 781 题在 32 槽内未遇到 EOS，快 EMA 有 858 题。非空率高不等于问答正常。 |

另外，绕过生成模型，把同一批 1,000 个**真实答案**编码后交给 head，检查是否能够重建文本：

| 文本重建对照 | 与真实答案完全相同 | 空答案 |
|---|---:|---:|
| 当前训练方式：答案独立编码、128 槽 PAD/valid 约定，head 看完整 128 槽 | 88.7% | 107 |
| 同一答案状态，只让 head 看固定前 32 槽 | 91.2% | 81 |
| 旧参考方式：Question + Answer 串联，EOS 填尾、全槽有效，读取参考答案窗口 | 99.8% | 0 |

**此表是文本 codec/readout 重建率，不是模型问答成绩**；真实答案只用于这项对照，不进入模型预测条件。107 条真实答案状态被完整 head 判成首槽 EOS，例如 `bedroom`，说明确实存在“状态有了，但没正确解码回来”的情况。固定 32 槽只能部分改善，不是已验证的完整修复。

88.7% 与 99.8% 的对照同时改变编码上下文与 padding/attention 约定，只证明整体协议不完全兼容，不能据此分配各因素贡献。也不能把所有模型低分都算作解码错误：标点输出、重复词和缺少 EOS 仍需单独排查。

## 4. EOS 与尾部对照

- 核对的是本次训练的冻结源码 `../.output/v0_five_tasks_20261107/source/juice/`，不是正在开发的轨迹代码。`representations.py:190` 强制最后有效槽为 EOS（ID 1），后续为 PAD；`train/trajectory_data.py:474` 对答案调用该规则，`train/trajectory_data.py:501` 将 content + EOS 的 valid mask 传入语言目标。单样本断言已通过：`white` 的有效 IDs 为 `[872, 1]`，EOS 在 active loss mask 内、PAD 不在。
- `train/vla.py:43` 的 active mask 包含 EOS，`:178` 对这些槽计算连续语言状态的 flow MSE。**不是没有 EOS，也不是用 token CE 直接训练 EOS 分类。** PAD 尾部没有直接 loss，但目标生成和 `heads.py:50` 的双向文本 head 都能看到完整 128 槽；“只读取前 32 槽”不等于 head 看不到尾部。
- `JUICE-Code-pre/juice/train/loss.py:219` 有答案窗口内 PAD 尾部的小权重监督，默认 `qa_window_tail_weight=0.1`；窗口外隐藏。当前混合 VLA 路径没有对应项。这是可验证的实现差异，尚未验证迁移后的训练收益。

新增对照使用 25k 的同一权重、固定前 64 题、batch 32、相同噪声；`model` 和慢 EMA 的原始预测均与正式 n1000 的前 64 条**逐条一致**。以下真实状态对照只测 codec，答案内容和 EOS 均保持不变：

| 同一个真实答案的状态，head 均看 128 槽 | 文本完全重建率（64 题） |
|---|---:|
| 原始真实答案状态 | 85.94% |
| 仅把 EOS 后尾部换为该模型生成的尾部 | 51.56% |
| 仅把 EOS 后尾部换为随机噪声 | 56.25% |

这直接证明尾部能破坏正确内容/EOS 的解码；不是“生成模型一定没输出答案”。同一生成状态将 head 从 128 改为 32 槽，64 题 `model` soft accuracy 仍为 3.125%；将采样从 16 增至 64 步为 1.5625%。这些小样本不支持直接采用裁窗或加步数作为修复，不外推为完整 benchmark。

另外对已保存的完整 1,000 题 token 做停止位置诊断：25k `model` 原始 1.72%，**提供真实答案 token 长度**后截断为 6.56%；慢 EMA 仍为 0%。固定只读首 token 为 6.52%，但会损坏多 token 答案。真实长度仅用于诊断，不能作为推理规则、正式成绩或性能上限；说明停止异常有影响，但仅提前截断仍不足以恢复正常问答。

## 5. 对照 JUICE-Code-pre：Language 设置

比较真实运行的冻结代码与本地 `JUICE-Code-pre` commit `1bc0e5f34a2b47d9a4cbb5bc76821091b5994984`；以下是代码/配方比较，不是同预算实跑比较。

| 项目 | 本次 V0 联合训练 | JUICE-Code-pre |
|---|---|---|
| T5 表示、canvas | Flan-T5-small，states / 0.2，128 槽 | 相同 |
| 文本时间与噪声 | mu=-1.5、sigma=0.8、shift=1、noise=2 | 相同 |
| 文本 loss | flow MSE，lambda_txt=0.25 | 相同；主模型也不是 token CE |
| QA 编码布局 | 原问题为独立 condition；答案独立编码为 target | `Question: ... Answer: ...` 串联编码；question-only states 作干净前缀 |
| QA 生成区域 | 答案 target 的全部 128 槽可见、参与生成；读取最多 32 槽 | 固定答案窗，默认 12；外尾保持干净并隐藏 |
| 尾部监督 | 仅 content + EOS 有 loss；窗口内外 PAD 无直接监督 | 窗口内 PAD 有独立小权重 flow loss，默认 0.1 |
| 文本 head | 复用官方固定 head，没有适配独立答案表示 | head 在 caption 和串联 QA 的表示上训练；PAD 标签为 EOS，CE 权重 0.2 |
| 模型规模 | hidden1280、depth16、heads20 | 默认 hidden1792、depth26、heads28 |
| 训练阶段 | 从零联合训练 40k，batch128 | 预训练 60k/batch4096 后 SFT 15k/batch1024 |
| lr/warmup | 4e-4 / 5000 | 预训练相同；SFT 1e-4 / 250 |

**两个配置不能直接照搬当修复：**冻结 `train/trajectory_data.py` 只独立编码答案；VLA loss 没有读取 `qa_window_tail_weight`，`qa_answer_window=32` 也没有构造 32 槽生成窗口。仅把 tail weight 改为 0.1 不生效。原版 QA 同样禁用 token-time pattern，所以不能把本版 pattern=0 当作 QA 独有缺陷；两版 T5/head 的 `/0.2` 与 `×0.2` 配套关系正确。

### 5.1 独立答案与官方 head 的兼容性

固定前 64 题的**真实答案 codec**消融，head 均读取 128 槽；“valid”指 T5 编码只 attention content+EOS，“all”指 T5 所有槽 attention。只用于重建，不是 VQA 成绩。

| 编码上下文 | PAD + valid | PAD + all | EOS 填尾 + all |
|---|---:|---:|---:|
| 独立答案 | 85.94% | 9.38% | 4.69% |
| 串联 QA | 98.44% | 87.50% | 100.00% |

保持 PAD/valid，仅改变上下文，重建率即从 85.94% 到 98.44%；**不能单独把独立答案改成 EOS 填尾/全 attention，实测更差。** 另一个读出对照给相同真实答案 states 补 question-only 干净前缀，重建率到 100%；但对同一 25k **生成** states 补前缀仅从 3.125% 到 4.6875% soft accuracy。只改 head 输入不足以挽救已经生成错误的状态；未训练新的匹配 head。

### 5.2 去噪 loss 与自由生成脱节

同一 25k `model`、前 64 题、相同初始噪声。误差是 **content+EOS 槽的 clean-state MSE**，不是训练记录中的 velocity-space loss；EOS 列检查真实 EOS 位置的 head token。

| 诊断输入 | clean-state MSE | 真实 EOS 位置预测为 EOS |
|---|---:|---:|
| t=0，纯噪声单次 x0 预测 | 0.08708 | 21.88% |
| t=0.2，混入真实答案 states | 0.05564 | 67.19% |
| t=0.5，混入真实答案 states | 0.03857 | 85.94% |
| t=0.8，混入真实答案 states | 0.03351 | 79.69% |
| 16 步自由生成的最终状态 | 0.19211 | 3.13% |

正 t 输入含真实答案，只说明带 GT 的去噪能力，**不能当生成准确率**；t=0 与 16 步生成均无 GT 条件。同批零状态的 MSE 为 0.17441，16 步甚至更差。t=0.2 时仅打乱问题使 MSE 从 0.05564 升至 0.08311、隐藏条件升至 0.13189，支持模型学到部分条件，不能说完全没学。图片 roll 对照仅改变 53/64 个图像位置，仍有重复图，不足以量化视觉贡献。

### 5.3 VQAv2 曝光与 loss 权重

原始逐步 log 在 1–25,000 step 共 25,000 条记录：累计 3,200,000 样本，图文 1,600,000，全部 QA 959,757，**VQAv2 160,804**。均为重复曝光数，不是独立样本数；VQAv2 只占总样本 5.03%，图文与轨迹各半、10 个图文来源等权。

原版完整预训练配方为 4096×60,000=245,760,000 图文曝光，本次 25k 的图文曝光为其 1/153.6；原版另有 SFT，不能以相同步数或相同 lr 视为同训练量。预算/模型规模差异不能单独解释已发现的协议异常，也没有 lr 消融证明 lr 是根因。

本版 QA+caption 共用图文域 active-token 分母。固定留出集有 QA600、caption joint222、i2t81、t2i97；5k–25k 五轮的 L loss 加权关系反推 QA 占 L 分母约 **13.79%**，joint61.90%、i2t24.31%，拟合残差最大 3.4e-9。这是验证 token 份额推算，**不是直接统计训练 token，更不是梯度份额**；整体 L loss 容易被长 caption 主导。VQA 原始 L loss 5k→25k 为 0.245521→0.188235，不能替代自由生成评测。

## 6. 新确认：视觉输入归一化不符合 encoder 契约

虽然都输出 224×224，输入协议不一致：Pre 的训练/评测使用 `to_unit_range(uint8)` 得到 **[-1,1]**，SigLIP2Encoder.forward 也明确要求该范围且直接交给冻结 vision model。本次冻结 `tile_views` 使用 `/255` 得到 **[0,1]**，prepared 编码没有补转换；当前评测也 `/255`。已通过真实调用路径的黑/白图断言：本次训练和评测均为 0/1，原版为 -1/1。

所以“训练和评测范围一样，图像就没有问题”的推断需要纠正：两者一致，但**一致违反了冻结 encoder 的输入契约**。同 64 题/52 张图保持 resize 不变，只改变范围，真实 SigLIP2 的层归一化特征平均 MSE=0.19491、平均 patch cosine=0.90254，确实产生不同条件特征。Pre 是短边 resize+中心裁剪，本次 VQA 是 stretch；这也是差异，但未单独做裁剪消融，不把它直接判为错误。

这是已确认的接口问题，**不是已经证明的 VQAv2 准确率根因占比**。旧 checkpoint 在 [0,1] 条件下训练，不能只改评测为 [-1,1] 就声称训练修好了，也不据此推翻它仍可能学到部分能力。

补测保持 25k 原始权重、前 64 题、相同噪声和 resize，仅将视觉 encoder 的输入改为 [-1,1]：1 步 soft accuracy 仍为 **12.50%**，16 步仍为 **3.125%**，均与 [0,1] 对照相同；空答案有变化。两个原协议 baseline 均逐条复现已有预测，所有状态/logits 有限。这个负结果不支持只改旧模型的评测归一化作为救分方案；尚未训练正确范围的新模型。

## 7. 处理优先级与证据

- 保留正在运行的训练；本次只读 checkpoint/bucket，独立容器单卡评测，复用训练冻结的 `juice/`，没有更改训练快照、TensorBoard 或 checkpoint。
- 先在独立配方修正视觉输入契约，并单独验收；不要对既有 checkpoint 偷换输入协议或与语言修改捆绑归因。
- Language 优先使 QA 固定生成窗口、窗口内尾部监督、窗外 attention 和文本 head 编码约定闭合。可迁移原版 QA 布局，也可训练匹配独立答案布局的 head，但不能只复制配置数值。
- 用小规模 VQA 固定子集拟合比较原版兼容链路与本版候选，验收 content/EOS、1/16 步自由生成准确率以及 caption/trajectory 不回归；通过后才改正式混训。未启动新训练，尚未证明修复方案有效；之后再讨论采样权重、学习率和 SFT。
- 已完成上述生成状态裁窗、64 步和原始问题对照；原始问题去掉 benchmark 提示尾句后，64 题得分为 0%，不能据此认定提示差异就是根因。FP32 对照输入本身已是 FP32，不是独立的数值精度检验；未测 CFG 或其他 benchmark。
- 未完成整个 V0 混合来源与 benchmark 的图片/近重复重叠审计；不能将这批结果宣称为已证明无污染的泛化成绩。

原始收据均保留在 [本次结果目录](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/)：
[EMA 曲线](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/ema/summary.json)、
[统一 model 曲线](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/model_all5_20261108T065512Z/summary.json)、
[25k model](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/model/summary.json)、
[25k 快 EMA](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/ema_fast/summary.json)、
[文本重建对照](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/head_window_controls.json)、
[逐题得分分解](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/score_decomposition.json)、
[64 题受控诊断](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/controlled_diagnostics.json)、
[停止位置诊断](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/stopping_controls.json)、
[固定 n1000 单步生成](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/model_steps1_20261108T112731Z/summary.json)、
[Language 源码/预算比较](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/language_comparison.json)、
[64 题 codec/去噪消融](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/language_diagnosis.json)、
[同生成状态的 head 上下文对照](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/head_context_diagnosis.json)、
[视觉输入契约及特征对照](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/vision_input_diagnosis.json)、
[只改评测视觉范围的负对照](../.output/evaluation/vqav2_local_checkpoints_20261108T061627Z/vision_eval_diagnosis.json)。
各 checkpoint 目录含 `answers.json`、`diagnostics.json`、`metrics.json` 和完成标记；`run.json` 记录 probe/代码哈希、权重、推理配置及 checkpoint 大小/mtime。

训练验证依据：[validation.jsonl](../.output/v0_five_local4_40k_20261107T015540Z/juice_train/v0_five_local4_40k_20261107T015540Z/validation.jsonl)。
复用入口为 `python -m evaluation.vqa.checkpoints`；单 checkpoint 原入口也可加 `--diagnostics-out`。使用新的结果目录，禁止覆盖已有证据。
