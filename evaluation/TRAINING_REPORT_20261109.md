# V0 三组训练与 8 卡 checkpoint 评测

更新时间：2026-11-09T03:01:35.143291+00:00。原始证据快照：`.output/training_reports/v0_three_runs_20261109T0225Z`。

## 训练结果
三组训练均到 40,000 optimizer steps；每 1k validation，每 5k 保存，共 8 个 checkpoint。
本地 batch=128；两个 8 卡 batch=256（micro=4、accum=8）。同 step 不代表相同样本曝光或算力预算。
三组均采用V0全量VQA+caption候选池与ABC-130K，5种轨迹任务；compile开启，峰值LR=4e-4，warmup=5k步。

| 训练 | 最近1000步 train loss均值 | 1k→40k validation loss | 40k图文 / 轨迹 loss | 最近1000步秒/步均值 / P95 |
|---|---:|---:|---:|---:|
| Local 4 GPU (batch 128) | 0.5209 | 1.5083 → 0.5386 | 0.7101 / 0.3670 | 3.685 / 4.453 |
| Langfang 8 GPU (batch 256) | 0.4892 | 1.4287 → 0.4961 | 0.6617 / 0.3305 | 2.508 / 4.036 |
| AIDC 8 GPU (batch 256) | 0.4892 | 1.4049 → 0.4966 | 0.6617 / 0.3315 | 1.652 / 1.688 |

两个8卡最终validation loss接近；本地batch只有一半，同40k步样本曝光为5.12M vs 10.24M，不能仅按终点loss判断硬件或实现优劣。
40k附近validation仍有小幅波动，不用最后一个点单独宣称性能提升。后续生成正确率与loss分开评价。

### 验证口径
三组各有40个validation点，固定相同留出fingerprint：`a697fddf87baf42a6413e36bb07b1beeff39747e5e4c454da9a507ea3895a123`。每次1000条图文（600 VQA + 400 caption）和500条轨迹任务样本（100个episode×5任务）。
训练前固定留出，并非每次validation重新抽样。来源内留出身份与训练采样分离；尚不等同于跨数据源图片全局去重。
验证总loss按图文/轨迹各0.5聚合，不按1000:500样本数加权；模态权重V=1、L=0.25、A=1。任务表记录加权目标loss，模态图记录未乘模态权重的target均值，不应直接相加。

### 数值波动
下表是全40k步的梯度峰值；记录的是裁剪前norm，不代表裁剪失效。所有已绘制指标均为有限值。

| 训练 | 峰值step | 裁剪前grad norm | 同步train loss |
|---|---:|---:|---:|
| local4 | 26 | 612.02 | 17.0141 |
| langfang | 26864 | 16396.22 | 23.7224 |
| aidc | 26 | 310.16 | 8.0535 |
廊坊26864步出现明显孤立峰值；validation由26k的0.5156暂升至27k的0.5693，28k回到0.5132。这不是持续发散，但不能把该过程描述为完全无异常；现有日志不足以确定根因。

### GPU监控
按训练容器内全部GPU统计，过滤显存低于8GiB的准备期记录；保留验证、保存与等待期。均值为GPU×采样点算术平均，不是纯计算kernel占用率。

| 训练 | GPU监控均值 | P10 / P50 | 利用率低于50%的采样占比 | GPU采样点数 |
|---|---:|---:|---:|---:|
| local4 | 71.29% | 0.0% / 89.0% | 23.04% | 637152 |
| langfang | 79.42% | 40.0% / 85.0% | 10.83% | 928279 |
| aidc | 74.32% | 54.0% / 77.0% | 8.97% | 546764 |

## 曲线
下图直接从已保存JSONL标量重绘，不是TensorBoard网页截图；不依赖集群TensorBoard链接。
训练曲线保留浅色原始值，实线是尾随200条记录均值；validation 保留全部原始点，不平滑。
图文 domain 包含 VQA 和 caption，不能把其整体 loss 当作 VQAv2 正确率。V/L/A 为视觉/语言/动作 flow loss。

### 训练与验证总览
![训练与验证总览](../.output/training_reports/v0_three_runs_20261109T0225Z/figures/loss_overview.png)

### 训练细节（限定纵轴，完整峰值见总览与模态图）
![训练细节（限定纵轴，完整峰值见总览与模态图）](../.output/training_reports/v0_three_runs_20261109T0225Z/figures/loss_detail.png)

### 模态loss
![模态loss](../.output/training_reports/v0_three_runs_20261109T0225Z/figures/modal_losses.png)

### 各任务验证loss
![各任务验证loss](../.output/training_reports/v0_three_runs_20261109T0225Z/figures/validation_tasks.png)

### 按样本曝光对齐
![按样本曝光对齐](../.output/training_reports/v0_three_runs_20261109T0225Z/figures/sample_exposure.png)

### 训练耗时、梯度与学习率
![训练耗时、梯度与学习率](../.output/training_reports/v0_three_runs_20261109T0225Z/figures/performance.png)

## VQAv2 checkpoint 评测
两个8卡训练分别评测5k、10k、15k、20k、25k、30k、35k、40k；只使用raw `model`，不拼接EMA成绩。
固定发布 `vqav2_n1000`；seed=0、batch=32、CFG=1、BF16+TF32；1步与16步采样分别报告，不混为一条曲线。
该指标为VQA soft accuracy，不是机器人成功率。答案为空也计入分母；保留逐题答案和生成/解码诊断。
同1000题的全答yes对照为23.77%；低于该对照的成绩不能包装成可用VQA能力。1步与16步差距也不能归因于是否写入EOS而不看诊断。
沿用原有评测预处理/decoder，不为提高分数临时修改。训练池跨来源图片去重尚未全量审计，不声称已证明无污染泛化。

| 训练 | checkpoint | 采样步数 | n | soft accuracy | 空答案 |
|---|---:|---:|---:|---:|---:|
| aidc | 5000 | 1 | 1000 | 4.83% | 314 |
| aidc | 5000 | 16 | 1000 | 0.10% | 16 |
| aidc | 10000 | 1 | 1000 | 9.29% | 203 |
| aidc | 10000 | 16 | 1000 | 0.42% | 2 |
| aidc | 15000 | 1 | 1000 | 11.71% | 235 |
| aidc | 15000 | 16 | 1000 | 0.32% | 11 |
| aidc | 20000 | 1 | 1000 | 8.70% | 234 |
| aidc | 20000 | 16 | 1000 | 0.23% | 19 |
| aidc | 25000 | 1 | 1000 | 6.14% | 541 |
| aidc | 25000 | 16 | 1000 | 0.50% | 21 |
| aidc | 30000 | 1 | 1000 | 9.23% | 238 |
| aidc | 30000 | 16 | 1000 | 0.91% | 28 |
| aidc | 35000 | 1 | 1000 | 9.75% | 250 |
| aidc | 35000 | 16 | 1000 | 2.90% | 13 |
| aidc | 40000 | 1 | 1000 | 9.75% | 195 |
| aidc | 40000 | 16 | 1000 | 0.68% | 5 |
| langfang | 5000 | 1 | 1000 | 4.50% | 203 |
| langfang | 5000 | 16 | 1000 | 0.69% | 32 |
| langfang | 10000 | 1 | 1000 | 7.48% | 97 |
| langfang | 10000 | 16 | 1000 | 0.20% | 2 |
| langfang | 15000 | 1 | 1000 | 6.44% | 253 |
| langfang | 15000 | 16 | 1000 | 0.20% | 1 |
| langfang | 20000 | 1 | 1000 | 7.06% | 186 |
| langfang | 20000 | 16 | 1000 | 1.44% | 11 |
| langfang | 25000 | 1 | 1000 | 6.55% | 324 |
| langfang | 25000 | 16 | 1000 | 1.15% | 67 |
| langfang | 30000 | 1 | 1000 | 7.31% | 312 |
| langfang | 30000 | 16 | 1000 | 1.96% | 50 |
| langfang | 35000 | 1 | 1000 | 6.89% | 154 |
| langfang | 35000 | 16 | 1000 | 0.33% | 42 |
| langfang | 40000 | 1 | 1000 | 9.62% | 245 |
| langfang | 40000 | 16 | 1000 | 0.73% | 6 |

![VQAv2 checkpoint曲线](../.output/training_reports/v0_three_runs_20261109T0225Z/figures/vqav2_checkpoints.png)

### 评测解读
这是固定1000题、单个噪声seed的描述性曲线，没有多seed误差条；不把小幅分差当显著提升。
- langfang，1步采样：40k为9.62%，曲线内最高为9.62%（40000步checkpoint）；40k空答案245/1000，非有限状态0。最高点只是同一probe的事后观察，不是独立模型选择测试。
- langfang，16步采样：40k为0.73%，曲线内最高为1.96%（30000步checkpoint）；40k空答案6/1000，非有限状态0。最高点只是同一probe的事后观察，不是独立模型选择测试。
- aidc，1步采样：40k为9.75%，曲线内最高为11.71%（15000步checkpoint）；40k空答案195/1000，非有限状态0。最高点只是同一probe的事后观察，不是独立模型选择测试。
- aidc，16步采样：40k为0.68%，曲线内最高为2.90%（35000步checkpoint）；40k空答案5/1000，非有限状态0。最高点只是同一probe的事后观察，不是独立模型选择测试。
- 额外GT文本重建对照（已提供真实答案，绝非VQA分数）：独立答案编码→解码精确重建88.7%，参考caption编码→解码为99.8%。存在编码/解码兼容性差异；但该对照不等于已定位全部生成性能问题。

已完成 32/32 个checkpoint×采样步数评测；未完成的组合不补零。

## 证据与口径
- 每组原始 `log.jsonl`、`validation.jsonl`、`config.json`、`gpu.csv`、holdout及SHA256：`.output/training_reports/v0_three_runs_20261109T0225Z`。
- 逐checkpoint原始评测、权重文件SHA256与容器/冻结代码身份：`.output/evaluation/vqav2_cluster_checkpoints_20261109`；同名checkpoint按训练任务分别存放。
- `train_curves.csv`、`validation_curves.csv`、`summary.csv`可导入表格软件复画；缺失评测不记成0。
- validation 为训练前固定留出的loss验证；图中VQA性能来自独立固定1000题生成评测，两者不可互换。
- `last_step_seconds`为各rank单步时间最大值；`sec_per_step`是累计均值且扣除validation，不等于纯GPU计算时间。
- 性能图步时显示范围0–20秒、累计均值0–10秒，超范围数据仍保留在原始JSONL；不据此声称没有长尾。
- 各图同时保存PNG（汇报插图）和SVG（矢量）；未改动训练配置或运行中的程序。
