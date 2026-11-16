# VQA 评测

**11 项单图 benchmark，默认从自己的 bucket 读取。VQAv2 只使用固定 `vqav2_n1000`，不跑完整 validation、test 或 test-dev。**

## 目录职责

| 位置 | 用途 |
|---|---|
| `benchmark/registry.py` | benchmark、划分、题数和指标 |
| `benchmark/probes.py`、`benchmark/score.py` | 原始数据整理为 probe、对预测结果计分 |
| `run/` | `python -m evaluation.vqa.run` 主入口、模型推理与多 benchmark 编排 |
| `analysis/` | 多 checkpoint 评测与 guidance 消融，不是默认入口 |
| `environment.yaml`、`run/uflow.yaml` | 数据/编码器路径和默认推理参数 |

## 1. 数据与模型

统一数据版本：

```text
/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1/
  probes/<benchmark>/      固定分片、参考答案、过滤记录；部分集合的图片也在这里
  images/                  VQAv2 n1000 图片
  raw/                     其余十项原始来源文件及共享 COCO 图片
  MANIFEST.json            来源 revision、原始/发布 probe 哈希、题数
  TRANSFER_COMPLETED.json  发布完成标记、逐文件 SHA256 与读回校验记录
```

已发布，**只有完成标记存在才可使用**。共 **43,936 题、19,588 张被引用的不同图片、约 9.70 GiB**；逐文件读回核对 SHA256，题目、答案与分片顺序保持不变。图片路径相对上述根目录，不依赖 JFS；全套原生入口的输入检查已通过。旧的 `vqav2/val2014_n1000_v1/` 保留不变。

| `--bench` | split | 题数 | 指标 |
|---|---|---:|---|
| `vqav2_n1000` | val2014 固定子集 | 1,000 | VQA soft accuracy |
| `okvqa` | val2014 | 5,028 | VQA soft accuracy |
| `vizwiz` | val | 4,272 | VQA soft accuracy |
| `pope` | random/popular/adversarial | 9,000 | accuracy、三组 precision/recall/F1 |
| `mme` | test | 2,374 | MME-P、MME-C |
| `gqa` | testdev-balanced | 12,578 | accuracy |
| `mmbench` | English dev | 3,837 | letter accuracy |
| `ai2d` | test | 3,084 | letter accuracy |
| `mmmu` | 30 学科 validation，单图多选 | 622 | letter accuracy |
| `scienceqa_img` | test，有图题 | 1,714 | letter accuracy |
| `realworldqa` | test，多选题 | 427 | letter accuracy |

数据与过滤规则固定参考 JUICE commit `7e5da82244b7420169ebd97fb869e3ce32b8bd0b` 的 `docs/EVAL_VQA.md`。除参考文档未列源文件哈希的 MMMU 外，新增十项的源文件 SHA256 与该文档一致；MMMU 另固定下载 revision、核对 Hugging Face 文件哈希，并通过 30 学科及 622 题检查，不声称与论文源文件逐字节一致。

`environment.yaml` 配置原始输入和共享编码器；`run/uflow.yaml` 配置原生模型推理。编码器及文本 head 都在 `/horizon-bucket/robot_lab/users/yaoting.huang-labs/` 下：`flan-t5-small/`、`siglip2-so400m-patch14-224/`、`JUICE-2B-SigLIP2/text_head/`。

**checkpoint 由调用方明确指定，不默认选取历史测试权重。** VQA 使用 `ParallelTextHead` 解码 T5 状态，不需要图像 pixel decoder。

## 2. 本地或集群运行

使用现有 `juice` 环境或已验证的镜像，不为评测重装 Torch。仓库根目录执行：

```bash
BUNDLE=/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1
test -f "$BUNDLE/TRANSFER_COMPLETED.json" || exit 1

python -m evaluation.vqa.run \
  --checkpoint /models/uflow/checkpoint.pt --bench all \
  --result-root /platform/export/output/vqa --dry-run
```

去掉 `--dry-run` 才加载模型、执行推理和评分。默认配置已使用上述 bucket 路径；不传 `--bench` 只跑 n1000，也可用 `--bench gqa,ai2d`。按实际空闲资源设置 `CUDA_VISIBLE_DEVICES`；支持 `--batch`、`--device`。

- 集群的 checkpoint 必须是容器可见、已经保存完成的文件；不要把开发机 JFS 模型路径直接带入集群。
- 换挂载位置时显式传 `--probe-root "$BUNDLE/probes" --image-root "$BUNDLE"`；编码器/head 路径在私有环境配置中修改。
- 默认 `ema_fast`、batch 4、16 步、seed 0。`language_protocol=pre` 用原联合 QA、
  question-only 前缀、time-swap CFG 3，从 prefix 偏移读出；未记录协议的旧 action
  checkpoint 仍用 `separate_v1`、CFG 1、目标槽 0，保留其画布及窗口，不套用新协议。
- 完整对齐说明见 `deployment/5090/optimization/LANGUAGE_ALIGNMENT.md`；
  复现历史结果必须显式指定当时的权重版本，不能拿新默认值直接比较。
- 评分检查全题覆盖、重复 ID、模型/协议和 probe 哈希。更改图片路径会改变 probe 哈希，旧 JFS 答案仍用原 probe 评分，不能混用新 bucket 收据。

`--dry-run` 只打印配置和命令，不检查实际输入、创建输出或占 GPU。实际运行会拒绝未发布完成的 bucket 输入。

同一训练的多个**已保存完成**的 checkpoint 可串行评测，编码器和文本 head 只加载一次：

```bash
CUDA_VISIBLE_DEVICES=<空闲单卡> python -m evaluation.vqa.analysis.checkpoints \
  --checkpoints /models/checkpoint_005000.pt /models/checkpoint_010000.pt \
  --result-root /results/new_checkpoint_trend --weights ema_fast --batch 32
```

保留逐题答案、连续状态是否有限、原始 token、EOS/PAD 概率及空答案原因；不删除空答案。`head_controls.json` 将真实答案编码后再解码，仅检查文本 head 是否兼容，**不是模型问答成绩**。单 checkpoint 原入口也支持 `--diagnostics-out /results/new_diagnostics.json`。对比权重时明确区分 `model`、`ema`、`ema_fast`；训练中的 validation loss 不等于 EMA 问答准确率。

## 3. 输出

结果根目录优先级：`--result-root` > `UFLOW_EVAL_RESULT_ROOT` > `evaluation/.result/vqa/`。本机默认结果区链接至 JFS，Git 已忽略；集群使用可导出的可写盘，**不写回 bucket、不覆盖历史结果**。

```text
<结果根>/<配置名>/<checkpoint名>/<UTC时间_随机ID>/
  run.json / run.log
  answers/<benchmark>/shard*.json
  metrics/<benchmark>.json
  summary.json
  COMPLETED.json 或 FAILED.json
  .runtime/
```

`accuracy × 100` 为百分数；过滤后的准确率和将过滤题计错的 `full_set_accuracy` 分开报告。MME 分数不与准确率直接平均。正式汇报前仍须检查评测图像与训练来源的重叠、近重复。

## 4. 已有真实结果

2026-11-08，本地 V0 训练的 5 个 checkpoint 均已统一 `model` 和慢 `ema` 完成单卡 n1000 评测，另补测 25k 快 EMA。原始答案与计分保留在 `.result/`，历史分析报告不再放此目录；后续分析写入 `docs/.report/`。真实答案/长度仅用于诊断，不计为正式问答成绩。

2026-11-04，同一固定 VQAv2 n1000：

| 模型 | VQA soft accuracy | 空答案 |
|---|---:|---:|
| 5090 自训 uflow 999M / 40k，EMA | 0.72% | 650 / 1,000 |
| 官方 JUICE-2B-SigLIP2 | 71.21% | 0 / 1,000 |

自训结果表明链路可执行，但模型效果未通过；尚不能断定低分仅由权重造成，训练/推理协议一致性仍需核查。两种模型使用各自协议，不是仅替换权重的消融。

官方模型固定 revision `2241ef196c357ec7c2d48cf6739e4a3c8cfd3af1`，使用上述固定版本官方源码：**batch 128、16 步、CFG 3、TF32、seed 0、前缀后的 12 槽答案窗口**。它不走当前原生 `.pt` 入口。改变 batch、分片会改变逐题噪声；官方离线缓存保留原始编码器配置，不能替换为修改后的 vision-only 配置。

真实收据保留在 `evaluation/.result/vqa/`：
- 自训 n1000：`uflow_999m_5090_40k/checkpoint_040000/20261104T081513Z_dd512635/`。
- 官方全套：`official_juice_siglip2_suite/20261104T090344Z/`；`run.json`、`jobs/` 记录固定源码、权重、推理命令和校验。全套仍在后台，进度读取 `summary.json`，不要把运行中的集合写成已完成。

## 5. 开发维护

| 职责 | 代码 |
|---|---|
| benchmark 清单、split、数量、指标 | `benchmark/registry.py` |
| 原始数据适配、问题格式、过滤 | `juice/eval/vqa_probes.py`、`benchmark/probes.py` |
| 原生推理与整套运行 | `run/uflow.py`、`run/__main__.py` |
| 覆盖/身份校验、评分、汇总 | `benchmark/score.py`、`run/suite.py`；复用 `scripts/eval/score_vqa.py` |

正常评测直接读已发布 probe，**不重新下载或构建**。只有修改适配器时才使用
`python -m evaluation.vqa.run.suite doctor` 或 `prepare`，原始输入默认取 bucket `raw/`，输出写新的可写目录。原始数据准备额外需要项目的 `eval` 依赖；统一版本不包含重建 n1000 所需的完整 COCO validation，n1000 直接复用现成 probe。原 `scripts/eval/` 保留导出模型兼容，独立 test-dev 入口不属于当前清单。

CPU 回归不占训练卡：

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m unittest tests.evaluation.vqa.test_vqa_benchmarks tests.evaluation.vqa.test_vqa_evaluation \
  tests.evaluation.vqa.test_vqa_probes tests.evaluation.vqa.test_vqa_scoring tests.model.test_text_head
```
