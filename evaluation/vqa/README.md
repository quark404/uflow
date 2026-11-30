# VQA 评测框架与使用手册

本目录负责 `uflow` 的图像问答（VQA）与多模态理解评测，采用“核心引擎 + 独立 Benchmark 插件”分层设计。历史评测分析报告统一归档至 `docs/.report/<date>/<run-id>/`。

## 1. 目录架构

```text
evaluation/vqa/
├── core/              # 引擎：base / registry / runner / sweep / cluster / manifest / release / metrics / probes
├── benchmarks/        # 14 项独立单图 Benchmark 插件（一基准一模块，详见 §2）
├── configs/           # 推理与路径配置（uflow.yaml / juice_release.yaml / environment.yaml）
├── analysis/          # 配对 bootstrap 对比（compare.py）、checkpoint 趋势与 Head/CFG 诊断
├── scripts/           # 单卡顺序批量脚本（run_batch.sh）
├── native_probes.py   # 新增原生题集离线冻结（不过滤长题）
├── run.py             # 统一本地/多节点 CLI：python -m evaluation.vqa.run
└── submit.py          # 独立 VQA 集群预检与冻结提交
```

## 2. 已接入基准（14 项）与套餐

原 11 集默认根目录（须含 `TRANSFER_COMPLETED.json`）：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1/`。

| `--bench` 名称 | Split | 题数 | 核心指标 | 模块 (`benchmarks/`) |
| :--- | :--- | ---: | :--- | :--- |
| `vqav2_n1000` | val2014 固定子集 | 1,000 | VQA soft accuracy | `vqav2_n1000.py` |
| `okvqa` | val2014 | 5,028 | VQA soft accuracy | `okvqa.py` |
| `vizwiz` | val | 4,272 | VQA soft accuracy | `vizwiz.py` |
| `pope` | random / popular / adv | 9,000 | Acc, P / R / F1 | `pope.py` |
| `mme` | test | 2,374 | MME-P, MME-C | `mme.py` |
| `gqa` | testdev-balanced | 12,578 | Accuracy | `gqa.py` |
| `mmbench` | English dev | 3,837 | Letter accuracy | `mmbench.py` |
| `ai2d` | test | 3,084 | Letter accuracy | `ai2d.py` |
| `mmmu` | 30 学科 val (单图) | 622 | Letter accuracy | `mmmu.py` |
| `scienceqa_img` | test (有图) | 1,714 | Letter accuracy | `scienceqa_img.py` |
| `realworldqa` | test (MCQ) | 427 | Letter accuracy | `realworldqa.py` |
| `robospatial_home` | compat / config / context | 350 | 二元 Acc + Context 掩码命中率 | `robospatial_home.py` |
| `whatsup` | Controlled A/B, COCO, VG | 4,958 | 选项 Acc（分来源与空间关系） | `whatsup.py` |
| `mmstar` | val (6 大能力类) | 1,500 | 严格选项字母 Acc | `mmstar.py` |

| `--suite` 套餐 | 题数（全长度题单） | 包含基准 |
| :--- | ---: | :--- |
| `quick` | 1,777 | `vqav2_n1000`, `realworldqa`, `robospatial_home` |
| `spatial` | 5,735 | `robospatial_home`, `whatsup`, `realworldqa` |
| `paper_core` | 23,446 (23,938) | `vqav2_n1000`, `mmstar`, `pope`, `mme`, `mmbench`, `robospatial_home`, `whatsup`, `realworldqa` |
| `full` | 50,744 (51,791) | 全部 14 集（注：`--bench all` 仅选旧 11 集） |

- **特殊基准口径**：
  - `robospatial_home`：整图缩放不中心裁剪；Context 按预测点落入参考掩码比例计分（不参与二元 McNemar），汇总报原生三组与等权总分。
  - `whatsup`：支持选项编号或完整文本；分报 `per_category`、`per_group`（单列 `controlled_ab` 820 题、`coco`、`vg`）与 `per_relation`。
  - `mmstar`：保留原题与选项不从答案文本猜字母；配合默认画布分桶可保留完整长题。

### 冻结原生与全长度题单

```bash
# 新增 3 集原生题单冻结（写独立可写目录，默认 --new-probe-root=evaluation/.result/vqa/prepared/phase2_v1）
python -m evaluation.vqa.core.probes --bench robospatial_home --src "$ROBOSPATIAL_LMDB" --out "$NATIVE_PROBES"
python -m evaluation.vqa.core.probes --bench whatsup --src "$WHATSUP_LMDB" --out "$NATIVE_PROBES"
python -m evaluation.vqa.core.probes --bench mmstar --src "$MMSTAR_PARQUET" --out "$NATIVE_PROBES"

# 重建全长度题单（--full 不过滤长题，用于 MMBench / ScienceQA / AI2D / MMMU / OK-VQA / VizWiz / RealWorldQA）
python -m evaluation.vqa.core.probes --bench mmbench --src "$RAW/MMBench/en" --out "$FULL_PROBES" --full
python -m evaluation.vqa.run --checkpoint <ckpt> --suite full --full-probe-root "$FULL_PROBES" --new-probe-root "$NATIVE_PROBES"
```

`--full-probe-root` 缺少新版题单时不回退旧版；MMMU（805/900 单图 MCQ）与 RealWorldQA（427/765 MCQ）未覆盖原因单列于 `protocol_scope`。

## 3. 运行、续评、扫表与集群提交

必须显式传入 `--checkpoint`（使用 `ParallelTextHead` 解码，无需 pixel decoder；单卡/多卡按 128 题工作块独立跑常驻 worker，不用 DDP/NCCL）。日常集群快捷包装见 [scripts/launch/README.md](../../scripts/launch/README.md#4-vqa-四项评测)。

```bash
# 1. 本地预检与多卡评测（默认仅 vqav2_n1000；--gpus auto 用全部可见卡）
python -m evaluation.vqa.run --checkpoint <ckpt> --bench all --dry-run
python -m evaluation.vqa.run --checkpoint <ckpt> --bench all --weights ema_fast --gpus auto --run-dir /path/to/new-results

# 2. 中断续评 / 多节点（每节点设 NODE_RANK=0..N-1，共享目录推理完后单节点 --stage score 评分）
python -m evaluation.vqa.run --checkpoint <ckpt> --bench all --run-dir /path/to/results --gpus 0,1 --resume
python -m evaluation.vqa.run --checkpoint <ckpt> --bench all --run-dir /shared/res --gpus auto --num-nodes 2 --stage infer --attempt-id first
python -m evaluation.vqa.run --run-dir /shared/res --stage score

# 3. 多 checkpoint 常驻 GPU 扫表（兼容的冻结编码器/Head 只加载一次；也支持 --checkpoints-file）
python -m evaluation.vqa.run --suite quick --new-probe-root "$NATIVE_PROBES" \
  --checkpoint step5k=<ckpt_5k> --checkpoint step15k=<ckpt_15k> --run-dir /path/to/new-sweep --gpus auto

# 4. 集群预检与提交（--queue 支持 h20 / h20-bj / 5090 / 5090-bj 或全名；5090 默认镜像 starvla-robotwin:20260806）
python -m evaluation.vqa.submit --dry-run --queue h20 --nodes 1 --gpus-per-node 2 \
  --run-name my-quick-eval --suite quick --new-probe-root "$NATIVE_PROBES" --stage-probes --checkpoint /horizon-bucket/<ckpt>
python -m evaluation.vqa.submit --execute ~/uflow-operations/my-quick-eval

# 5. 发布模型对照（JUICE-2B-SigLIP2-Base 需搭配 environment.yaml 的外部 text_head）与单卡顺序脚本
python -m evaluation.vqa.run --config evaluation/vqa/configs/juice_release.yaml \
  --checkpoint /horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/language_reference/JUICE-2B-SigLIP2-Base_ea2ac702 \
  --bench vqav2_n1000 --weights ema_fast --batch 16
bash evaluation/vqa/scripts/run_batch.sh --checkpoint <ckpt1> --checkpoint <ckpt2> --bench vqav2_n1000 --result-root /path/to/res

# 6. 同题配对对比（2,000 次图像聚类 bootstrap + 二元 McNemar；跨协议须加 --allow-protocol-diff）
python -m evaluation.vqa.analysis.compare /results/model-a /results/model-b --bench vqav2_n1000,ai2d --output-dir /results/paired-a-vs-b
```

- **续评与多节点约束**：旧 attempt 须完全退出后再启动新 `--attempt-id`；续评保持相同 benchmark、模型、batch 与协议，只补缺块、遇身份冲突直接报错。集群结果目录 `/job_data/uflow/vqa/<run_name>` 须多节点共享可写；`--stage-probes` 仅打包本地新增题单，旧 Bucket 题单只读引用。

## 4. 推理协议与输出契约

- **采样与 RNG**：默认 `ema_fast`、16 步、seed `0`；`language_protocol=pre` 启用 question-only 前缀 + time-swap CFG 3（旧权重回退 `separate_v1` / CFG 1）。默认 `per_question_v1` 按 `(seed, benchmark, question_id)` 独立生噪，`--batch`（默认 4）做真合批（改 batch 或跨架构可能因 BF16/SDPA 内核差异不逐位一致；复现旧收据用 `--rng-mode legacy_batch_offset`）。
- **画布分桶（仅 joint-QA）**：
  - `--canvas-policy bucket`（默认，桶边界 `128,256,512,768,1024`，超长题可用 `--canvas-auto-extend` 向上取 64 倍数）。
  - `--canvas-policy fixed:768`（全固定 768 槽，超长报错）；`--canvas-policy legacy_128`（复现原 128 槽裁短行为与旧 RNG）。
- **VQAv2 短答提示**：默认发送原问题（去掉末尾短答后缀）；复现历史短答口径加 `--append-short-answer`（不可混比两种口径）。
- **输出目录与文件**：`--run-dir` > `--result-root` > `UFLOW_EVAL_RESULT_ROOT` > `evaluation/.result/vqa/`（严禁写回 Bucket）。目录内含 `run.json`（冻结 `eval_identity` + `model_identity`）、`attempts/`、`chunks/`、`answers/<bench>.jsonl`、`records/<bench>.jsonl`、`metrics/<bench>.json`、`summary.json`（全部完成才写 `COMPLETED.json`）。`accuracy` / `full_set_accuracy` 保持 0–1 小数，`*_percent` 为百分数；MME 保持原分值不换算。

## 5. 开发规范：接入新 Benchmark

遵循 `.agent/instructions/engineering.md`：

1. 在 `evaluation/vqa/benchmarks/<new_bench>.py` 继承 `BaseBenchmark` 并用 `@register_benchmark("<new_bench>")` 注册，提供 `order` 与 `definition`，按需覆写 `load_probes`、`format_prompt`、`compute_metrics`、`summary_value` / `format_metrics`（需外部标注时设 `requires_annotations = True`）。
2. 插件不自行计算哈希或管理 GPU 分片（统一由 runner 冻结与校验）。
3. 在 `tests/evaluation/vqa/` 补充离线纯内存单测（Prompt 与计分）：
   ```bash
   CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
     python -m unittest discover -s tests/evaluation/vqa -t .
   ```