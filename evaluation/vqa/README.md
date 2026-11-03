# VQA 评测

**评测集合、split、probe 构造与评分算法对齐用户指定的 [JUICE EVAL_VQA.md](https://github.com/Ced3-han/JUICE-Code/blob/7e5da82244b7420169ebd97fb869e3ce32b8bd0b/docs/EVAL_VQA.md)。只适配 uflow 的 checkpoint、独立问题/答案协议和本地环境，不将原论文成绩当作我们的成绩。**

参考固定到 commit `7e5da82244b7420169ebd97fb869e3ce32b8bd0b`。现有 `juice/eval/vqa_probes.py` 和 `scripts/eval/score_vqa.py` 已与该版本逐字比较一致，本目录复用它们，不另造评分标准。

## 评测集合

`all` 是下表前11项；test-dev单独生成提交文件，不计算本地分数。

| `--bench` | Split | 原始题数 → 参考 probe 数 | 参考分片 | 指标 |
|---|---|---:|---|---|
| `vqav2_n1000` | val2014，固定1000题子集 | 1,000 → 1,000 | 1000 | VQA soft accuracy |
| `okvqa` | val2014 | 5,046 → 5,028 | 1257×4 | VQA soft accuracy |
| `vizwiz` | val | 4,319 → 4,272 | 1068×4 | VQA soft accuracy |
| `pope` | COCO random＋popular＋adversarial | 9,000 → 9,000 | 2250×4 | accuracy；另报分组precision/recall/F1 |
| `mme` | test | 2,374 → 2,374 | 594/594/593/593 | MME-P、MME-C |
| `gqa` | testdev-balanced | 12,578 → 12,578 | 3145/3145/3144/3144 | accuracy |
| `mmbench` | English dev | 4,329 → 3,837 | 960/959/959/959 | letter accuracy |
| `ai2d` | test | 3,088 → 3,084 | 771×4 | letter accuracy |
| `mmmu` | 30学科 validation | 900 → 622 | 156/156/155/155 | letter accuracy |
| `scienceqa_img` | test，有图题目 | 2,017 → 1,714 | 429/429/428/428 | letter accuracy |
| `realworldqa` | test，多选题 | 765 → 427 | 107/107/107/106 | letter accuracy |
| `vqav2_testdev` | test-dev2015 | 107,394 → 107,394 | 26849/26849/26848/26848 | EvalAI提交，无公开本地答案 |

这些是**参考版本的数量，不是已经下载或已评测的数量**。默认整套准备要求数量一致；实际数量和drop原因写入每套probe的完成报告。短答保留参考版本的8-token筛选、128-slot probe和固定题目顺序；MMMU多图、RealWorldQA无选项等仍按参考规则排除，不拼图取首图。

## 数据与环境

配置唯一入口为 [`environment.yaml`](environment.yaml)。`source_root` 是独立的官方验证/测试原始文件根目录，**不是我们的训练LMDB目录**。当前配置只规划该位置，不表示下面数据已经齐备。可改成已发布的只读bucket评测目录，但不能用train替代缺失的test/validation。

| 来源 | `source_root` 下的目录 | 所需文件 |
|---|---|---|
| VQAv2 官方下载 | `vqav2/` | val2014问题＋标注；test-dev2015与test2015问题 |
| COCO 官方图像 | `coco/{val2014,val2017,test2015}/` | 对应原始图片；val2017用于固定n1000选择 |
| `lmms-lab/OK-VQA` | `OK-VQA/data/` | `val2014-*.parquet` |
| `lmms-lab/VizWiz-VQA` | `VizWiz-VQA/data/` | `val-*.parquet` |
| `RUCAIBox/POPE` | `POPE/output/coco/` | `coco_pope_{random,popular,adversarial}.json` |
| `lmms-lab/MME` | `MME/data/` | `test-*.parquet` |
| `lmms-lab/GQA` | `GQA/` | `testdev_balanced_{instructions,images}/*.parquet` |
| `lmms-lab/MMBench` | `MMBench/en/` | `dev-*.parquet` |
| `lmms-lab/ai2d` | `ai2d/data/` | `test-*.parquet` |
| `MMMU/MMMU` | `MMMU/<Subject>/` | 30学科的`validation-*.parquet` |
| `lmms-lab/ScienceQA` | `ScienceQA/ScienceQA-IMG/` | `test-*.parquet` |
| `lmms-lab/RealWorldQA` | `RealWorldQA/data/` | `test-*.parquet` |

官方/Hugging Face入口与原始文件SHA256见参考MD第3、9节。行号作为题目ID的集合尤其要保持文件版本。**数量匹配不证明SHA256匹配**：本次不自动下载、校验整套大文件，也不把新版HF重定向包声称为原论文同一份文件；报告明确保留`source_sha256_verified=false`。

正式汇报成绩前还需核对训练来源中的评测图像ID和近重复重叠；采用官方split不等于跨来源已完成隔离。

本地使用已有`juice`环境，不升级Torch、Transformers或重建Conda。默认直接读取自有bucket中的Flan-T5-small、SigLIP2及已有512D文本readout；输入只读，Hugging Face离线模式开启，临时文件和缓存写结果区。缺少依赖时由doctor报告，不在训练/评测运行中联网补包。

## 从准备到结果

从uflow根目录运行：

```bash
conda activate juice
python -m evaluation.vqa.suite doctor \
  --out evaluation/.result/vqa/v1/environment.json
python -m evaluation.vqa.suite prepare --bench all --dry-run
```

doctor只检查依赖和路径，不初始化GPU、不启动模型推理。先准备好独立验证/测试文件，在私有配置里填写`source_root`和本次uflow `checkpoint`；默认checkpoint为`null`，不会自动挑一个旧模型替代。

```bash
python -m evaluation.vqa.suite prepare --config /path/to/private-eval.yaml --bench all
python -m evaluation.vqa.suite run --config /path/to/private-eval.yaml --bench all
python -m evaluation.vqa.suite score --config /path/to/private-eval.yaml --bench all
python -m evaluation.vqa.suite summary --config /path/to/private-eval.yaml --bench all
```

也可只选`--bench gqa`或`--bench gqa,mme,ai2d`。修改模型或推理参数后使用新的`output_root`，不覆盖既有结果。prepare不会修改源文件；COCO图片直接引用，parquet内图像按参考builder导出到结果区。

### 推理适配

| 项目 | 原参考模型 | 当前uflow默认 |
|---|---|---|
| 权重 | 导出模型目录 | 当前混训`.pt`，显式选EMA/model/EMA-fast |
| 语言条件 | 问题前缀＋答案窗口 | 问题与答案为独立序列，答案从目标槽0解码 |
| 图像预处理 | 原导出模型的缩放/中心裁剪 | 与当前混训一致的224×224直接缩放 |
| 步数 | 16 | 16 |
| CFG | 3 | 1；当前独立条件协议不套用未训练/验证的CFG分支 |
| Batch | 128 | 4，先适配当前完整骨干显存 |
| 精度 | TF32/FP32 | CUDA BF16；CPU FP32 |
| 随机种子 | seed＋batch起始位置 | 同样按起始位置重置，支持分片内按batch拆分 |

保留checkpoint实际文本画布和答案窗口，不为评测改变训练配置。V/L/A骨干保持完整，VQA只生成L；必须有兼容的文本head。GPU随机数/精度、条件协议与原模型不同，**不承诺A100论文结果逐位复现**。评测不会因科学符号或T5的UNK额外丢题；超过实际画布则明确报错，不悄悄截断问题或使用参考答案。轨迹的英文/UNK限制与训练过滤保持不变。

单分片及拆分示例：

```bash
python -m evaluation.vqa.run --checkpoint /models/uflow.pt \
  --text-head /models/text_head --probe /results/probes/gqa/probe_shard0.json \
  --out evaluation/.result/vqa/run_name/answers/gqa/shard0.json --batch 4 --steps 16
# 拆同一分片：分别加 --max-batches N 和 --skip-batches N，输出为不同的part文件。
```

评分要求所有分片/part完整覆盖且无重复；验证probe哈希、模型/head/seed/batch/精度一致。GQA、POPE沿用重复单参考答案的精确匹配；MME按图像对计算accuracy+；多选题沿用A–I及选项文本解析。准确率类结果均额外提供`full_set_accuracy`，将参考drop计为错误；MME保留原分数定义。

## test-dev与结果位置

先对`vqav2_testdev`单独prepare、run，再生成完整test2015提交文件：

```bash
python -m evaluation.vqa.submission \
  --answers evaluation/.result/vqa/run_name/answers/vqav2_testdev/shard*.json \
  --questions /datasets/vqav2 \
  --out evaluation/.result/vqa/run_name/submission.json
```

全部107,394个test-dev题目必须有答案；完整提交包含447,793个test2015题目，非test-dev答案为空。之后由用户提交EvalAI，不自动上传，不伪造本地test-dev分数。

**所有标准结果放在`evaluation/.result/vqa/<版本或run>/`，Git已忽略整个`.result`。** 本机`.result`软链接到JFS，不占home的大量空间；新机器可同样链接到可写盘或`/job_data`。不上传JSON结果、probe、图片缓存或临时文件到GitLab，不把结果写进bucket。

结果分为`probes/`、`answers/`、`metrics/`、`summary.json`和环境报告。缺少成绩时汇总标记`not_scored`，不填0冒充已评测。仿真结果放同一隐藏结果根目录的`simulation/`，仍与VQA完全分开。
