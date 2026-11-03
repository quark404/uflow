# 评测与可选兼容接口

当前主线是 VQA＋轨迹七任务混训。短测 loss 下降不等于任务质量达标；仓库尚未给出当前 uflow 的正式评测成绩。本文仅保留可用入口，不再混入旧模型发布表与论文分数。

## 当前验收层次

| 层次 | 检查内容 | 不能替代什么 |
|---|---|---|
| CPU 回归 | 数据适配、任务边界、归一化、损失与保存恢复 | CUDA、真实全量数据、集群通信 |
| 容器短测 | 依赖、真实编码器、BF16 前后向、AdamW | 完整模型显存与跨节点通信 |
| 本地全量任务池短训 | 来源与七任务曝光、loss 有限、整步时间、显存 | 遍历完整 epoch、模型收敛 |
| 固定验证集 | VQA 答案、动作误差与视觉生成分别评价 | 仅看混合总 loss 的替代结论 |

训练性能见 [性能报告](../TRAINING_PERFORMANCE.md)，数据隔离及版本见 [数据台账](../data/TRAINING_DATASETS.md)。验证集必须与训练来源及近重复样本隔离。

## 独立评测目录

新评测入口统一放在 [`evaluation/`](../evaluation/README.md)，不混入训练代码或 `tests/`：

| 路线 | 入口 | 指标与当前边界 |
|---|---|---|
| 仿真闭环 | `evaluation/simulation/` | 先接RoboTwin；模型服务、主视角客户端、外部驱动桥接与成功率汇总，尚未启动真实仿真 |
| 通用VQA | `evaluation/vqa/` | 当前混训`.pt`＋独立文本head；问题/答案分离，复用既有benchmark scorer |

VQA集合固定对齐指定JUICE文档的11项benchmark，加VQAv2 test-dev提交。完整说明与配置见 [`evaluation/vqa/README.md`](../evaluation/vqa/README.md)；标准结果JSON放Git忽略的`evaluation/.result/`，本机实际存储在JFS。

模型服务与仿真环境可以运行在不同机器。动作反归一化使用checkpoint中对应训练来源的参数，不用ABC参数替代RoboTwin或LIBERO。环境依赖、任务配置、seed和结果收据在评测机器进一步确认；详细契约和命令只维护在独立目录README。

## VQA

依赖使用 `.[eval]`。当前混训checkpoint使用 `evaluation.vqa.run --checkpoint ... --text-head ...`。下面保留的旧兼容接口读取带文本readout的导出目录，不直接接受`.pt`，不要混用两种语言条件协议。

```bash
python -m scripts.eval.build_vqa_probes --bench gqa --src /data/GQA --out /jfs-public/your-run/probes
python -m scripts.eval.run_vqa --model /models/exported-model \
  --probe /jfs-public/your-run/probes/gqa/probe_shard0.json \
  --out /jfs-public/your-run/answers/shard0.json
python -m scripts.eval.score_vqa --bench gqa --probe-dir /jfs-public/your-run/probes/gqa \
  --answers /jfs-public/your-run/answers/shard0.json --out /jfs-public/your-run/metrics.json
```

多分片必须全部推理后统一评分；不能只把一个分片的得分当成全量结果。`build_vqa_probes --help` 列出支持的 benchmark；各来源字段由 `juice/eval/vqa_probes.py` 中的适配器定义。输入为原始官方文件/对应 parquet，并非训练 LMDB。

| 常见来源 | `--src` 内容 | 额外输入 |
|---|---|---|
| VQAv2 | 官方问题、答案文件 | COCO 图片目录 `--images` |
| GQA | `testdev_balanced_instructions/`、`testdev_balanced_images/` | 图片在 parquet 中 |
| OK-VQA、POPE | 对应标注/parquet | COCO 图片目录 `--images` |
| VizWiz、MME、MMBench、AI2D、MMMU、ScienceQA-IMG、RealWorldQA | 对应评估 split 的 parquet | 以各适配器要求为准 |

多选题提示与输出格式必须保持评测器约定，问题中使用 `Please answer with the option's letter from the given choices directly.`。VQAv2 test-dev 的结果打包入口为 `scripts.eval.vqav2_testdev_submission`，最终成绩由外部评测服务给出。

## 图像生成

接口要求导出模型及对应图像 decoder，不等同于训练时只加载视觉 encoder。

```bash
python -m scripts.eval.generate_t2i_bench --benchmark geneval --model /models/exported-model \
  --prompts /data/geneval/prompts/evaluation_metadata.jsonl --out /jfs-public/your-run/geneval
python -m scripts.eval.generate_t2i_bench --benchmark dpg --model /models/exported-model \
  --prompts /data/ELLA/dpg_bench/dpg_bench.csv --out /jfs-public/your-run/dpg
```

`--num-shards` 与 `--shard` 控制独立进程的分片。生成结果还需官方 GenEval / DPG-Bench scorer 评分；scorer 使用独立环境，不向训练环境混装其依赖。提示文件版本、采样步数、guidance、随机种子与导出权重类型应随结果记录。

## 可选规划接口

JMaze / VSP 是保留的兼容实验，不是 ABC 机器人轨迹任务；默认不参与当前混训。

| 操作 | 入口 |
|---|---|
| 生成数据 | `scripts.data.make_jmaze_data`、`scripts.data.make_vsp_data` |
| 模型训练 | `configs/train/jmaze_siglip2.yaml`、`jmaze_dino.yaml`、`vsp_siglip2.yaml` |
| 训练任务 readout | `scripts.train.train_task_head`＋`configs/train/task_head_*.yaml` |
| 导出模型＋任务头 | `scripts.export_planning --checkpoint ... --task-head ... --preset jmaze --out ...` |
| 评测 | `scripts.eval.run_jmaze --model ... --puzzles ... --out ...`、`scripts.eval.run_vsp --model ... --vsp-maps ... --out ...` |
| 单题推理 | `scripts.inference.plan` |

参数以各入口 `--help` 为准；所有输出显式放到 JFS，输入保持只读。没有发布当前 uflow 的规划微调权重，也不保留旧模型成绩作为当前结果。

## 许可与维护

第三方数据、模型和评测工具的许可仍统一保留在 [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md)。本页只维护接口、前置条件与验收边界；新评测结果必须附数据版本、模型版本及 JFS 证据。
