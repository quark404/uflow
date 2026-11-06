# 训练数据选择

整理日期：2026-11-05。本页保留配方与验收结论，不查询或推断当前集群任务状态。历史提交、失败原因和运行路径完整保留在 [历史台账](TRAINING_HISTORY.md)。

## 数据配方

基础四源为 VQAv2、GQA Balanced、TextVQA、A-OKVQA；五源在此基础上加入 Robo2VLM，不是 RoboVQA。

| 配方 | 图文选择 | 轨迹选择 | 用途 |
|---|---|---|---|
| D00 | ALLaVA caption 有界采样 | 无 | 早期小主干流程检查 |
| D01 | 基础四源，有界 QA | 无 | VQA debug |
| D02 | 基础四源，每源 1,024 QA | ABC 一条固定英文轨迹、七任务 | 有界混训性能检查 |
| D03 | 基础四源全 train 候选 | ABC 全 train、英文 WAM、七任务 | 历史全量混训 |
| D04 | 五源全 train 候选，源标注 2,116,448 QA | ABC 106,165 条 train、七任务 | 历史全量混训基线 |
| 独立 Stage 1 | 四组 caption＋Cambrian QA | 无 | 纯图文预训练；未完成全量训练接入 |

新增登记不等于选入训练；D04 不包含新增 Cambrian、扩展 VQA 或 caption。Stage 1 独立入口见 [stage1/README.md](stage1/README.md)，不是 D04 的扩展别名。

## 混训比例与任务规则

- D02–D04 的 VQA:trajectory 目标比例为 1:1，同大小 microbatch 交替。
- VQA 域内按来源等权；D04 在全部样本中的目标比例为通用 VQA 40%、Robo2VLM 10%、ABC 50%。
- ABC 的 `action_policy`、`goal_prediction`、`world_model`、`joint_va`、`joint_la`、`joint_lv`、`joint_lva` 各权重 1，不按窗口库存比例抽样。
- 使用有放回抽样；step×global batch 是累计曝光，不是唯一样本数或完整 epoch。
- ABC 使用主视角 `top`、224×224、H16、stride 1；语言联合窗口受英文段约束，动作使用 HWM affine 后补零到 32 维。其他来源不照搬 ABC 时间对齐。
- 全候选仍在启动时过滤；`train_dataset_samples=0` 不代表已看完全集，不保存筛选后的样本列表。

## 2026-11-03数据接入验收

| 验收 | 结论 | 范围限制 |
|---|---|---|
| 九套独立图文数据短训 | SAT、InfoVQA、Docmatix、COCO caption、BLIP3o Short/Long/JourneyDB、PixelProse、Cambrian QA 各完成 20 步 | 每套候选池 1k；SAT 曝光 20 条，其余曝光 80 条；不是遍历全集 |
| bucket VQA＋caption 混训 | 五源 VQA＋SAT、InfoVQA、单图 Docmatix、COCO caption、BLIP3o Short，micro4 完成 100 步 | 每源 256 候选、累计曝光 400 条；无轨迹、无 checkpoint，非分布式验收 |
| Cambrian COCO 增量 | 1k/20 步和旧四源联合加载通过 | 不是统一 65 片全量训练或 VQA＋轨迹 GPU 验收 |
| VisualWebInstruct / RoboPoint | 未通过 1k 短训要求 | 前者现行过滤只保留 175 条，后者准备超时 |

配置、分片与运行证据查 [processing_info.json](processing_info.json) 的 `dataset_1k_training_v1`、`bucket_vqa_caption_smoke_20261103`、`coco_qa_train_v1`。历史吞吐和提交状态只查 [历史台账](TRAINING_HISTORY.md)，不使用今天的 YAML 反推历史运行。

## 维护约定

改变来源、split、预算、比例或任务规则时新增配方；每次提交保存实际配置、代码版本、镜像及证据路径。历史快照不改写，未核实的任务不标为完成。5090 专属配方与运行说明放 `../submit_config/5090/`，不在本页维护硬件实验流水账。
