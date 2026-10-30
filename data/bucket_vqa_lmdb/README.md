# 原生 VQA LMDB 接入

本目录维护 bucket VQA 的只读接口和 CPU 抽查命令。数据规模见[项目数据汇总](../../README.md#数据概况汇报口径)，路径见[来源登记表](../dataset_info.json)，实际训练选择见[训练数据台账](../TRAINING_DATASETS.md)；加载支持不等于选入训练。

## 读取契约

不复制原始数据、不转 tar、不向 bucket 写锁、缓存或临时文件；不依赖 HWM 安装。

```text
<dataset>/<split>/
  COMPLETED.json
  index/data.mdb
  meta/data.mdb
  labels/data.mdb
  image/data.mdb
```

| 库 | 内容 |
|---|---|
| `index` | 数字字符串键 → uuid、步数、任务名和来源 split |
| `labels` | `<uuid>/question_answer` → timestep 0 的多组问答；同图不同问题保留为不同样本 |
| `meta` | 相机、图像形状和原始标注；多帧来源另含原帧索引 |
| `image` | `<uuid>/<camera>/0` → pickle 包装的编码图片，不是直接的 JPEG bytes |

支持 `grouped_image_vqa_v2`、`single_image_vqa_v1`、`reference_vqa` 的已核实单步布局；未知多步布局拒绝猜测。Reader 禁止 pickle 全局对象，缺键或损坏明确报错。完成标记核对来源、split、格式和文件大小，不等于全量 SHA256 或媒体验收。

## 来源与图像策略

- VQAv2、GQA、TextVQA、A-OKVQA、Robo2VLM 使用单图问答；选择题保留选项和答案文本。
- RefCOCO 保留 0–1000 框坐标文本；NLVR2 的源图已含左右画面，缩放完整图片，不做中心裁剪。
- RoboVQA 是多帧数据，检查工具可按原时间索引拼图，不能静默丢帧；**当前混训不接入 RoboVQA**，拼图也不等价于原生视频训练。
- RoboSpatial-Home、WhatsUp 只作评估候选。非 train 或标记 evaluation-only 的来源不能进入训练适配器。

一般图文检查以 `Question: ... Answer: ...` 编码，保留答案 token 边界；当前混训则分别编码问题条件与答案目标，额外执行英文、unknown token 和长度筛选。两条路径共用底层只读适配器，不混淆文本监督格式。

## CPU 抽查

`load_joint.yaml` 是历史八来源检查配置：每源 256 条合格 QA，共 2,048 条，`text_canvas=256`、答案窗口 64；其中包含多帧来源，**不是当前三模态训练配方**。

```bash
conda activate juice
CUDA_VISIBLE_DEVICES='' python -m data.bucket_vqa_lmdb.inspect_sources --episodes-per-split 8
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  python -m data.bucket_vqa_lmdb.check_loading --images-per-dataset 0 --batches 32
```

第一条命令抽查登记来源的已完成分区，第二条检查配置选出的 QA 张量和 worker 加载。`--images-per-dataset 0` 指本次选中样本全部检查，不是完整数据集。默认只打印结果，不产生 home 下的日志；需要报告时追加：

```text
--report /jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/development/outputs/data-check/bucket-vqa.json
```

两个加载检查入口复用 `data/juice_pretrain_vqa/check_loading.py`，报告策略统一由 `scripts/data/reports.py` 管理，只允许写 JFS。CPU 抽查不训练、不写源数据，也不能证明全集质量、评测无泄漏或 GPU 吞吐。

## 扩展规则

新增来源登记后仍需显式加入训练配方、确定过滤与采样权重。Cambrian 可读取已转换 LMDB；未来转换只写新位置，不覆盖 bucket。格式与接入要求统一见[数据接口](../../docs/DATA.md)，历史 VQA-only 短测结果只保留在训练数据台账及其 JFS 证据中。
