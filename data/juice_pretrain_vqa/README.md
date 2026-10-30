# Cambrian 数据整理与验收

核对日期：**2026-10-29**。**已下载的 17 个图像来源全部完成 LMDB 转换，不再是只有前三源完成。** 本页说明转换与验收；逐源数量和领域统一见 [数据总览](../../README.md#cambrian-vqa-扩展已落盘未加入当前训练)，实际训练选择见 [训练数据版本台账](../TRAINING_DATASETS.md)。

## 当前结论

| 范围 | 已落盘数量 | 当前用途 |
|---|---:|---|
| 16 个 train 格式来源 | 5,982,628 QA；1,434,318 个图像条目；约 140.13 GiB | 已登记，可读取；尚未加入现有 GPU 训练版本 |
| COCO review | 2,099,300 QA；119,763 个图像条目；约 19.52 GiB | 已构造 LMDB，但评测隔离未确认，不进入 train catalog |
| Caption | 139,386 条标注 | 单独提取，未单独物化图片，未训练 |
| Caption 待复核 | 16,285 条标注 | 分类复核，不计入 VQA LMDB |
| 另外 19 个图像前缀 | `awaiting_archive` | 图片包不在此次下载范围，未转换、未训练 |

大小为四个 `data.mdb` 的文件大小之和，不代表 JFS 物理占用或压缩后用量。图像条目未做跨来源去重，不能解释为唯一图像总数。

转换总状态仍为 `partial`，是因为脚本统计整个标注中的 36 个前缀，包含上述 19 个缺包来源；**不是已下载 17 源仍在处理**。最后状态更新于 2026-10-28 17:09（北京时间），登记的旧 PID 在本次核对时已不存在；状态中没有转换失败来源。

旧 README 的 8,087,016 指的是 17 源去重后的原始 VQA 候选，不是最终训练量。现已核对为：

```text
8,087,016 原始候选
  = 5,982,628 train LMDB QA
  + 2,099,300 COCO review LMDB QA
  +     5,088 probe 图像关联 QA 排除项
```

其中 train 排除 3,012 QA，COCO review 排除 2,076 QA。落盘阶段没有执行训练 tokenizer 的英文/长度过滤，因此全量可训练数仍需按下一版具体配方统计。

## Cambrian LMDB 与 Caption 分离

入口为 `prepare_lmdb.py`，只读取 JFS 已有原始包，不迁移 bucket、不启动训练。

1. **固定输入**：使用固定 revision `a087b9234c59bc6c64e7e4a091a6a618cb887132` 的 `Cambrian7M.jsonl`，共 7,068,079 行；不是 `Cambrian10M.jsonl`。图片限定已下载的 17 个来源包，不自动补下载其余来源。
2. **拆分与去重**：相邻 human/gpt 轮次构成 QA，移除图像标签及统一短答提示，按 `(image, question, answer)` 精确去重，保留原行号、轮次、来源和 ID。数据来源名首先是图像路径前缀，不保证是独立原始数据集。
3. **Caption 单列**：按整图描述提示词规则分类，不按答案长度判断；不确定的描述进入 caption review。背景、局部对象和图像质量问答不会仅因包含 describe 就被改成 caption。
4. **评测隔离**：匹配 probe 后隔离整张图像的关联 QA；COCO 全部放 review。实际匹配 967 个唯一 probe 哈希、976 行、966 个图像路径；另有 57 个哈希未匹配，仍需复核，不能声称完整完成评测去重。
5. **LMDB 写入**：直接顺序读取压缩包里的普通图像文件，完整解码后写入 bucket 同构的 `grouped_image_vqa_v2`。**一图一个 episode，所有 QA 存于 timestep 0，图像编码字节只保存一次**；`index/meta/labels/image` 四库由现有 `lmdb_vqa` 与 `ImageReader` 读取，不是视频数据，也不需要 WebDataset。
6. **原子发布**：必需图片缺失/损坏即失败；完成原生 reader 往返检查、记录文件大小和 SHA256 后，才发布 `COMPLETED.json` 并加入生成 catalog。重跑跳过已完成来源，不覆盖原始数据。

Caption 仅保存原始压缩包/成员引用。其中 95,558 条引用已下载包，43,828 条引用未下载包；前者也没有在本轮逐条完成 caption 图片验收，不能按 139,386 对可训练图文汇报。

## 验收边界

- **转换时**：17 个完成标记均记录全部写入 VQA 图片已解码，每源 17 张原生 reader 往返检查，以及四库大小和 SHA256。
- **本次复核**：17 个完成标记、68 个 LMDB 文件大小均一致；固定随机种子 4242，每源抽 3 个不同 episode，共 51 张图片及关联 QA，通过实际只读 reader 解码，无失败。没有重新计算全部文件 SHA256，也没有全量重解码。
- **登记**：JFS 生成 catalog 和仓库主登记表均包含 16 个 `cambrian_lmdb_*_train` 来源；COCO、caption 不登记为训练来源。登记不改变现有训练 YAML 的 `train_datasets`。
- **仍待验收**：按混训的英文、unknown token 和长度规则做全量过滤；处理与 bucket/GQA 等的重复，以及其他来源可能引用评测图像的问题。抽样可读不等于可直接全量混训。
- **来源语义**：hfdata 抽样 provenance 指向 `idefics375k.json`，LNQA 指向 `lnqa_302k.json`；这只是原标注线索，不据此声称 hfdata 已完成底层来源/领域审计。

## 路径与使用

所有路径统一登记在 `data/dataset_info.json` 的 `derived_collections.cambrian_lmdb_v1`：

| 登记字段 / 相对产物 | 用途 |
|---|---|
| `root` / `catalog` | JFS 派生目录与已发布 train 来源表 |
| `vqa/<source>/train/{index,meta,labels,image}` | 单图多问 LMDB；COCO 使用 `review` 而非 `train` |
| `annotation_summary` / `annotations/pairs.sqlite` | 原始分类、去重和转换溯源；不是训练筛选缓存 |
| `caption_summary` / `caption_annotations` / `caption_review` | Caption 完成记录和独立标注 |
| `status` / `reports/<source>.json` | 转换状态；核对时区分 complete、awaiting_archive 和 failed |
| `load_check_config` | 每源 256 QA 的 CPU 加载检查配置，不是训练配方 |

以下只检查已发布来源，不训练；检查会使用 tokenizer 过滤后抽样，不代表全量过滤统计。默认仅输出到终端，传 `--report` 时只允许写 JFS。

```bash
conda activate juice
CAMBRIAN_OUTPUT=$(python -c 'import json; print(json.load(open("data/dataset_info.json"))["derived_collections"]["cambrian_lmdb_v1"]["root"])')
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
python -m data.juice_pretrain_vqa.check_loading --config "$CAMBRIAN_OUTPUT/load_ready.yaml" \
  --images-per-dataset 0 --batches 16 \
  --report /jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/development/outputs/data-check/cambrian-lmdb-ready.json
```

`--images-per-dataset 0` 只检查本次选出的全部样本，不是 LMDB 全部图像。正式扩展时从主登记表显式选择来源，单独确定预算/权重并登记新数据版本；当前 D04 尚未加入 Cambrian。

## 历史兼容与后续

原五源直读 `load_ready.yaml` 和 `cambrian_*` 登记保留为历史 CPU 检查入口，旧 1–8 token 清洗数不能与本页 LMDB 数量混用。同一来源不要同时采样直读版与 `cambrian_lmdb_*` 版。

此前 ScienceQA/OODVQA/AI2D 与 bucket 的样本联合读取只验证接口，不是正式训练。后续待办统一在 [数据 TODO](../todo.md) 维护；不重新转换已完成 LMDB，不自动追加到已提交训练。
