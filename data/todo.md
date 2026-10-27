# 数据获取 TODO

更新日期：2026-10-27。这里只记录你指定来源中的数据和下载安排，不额外推荐候选数据；登记不代表开始下载。
实际落盘路径与适配进度记录在 `data/preparation.md`，训练接入配置放在 `data/dataset_info.json`。

## 1. 通用 VQA

### JUICE 论文预训练 VQA（2610.28801）

论文附录 A.7 指定 **Cambrian-7M**；本仓库 `docs/DATA.md` §4.3 将其展开为以下 17 个图像来源。处理说明见 `data/juice_pretrain_vqa/README.md`。

- 统一来源：[NYU VisionX / Cambrian-10M][cambrian-files]，HF 仓库 `nyu-visionx/Cambrian-10M`；使用其中的 Cambrian-7M 标注，不下载整个 Cambrian-10M。
- 固定 revision：`a087b9234c59bc6c64e7e4a091a6a618cb887132`，与仓库原始数据准备文档一致。
- **问答数是本仓库预训练配方处理后的记录数，不是原始数据集全量，也不是本地已下载数量。** 压缩包大小来自该 revision 的 HF 文件元数据（十进制 GB），解压后大小和原始样本数待实测。
- 共享标注：[jsons/Cambrian7M.jsonl][cambrian-json]，约 **7.20 GB**，只需一份。下表所有压缩包链接均进入同一固定版本的文件目录。
- 中转根目录：`/jfs-public/smartauto/users/yaoting.huang-labs/Cambrian-10M/` 已创建；表中路径在各来源解压成功后出现，未完成内容暂存在 `.extracting/`。
- **下载任务已于 2026-10-27 06:20:49 UTC 启动**：4 路下载、2 路解压。下表仅记录已加入任务，准确进度以中转目录内的 `download_status.json` 为准；`download.log` 记录逐文件校验 / 解压结果，未迁移到 bucket。

| 数据集名称 | 数据来源（机构 / 项目 / 平台） | 数据规模 | 下载链接 / HF 仓库 ID | 文件格式 | 本地目录名 | 获取进度 |
|---|---|---|---|---|---|---|
| GQA / `gqa` | Cambrian 整合的 GQA | 943,833 对；包 10.12 GB | [gqa.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/gqa/` | 已加入下载/解压任务 |
| COCO 问答 / `coco` | Cambrian 的 COCO 图像问答，非 COCO caption | 634,889 对；包 19.44 GB | [coco.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/coco/` | 已加入下载/解压任务 |
| LNQA / `lnqa` | Cambrian 的 lnqa 来源 | 275,207 对；包 31.26 GB | [lnqa.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/lnqa/` | 已加入下载/解压任务 |
| VizWiz / `vizwiz` | Cambrian 整合的 VizWiz | 20,128 对；包 9.88 GB | [vizwiz.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/vizwiz/` | 已加入下载/解压任务 |
| OODVQA / `oodvqa` | Cambrian 的 oodvqa 来源 | 16,630 对；包 0.39 GB | [oodvqa.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/oodvqa/` | 已加入下载/解压任务 |
| Visual Genome / `vg` | Cambrian 整合的 Visual Genome | 336,224 对；包 12.30 GB | [vg.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/vg/` | 已加入下载/解压任务 |
| DVQA / `dvqa` | Cambrian 整合的 DVQA | 774,888 对；包 3.73 GB | [dvqa.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/dvqa/` | 已加入下载/解压任务 |
| OCR-VQA / `ocr_vqa` | Cambrian 整合的 OCR-VQA | 317,675 对；包 3.44 GB | [ocr_vqa.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/ocr_vqa/` | 已加入下载/解压任务 |
| CLEVR / `clevr` | Cambrian 整合的 CLEVR | 351,828 对；包 13.26 GB | [clevr.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/clevr/` | 已加入下载/解压任务 |
| TallyQA / `tallyqa` | Cambrian 整合的 TallyQA | 250,279 对；包 20.79 GB | [tallyqa.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/tallyqa/` | 已加入下载/解压任务 |
| `hfdata` | Cambrian 图像目录标识；底层数据集对应关系待核实 | 313,014 对；包 14.48 GB | [hfdata.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/hfdata/` | 已加入下载/解压任务 |
| Q-Instruct / `Q-Instruct-DB` | Cambrian 整合的 Q-Instruct 图像目录 | 284,400 对；包 5.59 GB | [Q-Instruct-DB.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/Q-Instruct-DB/` | 已加入下载/解压任务 |
| DocVQA / `docvqa` | Cambrian 整合的 DocVQA | 35,240 对；包 6.87 GB | [docvqa.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/docvqa/` | 已加入下载/解压任务 |
| PathVQA / `pathvqa` | Cambrian 整合的 PathVQA | 29,940 对；包 2.38 GB | [pathvqa.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/pathvqa/` | 已加入下载/解压任务 |
| ChartQA / `chartqa` | Cambrian 整合的 ChartQA | 28,272 对；包 0.74 GB | [chartqa.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/chartqa/` | 已加入下载/解压任务 |
| AI2D / `ai2d` | Cambrian 整合的 AI2D | 15,075 对；包 0.82 GB | [ai2d.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/ai2d/` | 已加入下载/解压任务 |
| ScienceQA / `scienceqa` | Cambrian 整合版本，非另行下载的 SFT ScienceQA-IMG | 5,867 对；包 0.09 GB | [scienceqa.tar.gz][cambrian-files] | JSONL＋图像 tar.gz | `extracted/scienceqa/` | 已加入下载/解压任务 |

合计 **4,633,389 对**；17 个图像包＋共享 JSONL 共 **162,772,590,534 字节，约 162.77 GB**，不含解压空间。规模依据论文配套代码和 HF 元数据；当前已启动原文件下载，尚未将标注转成训练样本。

原预训练配方另有 `cambrian_coco_valrows`：**32,010 对**，复用同一份 COCO 图像和 JSONL，不是第 18 个独立来源，也不重复下载。计入后共 **4,665,399 对 / 18 个 QA 池**。这部分涉及 COCO 验证图像，是否纳入我们的训练待确认；其他来源的跨数据集图像重叠也需要检查。

[cambrian-files]: https://huggingface.co/datasets/nyu-visionx/Cambrian-10M/tree/a087b9234c59bc6c64e7e4a091a6a618cb887132
[cambrian-json]: https://huggingface.co/datasets/nyu-visionx/Cambrian-10M/blob/a087b9234c59bc6c64e7e4a091a6a618cb887132/jsons/Cambrian7M.jsonl

## 2. 具身 VQA

| 数据集名称 | 数据来源（机构 / 项目 / 平台） | 数据规模 | 下载链接 / HF 仓库 ID | 文件格式 | 本地目录名 | 获取进度 |
|---|---|---|---|---|---|---|
| 待填写 | 待填写 | 问答对数、图像 / 视频数、下载大小待填写 | 待填写 | 待确认 | 待填写 | 待登记 |

## 3. 轨迹数据

| 数据集名称 | 数据来源（机构 / 项目 / 平台） | 数据规模 | 下载链接 / HF 仓库 ID | 文件格式 | 本地目录名 | 获取进度 |
|---|---|---|---|---|---|---|
| 待填写 | 待填写 | 轨迹条数、总帧数、下载大小待填写 | 待填写 | 待确认 | 待填写 | 待登记 |

每个数据集新增一行；规模区分全量与计划下载的子集，并补充解压后大小。获取进度：待登记 → 待下载 → 下载中 → 已下载 → 已解压 / 无需解压 → 校验通过 → 已入 bucket。

## 下载与解压

统一下载到 `/jfs-public/smartauto/users/yaoting.huang-labs/<数据集目录名>/`，不同数据集分开存放。
以下是手动执行模板，先替换占位变量；本文件本身不会触发下载。

### Hugging Face

先用 `--dry-run` 预览文件及下载大小，确认范围和空间后，再执行不带该选项的下载命令。

```bash
export http_proxy=http://10.203.1.115:18000
export https_proxy=http://10.203.1.115:18000
conda activate juice

DOWNLOAD_ROOT=/jfs-public/smartauto/users/yaoting.huang-labs
DATASET_NAME="待填写的数据集目录名"
HF_REPO_ID="组织名/数据集名"
DATASET_DIR="$DOWNLOAD_ROOT/$DATASET_NAME"
export HF_HOME="$DOWNLOAD_ROOT/.huggingface"
mkdir -p "$DATASET_DIR"

hf download "$HF_REPO_ID" --repo-type dataset --local-dir "$DATASET_DIR" --dry-run
hf download "$HF_REPO_ID" --repo-type dataset --local-dir "$DATASET_DIR"
```

默认下载整个仓库；只下载部分文件时，两条命令都添加相同的 `--include "文件匹配规则"`。需要授权的仓库先完成授权与登录，不在文档记录 token；下载后记录实际版本 / revision。非 HF 数据使用表中来源提供的下载方式，目标仍是上述目录。

### 压缩包

先确认压缩包内容及展开后空间足够，再选择对应命令；将示例文件名替换为实际文件名，不要两条都执行。

```bash
mkdir -p "$DATASET_DIR/extracted"
unzip -n "$DATASET_DIR/实际文件名.zip" -d "$DATASET_DIR/extracted"
tar -xkf "$DATASET_DIR/实际文件名.tar.gz" -C "$DATASET_DIR/extracted"
```

解压内容放在该数据集自己的 `extracted/` 下；其他压缩格式按实际格式处理。原生 JSON、Parquet、TFRecord 等无需按压缩包解压，也不额外导出一份数据。

## 校验与迁移到 bucket

- [ ] 下载前确认版本、许可、授权要求，以及下载和解压所需空间。
- [ ] 下载后检查完整性、文件数量，并试读样本；压缩数据先完成解压再检查。
- [ ] 确认最终 bucket 目录和迁移内容，再统一迁移；此处不预设 bucket 目标，也不执行写入。
- [ ] 迁移后核对文件完整性及图像、标注、轨迹关联路径，再决定是否清理 JFS 中转文件。
- [ ] 将最终路径和实际规模更新到 `preparation.md`；按数据集名称接入 `dataset_info.json` 与对应适配器。

bucket 内已有数据不复制、不修改；新数据入库后，训练直接只读访问最终路径，不再复制到项目目录。
