# 数据准备记录

更新日期：2026-10-27。这里只记录数据情况，不控制训练；实际接入配置见 `data/dataset_info.json`。

- 原数据只读、原路径访问，不复制，不向 `/horizon-bucket` 写入内容。
- 规模注明单位（图文条目、问答对、轨迹条数、帧数等）；未知信息写“待确认”，磁盘占用目前未统计。
- 进度统一使用：待登记 → 待检查 → 待适配 → 已适配 → 读取验证通过 → 集群 smoke 通过；后者不代表完成正式训练。

## 1. 通用 VQA

严格的 VQA（图片＋问题＋答案）数据待登记。下面先记录已有的通用图文候选：**Caption 是图片描述，不是 VQA 问答**。

ALLaVA 根目录：`/horizon-bucket/robot_lab2/datasets/ALLaVA-4V`。下表标注路径相对该目录；图片根目录由 `data/dataset_info.json` 指定。

| 数据集 / 登记名称 | 标注路径 | 原始规模 / 当前选用 | 初步分类标注 | 处理进度 / 下一步 |
|---|---|---|---|---|
| ALLaVA LAION Caption / `allava_caption_laion` | `allava_laion/ALLaVA-Caption-LAION-4V.json` | 468,670 条图文记录 / 加载时内存采样 10,000 条 | 通用；图文；Caption；非 VQA | 集群 smoke 通过（2026-10-26，20 步训练＋2 步恢复）；后续确认正式训练用量 |
| ALLaVA VFLAN Caption / `allava_caption_vflan` | `allava_vflan/ALLaVA-Caption-VFLAN-4V.json` | 待确认 / 未选用 | 通用；图文；Caption；非 VQA | 已登记并配置共享适配器，读取验证待确认；下一步核对规模和样本 |
| 待登记（VQA 占位） | 待确认 | 待确认 / 未选用 | 通用；图文问答 | 待登记；补充真实数据集名称与路径 |

新增通用 VQA：**Cambrian-7M 的 JUICE 预训练来源**，17 个图像来源，配方参考规模 4,633,389 对（另有 32,010 对 COCO 验证图像问答待决定是否纳入）。
2026-10-27 已启动下载与自动解压，实际中转目录为 `/jfs-public/smartauto/users/yaoting.huang-labs/Cambrian-10M/`；原标注保存在其 `jsons/Cambrian7M.jsonl`，图像解压到 `extracted/`。文件是否完成以该目录的 `download_status.json` 为准。
当前为“获取中、待适配”，未选入训练，未迁移到 bucket；逐来源记录见 `data/todo.md`，处理计划见 `data/juice_pretrain_vqa/README.md`。

## 2. 具身 VQA

| 数据集 / 登记名称 | 原始路径 | 原始规模 / 当前选用 | 初步分类标注 | 处理进度 / 下一步 |
|---|---|---|---|---|
| 待登记（占位） | 待确认 | 待确认（问答对 / 图像或视频数） / 未选用 | 具身；问答；空间理解 / 操作推理等标签待样本确认 | 待登记；确认路径、问题答案字段及图像或视频关联方式 |

## 3. 轨迹数据

| 数据集 / 登记名称 | 原始路径 | 原始规模 / 当前选用 | 初步分类标注 | 处理进度 / 下一步 |
|---|---|---|---|---|
| 待登记（占位） | 待确认 | 待确认（轨迹条数 / 总帧数） / 未选用 | 轨迹；视觉 / 语言 / 动作字段待确认 | 待登记；确认轨迹边界、观测字段及动作定义，再决定适配方式 |

占位行仅展示填写方式，不表示已发现或接入对应数据。现有基线的规模依据 `data/README.md`，训练验证依据 `training_submit/submission_log.md`。
