# 按图片数量整理图文LMDB

更新：**2026-11-02**。今天只处理 **SAT、InfoVQA、Cambrian10M**。按样本的原始图片数量建立实体LMDB；单图先用于当前接口，多图保留独立图片，不拼接、不丢帧，也不进入当前混训。

## 输出结构

```text
vqa_image_count_v1/
  infovqa/images_01/vqa/{train,review}/
  sat/images_01/vqa/train/
  sat/images_02/vqa/train/

cambrian10m_sharded_v1/
  cambrian10m/images_00/text/review/
  cambrian10m/images_01/vqa/shards/part_00000/{train,review}/
  cambrian10m/images_01/vqa/shards/part_00001/{train,review}/
  cambrian10m/images_01/vqa/{train,review}/COMPLETED.json
  cambrian10m/images_01/caption/shards/part_00000/{train,review}/
  cambrian10m/images_01/caption/{train,review}/COMPLETED.json
```

每个物理分片仍为 `index/meta/labels/image` 四个真实LMDB及完成标记；上面的 `part_00000/00001` 只是示例，实际使用64个分片槽，空片不发布。逻辑分区的 `COMPLETED.json` 只记录分片清单、数量和标记哈希，不另存一份巨型图像库。

**Cambrian是统一数据集，不是一个超大LMDB**，也不按GQA、LNQA、ScienceQA等子来源建立目录或独立训练源。按原图字节哈希决定分片，同图始终进入同一片，跨来源问答仍精确去重；原始来源只存在元数据里。caption和review隔离是任务/安全边界，不是按子来源拆包。

训练登记只选逻辑分区，标准 `lmdb_vqa` adapter会合并各片的图像索引后采样；不会把64片当64个等权来源。分片内部图像键顺序追加，元数据使用本地scratch；分片写完强制同步，再发布清单。旧单库中断产物在确认进程退出后清理，原包和完整标注工作库复用，不重下。

分片实现已通过整仓527项测试，并完成真实小范围数据的64片写入、读回和标准单图加载验证；试点数据已清理，仅保留JFS报告。**这是分片能力验收，不是完整Cambrian转换完成，也不是正式模型训练验收。**

所有最终产物位于自有JFS的 `uflow-data/`，路径统一登记到 `data/dataset_info.json`；bucket不写、不改、不复制。原始图像大小和完整文本保留，224²缩放、英文/分词/窗口检查留在每次训练加载时执行，不保存筛选样本池。

## 三套数据的规则

| 数据 | 整理规则 |
|---|---|
| InfoVQA | 一图多问、保留答案别名；跨片精确去重；首答冲突的问题单独放review，不删除其他正常问答 |
| SAT | 合并static/train重复图文问答，保留两侧来源；重复选项合并、选项确定性重排、答案仍为内容；1图/2图分别写库 |
| Cambrian10M | 以真正的 `Cambrian10M.jsonl` 为准，统一所有原始子来源；按原图字节哈希合并同图、按问答精确去重；caption、review及无图对话保留独立分区 |

Cambrian沿用已有probe隔离，已有review或来源划分未核清的数据不进入train；同图同时出现在review与train时移入review。当前训练入口仍只接受单图，不能通过把双图标为single绕过限制。

**名称不等于计数。** 之前整理的是Cambrian7M的17个已下载来源，落盘约808万VQA，不能当作完整Cambrian10M。当前补齐的是固定版本的真实10M标注和缺失媒体，最终以原始行数、有效QA、去重后数量、图片数量及排除原因分别汇报，不凑成1,000万条。

## 当前处理

- SAT / InfoVQA：**实体库与全量读回核对已完成**。InfoVQA单图4,406组／23,934 QA，冲突review另存5组／10 QA；SAT单图22,163组／151,036 QA，双图13,730组／20,660 QA。两套单图库已通过真实 `VQAStream`加载，128/32混训文本规则分别保留23,903／151,027条；这是加载统计，不是删改落盘原文。
- Cambrian10M：9.123 GB原始标注已完成SHA256和全量扫描：**9,784,176条对话记录，其中8,055,855条单图、1,728,321条无图，37个原始图像前缀**。新增媒体37个文件、约369.226 GB已下载完成；原有17套原包和8个已验证补充包直接复用，不重下。本轮改为64个内容哈希分片槽；全量完成状态仍以 `ACTIVE.json` 指向目录的完成标记和验证报告为准，不因分片代码通过就报全量完成。
- Cambrian输出只有在所有所需来源处理、缺图/坏图显式记录、零图对话保留和读回检查结束后才视为完成。仅“已下载”“开始写库”不能称为全量完成。
- 未修改D04配置、未启动新训练；其他数据不扩展，原有无关后台任务不擅自停止。

本次最终路径、状态和统计见登记表；运行证据分别在JFS的 `development/vqa-repack-20261102/`、`cambrian10m_build_v1/`。Cambrian当前进程与日志以证据目录的 `ACTIVE.json`为准，不读取已退役尝试的旧PID。旧分片引用适配已删除，实体库统一复用标准LMDB读取器。

## SAT / InfoVQA的验收边界

| 验收项 | 当前结果 |
|---|---|
| 实体包结构与数量 | 已通过；全量索引/QA核对，图片哈希与解码为抽样检查 |
| 与旧VQA真实混合加载 | 已通过；D04的5个VQA源＋SAT＋InfoVQA，各取32条QA，共224条；同一真实 `VQAStream` 解码128次，7源均被覆盖，耗时36.75秒 |
| CPU训练代码回归 | 已通过；合成的旧VQA/SAT/InfoVQA LMDB＋轨迹，使用小骨干和替身编码器，完成8步AdamW、有限loss/梯度与参数更新；相关43项测试通过 |
| 正式模型GPU联合短训 | **尚未执行，不能报告训练接入完成** |

真实混合加载报告为JFS `uflow-data/development/image-count-mixed-load-20261102.json`，CPU回归日志为同目录 `image-count-mixed-regression-20261102.log`。128次为采样解码次数，不是128张唯一图片，也不是全量混训吞吐。以后新增来源统一遵循[接入与验收清单](../README.md#新数据集接入与验收)。

## 保留的入口

| 文件 | 用途 |
|---|---|
| `repack.py` | SAT/InfoVQA实体归并、图片数分区、去重、冲突隔离、读回检查 |
| `cambrian10m.py` | 真正10M标注处理、原包流式读取、统一数据集的实体分片和无图对话保留 |
| `cambrian10m_annotation.json`、`cambrian10m_media.json` | 固定revision、文件白名单和新JFS下载目录 |
| `plan.py`、`readers.py`、`convert.py` | 保留已有原包转换链路，不在本轮扩大其他family |
| `audit.py`、`collection_inventory.py` | 保留的只读统计工具 |

整理时使用有界I/O并发；随机写密集的转换元数据暂放本机独立scratch，关闭写入后复制到JFS，最终LMDB仍完整落盘JFS。图像按最多4,096组或512 MiB批量提交，批内暂缓同步，发布完成标记前强制同步；不使用共享盘上明显更慢的writemap模式。JFS 256 MiB不可压缩数据小测完整写入＋同步由8.07秒降到1.46秒，全部4,096条读回一致；该结果不等于全量数据已经完成。临时转换数据库不是训练筛选索引，验收完成后清理。

## 操作与检查

运行前先查真实PID和已有完成标记，不重复启动。以下只说明入口，**当前任务已启动，不要直接再运行一遍**：

```bash
python -m data.image_text_lmdb.repack --collection <来源集合.json> \
  --family infovqa --family sat --output-root <新的JFS目录> --metadata-scratch /tmp
python -m data.image_text_lmdb.repack --output-root <已完成的JFS目录> --verify-only
python -m data.image_text_lmdb.cambrian10m --build --work-root <完整标注工作目录> \
  --output-root <新的JFS目录> --repository <固定仓库清单.json> --scratch /dev/shm --shard-count 64
```

`--verify-only`全量核对index/标签/图片数/问答元数据，抽样核对图片哈希并逐张解码，不生成拼图训练样本、不加载模型、不使用GPU。发布后的分区仍须显式选入训练YAML；多图、caption和review不自动放行。

旧详细分析及源码备份已归档至 `uflow-data/development/data-cleanup-20261102/`，不在仓库保留逐次审计流水账。
