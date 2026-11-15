# 视频描述数据

合并原下载登记、2026-11-10 检查及 2026-11-11 Panda 调研。
这是已有记录的汇总，**不是重新确认后台状态**；实时完成情况以下载收据为准。
目录归属 VQA，但尚未批准加入单图训练或迁移到 bucket。

## 已有内容与缺口

| 来源 | 已检查规模/内容 | 处理限制 |
|---|---|---|
| MSR-VTT | ZIP 10,000 MP4；7k为7,010视频/140,200描述，9k为9,000/180,000；test1,000 | 7k是9k子集，不能相加；与test无视频ID重叠；只做少量CRC/MP4头检查 |
| YouCook2 镜像 | ZIP含val3,179、test1,464片段；val3,179句 | 不含训练集；test1,471行全部无句子，其中7条路径异常，不用于带答案loss |
| Panda-70M 镜像 | train17个parquet/3,779,763源视频；val/test各2,000源ID、6,000片段 | 只有URL/时间段/描述/分数，没有视频；保留原划分 |
| VATEX | train25,991、val3,000、public_test6,000、private_test6,278 | private_test无描述；一个train/val源视频ID重合但时间片不同，按源隔离需额外处理 |
| ActivityNet Captions | train10,009视频/37,421句；val_1为4,917/17,505，val_2为4,885/17,031 | train与val视频ID分离，两val重叠4,885视频；历史仅1/8视频分卷校验完成 |
| WebVid | CSV URL与文字元数据 | 下载完成也不等于视频可用；历史下载未完成，查当前收据 |
| HowTo100M | loader、说明、扩展元信息 | 不是视频全集或完整ASR；视频访问需申请 |
| InternVid | 原计划未下载受限文件 | 需用户接受数据条款，不绕过访问审批 |

原文件继续位于自有 JFS `video_caption/20261109/`、
`20261109_additional/`、`20261109_webvid/`，**不改物理目录**。
`download_manifest.json` 固定 revision、文件、字节数与可用的远端哈希；
`download_status.json` 和恢复备份记录逐文件状态。`.part` 不算完成。
恢复时只选部分来源的状态文件不包含历史其他来源，应结合备份查看。

## 转换前的要求

- 保留英文描述、源视频ID和时间段；校验视频可解码、时长、片段与描述一一对应。
- 原视频与已切片视频的时间坐标不能重复裁剪；train/val/test 不合并。
- 安全解析 Panda 的字符串化列表，核对 timestamp/caption/score 长度；不是每行一条 caption。
- 下载许可与第三方视频使用权分别确认；镜像可访问、标注或代码开源不等于可训练。
- 先做明确授权的少量 train 试点，记录成功/失败与去重，再决定转换和新版本发布。

## 下载入口

```bash
python -m scripts.data.vqa.video.download --inspect-only
python -m scripts.data.vqa.video.download --sources msrvtt
```

来源名称以 `--help` 为准，执行前确认许可和已有下载进程；不启动重复下载。
该工具只写自有 JFS、有独占锁、校验后复用已完成文件并续传未完成文件，不占 GPU。
下载源及固定 revision 集中在 `scripts/data/vqa/video/download.py`，不在多份文档复制。

## Panda 特殊注意

记录中的官方方案使用 Panda 仓库定制 `video2dataset`，不能直接假设上游版本兼容。
镜像缺少官方命令所用部分字段，不能静默补默认值；需先对齐 parquet 与 CSV 契约。
官方记录估算70,723,513片段约36TB，10M约8TB、2M约1.6TB，均非本地实测。
非商业研究等条款及视频下载授权须另行确认；本次未下载 YouTube 视频，不自动接受条款。
