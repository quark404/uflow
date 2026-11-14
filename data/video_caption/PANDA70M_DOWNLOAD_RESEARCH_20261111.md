# Panda-70M 视频获取调研

检查时间：2026-11-11（Asia/Shanghai）。本次只检查官方说明、本地标注和
网络，没有下载 YouTube 视频，也没有修改 bucket 或现有代码。

## 官方方案

Panda-70M 并不是提供 70M 个视频的直接下载包：官方提供源视频 URL、
时间段、caption 和分数，以及基于 `video2dataset` 的下载与切片代码。
官方 `dataset_dataloading/README.md` 明确要求使用本仓库中的定制版
`video2dataset`，不要直接假定上游版本兼容其 CSV。检查时官方仓库
`main` 为 `9afd40bc95a0b9ced71513ef9076661a205a1873`。

- 官方仓库：<https://github.com/snap-research/Panda-70M>
- 获取说明：`dataset_dataloading/README.md`。
- 默认配置：`dataset_dataloading/video2dataset/video2dataset/configs/panda70m.yaml`。
- 输出是按 shard 组织的 MP4、caption TXT 与元信息 JSON，默认视频高
  360 像素，并包含音频。
- 官方给出的完整训练集规模是 3,779,763 个源视频、70,723,513 个片段、
  约 36 TB；10M 子集约 8 TB、2M 子集约 1.6 TB。这些是官方估算而非
  本地实测。验证与测试各约 4 GB。下载成功率、实际容量及耗时取决于
  当前源视频可访问性和配置。
- 默认配置是 32 个进程、每进程 32 个线程；试验不能直接采用这一并发。
  应在隔离环境中另建低并发配置并记录代理、错误、版本、时间和重试情况。

## 使用限制

官方根目录 `LICENSE` 将数据集和代码限定为非商业研究；另要求遵守
Microsoft HD-VILA-100M 的 Research Use of Data Agreement。
后者明确不允许在商业产品或服务中使用数据或结果，包括改进产品或
服务。两份文件都不保证已取得第三方视频权利。

YouTube 服务条款另有限制：除服务明确授权、或取得 YouTube 和适用的
权利人事先书面许可等情况外，不允许下载内容。数据集作者发布 URL
和工具本身不等于授予 YouTube 平台及视频权利人的下载/训练许可。
正式批量或样本下载前，须由用户确认使用目的及适用授权；不要自动
接受条款或绕过访问限制。上述内容是工作风险提示，不是法律意见。

## 本地数据与连接

已有标注位于：

`/jfs-public/smartauto/users/yaoting.huang-labs/video_caption/20261109/panda70m_mirror/data/`

镜像 train 是 17 个 parquet 文件、3,779,763 行；每行是一个源视频。
每行的 `timestamp`、`caption`、`matching_score` 是字符串化列表，
不能按单条 caption 直接读取。该镜像并不包含官方说明中提到的
`desirable_filtering`、`shot_boundary_detection` 字段；不能照搬官方
命令的额外列参数或假定它与官方 CSV 格式完全一致。转化应在独立新
文件中验证，并保留原始标注和稳定的来源 ID。

对本地 val/test 标注做了完整结构检查：各 2,000 个源 ID、6,000 个
片段，时间段、caption 和分数的列表长度均一一对应。val 与 test
源 ID 无交集；逐训练 parquet 检查后，train 与 val/test 的源 ID
也无交集。原始验证和测试划分不能用于训练。

机器上未发现 `yt-dlp`、`ffmpeg`、`ffprobe`、`video2dataset`；`juice`
环境有 `pyarrow`。通过当前已配置代理，一个样本的 YouTube 页面和
oEmbed 接口返回 HTTP 200；不使用代理时连接超时。这只说明页面能
访问，**没有证明视频媒体流能够下载、解码或合法使用**。

## 建议执行顺序（授权确认后）

1. 在 `data/video_caption/` 下构建独立工具/配置，运行产物仅写入自有
   `/jfs-public/smartauto/users/yaoting.huang-labs/video_caption/`，
   不修改项目现有环境和 bucket。固定官方代码 revision，并在隔离环境
   中准备与其兼容的 `yt-dlp`、`ffmpeg` 及 Python 依赖。
2. 选少量 **train** 源 ID 做可复现的试点，安全解析字符串列表，检查
   时间段、caption、分数逐项对应，记录源视频和片段 ID。先验证官方
   原始 CSV 与现有 parquet 的差异，不以缺失字段做静默默认值。
3. 低并发获取授权的视频与切片，记录成功、不可用、权限/限流和解码
   错误；检查 MP4 可解码、时长、片段时间与 caption 对齐、重复和
   train/val/test 隔离。保留完整收据和原始标注，不把失败计为完成。
4. 根据试点实测下载成功率、带宽、存储和版权情况决定扩容；如需官方
   2M 或 10M 子集，使用对应的官方子集清单，不能把任意筛选当作官方
   子集。审计通过且用户确认后，才考虑转移到 bucket。
