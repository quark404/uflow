# Video Caption：下载与处理登记

更新：2026-11-09。独立准备原始数据，不接入训练、不修改现有数据目录、模型或evaluation。

## 存储与范围

- 只写我们自己的 `/jfs-public/smartauto/users/yaoting.huang-labs/video_caption/`；首批`20261109/`，补充批`20261109_additional/`，WebVid标注`20261109_webvid/`。
- 原始文件按来源保留；train / validation / test 不合并，后续转换再设计。
- `download_manifest.json` 固定HF仓库revision、文件名、字节数和LFS SHA256。
- `download_status.json` 记录逐文件状态及本地SHA256；`.part`是未完成文件，不算可用数据。
- 下载可访问不代表已获得训练/商业许可；标注、代码许可不自动覆盖视频版权。

## 本批数据

| 数据源 | 本次可取得的内容 | 当前安排 / 限制 |
|---|---|---|
| MSR-VTT | HF镜像有视频zip约2.19GB、原始caption与7k/9k/1k划分 | 9个标注/说明文件已到，视频zip下载中；镜像未声明许可，训练前确认原始条款 |
| Panda-70M | SUSTech镜像约3.30GB的URL、时间段、caption、匹配分数 | 首批队列中；train为3,779,763行，不等于片段caption总量；没有视频字节 |
| VATEX | 指定HF仓库main只有loader与描述；转换分支有caption parquet | loader与4份v1.1标注已完成；视频仍需按YouTube ID/时间段另取 |
| InternVid | 当前HF提供10M/18M等标注子集，非完整234M片段视频 | `gated=auto`；需本人填写姓名、机构、邮箱并同意条款，本批不绕过、不下载受限文件 |
| WebVid-10M | 指定镜像公开7,153份CSV约2.90GB，非现成视频；镜像标注AGPL-3.0 | 单独批次下载公开标注；原始视频访问/使用条件仍待核实，不下载受限视频，不标成已可训练 |
| ActivityNet Captions | friedrichor镜像有约41.98GB视频分卷及约30MB标注 | 已启动补充批，排队下载；保留raw_data事件级标注，不只用拼接后的paragraph caption |
| YouCook2 | lmms-eval镜像有7.35GB视频zip及val/test标注；merve另有原始划分列表 | 原始划分列表及val/test标注已完成，视频zip下载中；镜像未登记train标注，不当成完整2K/14K训练集 |
| HowTo100M | 所查HF仓库只有loader、文档和约32MB扩展元信息 | 4份元信息文件已完成；不是136M ASR全文或视频；原始视频服务器须填表申请账号密码 |

状态以JFS的实时收据为准，不能把“开始下载”“只有链接/标注”写成“视频全量准备完毕”。
当前尚未解压视频、逐视频解码或检查链接存活率，也未构建LMDB/WebDataset。
首批计划约5.56GB，补充批约49.39GB，WebVid公开标注约2.90GB（十进制）；这不是上述八个数据集的全量视频体积。传输链路目前较慢，不给未经测量的完成时间。

## 已完成的小范围检查

- VATEX parquet可读：train 25,991行、validation 3,000行、public_test 6,000行、private_test 6,278行；private_test没有caption，不能用于带答案的loss验证。
- MSR-VTT JSON可读：7k版实际7,010行、9k版9,000行、test_1k为1,000行；7k/9k是不同配方的划分，不能拼接后当成独立样本。
- YouCook2 parquet可读：val 3,179行、test 1,471行，包含segment时间段及sentence；本镜像未提供train标注。
- WebVid已完成CSV抽样可读，字段为videoid、contentUrl、duration、page_dir、name；不是视频字节，完整条目数待下载结束后统计。
- 上述只核验标注结构与行数，不代表视频已经可训练；原始划分保留，不与现有V0训练数据混合。

## 运行

先unset六个代理变量；不使用GPU，不申请集群，不自动同意许可：

```bash
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/users/yaoting.huang-labs/miniconda3/envs/juice/bin/python \
  data/video_caption/download.py
```

`--inspect-only`只记录下载计划；同一JFS目录有独占下载锁。已完成文件校验后复用，未完成文件续传；无整文件固定超时，连续600秒低于1KB/s才触发curl低速中断/重试。
补充批使用`--root /jfs-public/smartauto/users/yaoting.huang-labs/video_caption/20261109_additional --sources youcook2_splits howto100m_loader youcook2_eval_mirror activitynet`；每批单文件传输，低CPU/IO优先级，不占GPU。
WebVid公开标注使用`--root /jfs-public/smartauto/users/yaoting.huang-labs/video_caption/20261109_webvid --sources webvid_metadata`；不访问原始视频申请系统。

## 核实入口

- MSR-VTT：`https://huggingface.co/datasets/friedrichor/MSR-VTT`（revision `c1af215a96934854f42683c19c51391aaee6f962`）。
- Panda官方：`https://github.com/snap-research/Panda-70M`；所查镜像：`https://huggingface.co/datasets/SUSTech/panda-70m`（revision `5f7b28504ffe58e905c3f82ffe33cfe46eb032e2`）；其README的features无video字节字段。
- VATEX：`https://huggingface.co/datasets/HuggingFaceM4/vatex`（main `97f73ff148a124edacbbfa92a84534736c23a613`，parquet `b04dbec69c5f5661789d361cc86dd4758bd98957`）；官方 `https://eric-xw.github.io/vatex-website/`。
- InternVid：`https://huggingface.co/datasets/OpenGVLab/InternVid`；API显示`gated=auto`、`cc-by-nc-sa-4.0`及申请字段。
- WebVid：`https://github.com/m-bain/webvid`；所查镜像 `https://huggingface.co/datasets/TempoFunk/webvid-10M`，revision `461f7da9a310b67c7fa05fcbd6e312ddbffc8ba5`。
- ActivityNet：`https://cs.stanford.edu/people/ranjaykrishna/densevid/`；镜像`https://huggingface.co/datasets/friedrichor/ActivityNet_Captions`（revision `aaaa81b07a7417e3b1ad7ad0eb588ee7960d4c92`）。
- YouCook2：`https://youcook2.eecs.umich.edu/download`；视频镜像`https://huggingface.co/datasets/lmms-eval/YouCook2`（revision `d164962a70c383a57726388c9851e1486e9a9db7`）；split列表`https://huggingface.co/datasets/merve/YouCook2`（revision `46ee1f720eeb1ed4243561cf4a0e6777259afc00`）。
- HowTo100M：`https://www.di.ens.fr/willow/research/howto100m/`；HF说明`https://huggingface.co/datasets/HuggingFaceM4/howto100m`（revision `f17c6abefe91af59763b317b875ee127a725aa40`），明确视频服务器需要申请凭据。

本机无法直连部分官方域名，HF公共文件使用`hf-mirror.com`传输并固定revision/校验；镜像不用于绕过访问审批。
