# JUICE 参考集合：Pretrain + SFT

历史参考日期：2026-11-07。依据外部 JUICE-Code-pre 的 `configs/train/pretrain_siglip2.yaml`、`sft_siglip2.yaml`、数据说明和 manifest。V0十来源之外新增SAT、InfoVQA、Docmatix、PixelProse、RoboPoint、VisualWebInstruct、ALLaVA；当前选源、去重发布状态见 [数据集清单](README.md)。来源覆盖不等于逐样本一致，本页不跟踪后台运行状态。

## Pretrain（Stage 1）

| 参考集合 | 参考配置行数 | 当前覆盖 / 差异 |
|---|---:|---|
| BLIP3o Long | 29,187,000 | 已发布并加入V0；我们29,202,153对 |
| BLIP3o Short | 4,728,000 | 已发布并加入V0；我们4,766,690对 |
| JourneyDB | 4,197,986 | 已发布并加入V0；我们4,107,734对，仍需核版本/选行 |
| COCO train2014 caption | 414,113 | 已发布并加入V0；我们413,986对 |
| Cambrian 17类QA及独立COCO valrows manifest | 配置剩余行数合计4,665,399 | 我们新版65片、9,198,997 QA已入V0；版本/筛选不同，排除COCO val图像 |

参考22个manifest的配置计数合计 **43,192,498**，部分文件展开重复，不是唯一样本数。17类QA为GQA、COCO、LNQA、VizWiz、OODVQA、Visual Genome、DVQA、OCR-VQA、CLEVR、TallyQA、hfdata、Q-Instruct、DocVQA、PathVQA、ChartQA、AI2D、ScienceQA。

参考60k、batch4096、lr4e-4、warmup5000；caption三任务比例`[0.556,0.222,0.222]`，QA强制i2t、window12/tail0.1。当前同样128文本槽、window12/tail0.1，但加入轨迹与扩展数据、来源等权，**不是严格复现参考采样配方**。lr/warmup沿用4e-4/5000，短测步数和总batch另配。

论文约38M recaptioned图文涉及CC12M、SA-1B、JourneyDB；参考训练入口是BLIP3o包：

- 不需要为了当前V0再下载SA-1B tar/mask，原始mask不替代recaptioned文本。
- BLIP3o包含一些原图来源，不证明完整独立CC12M/SA-1B覆盖。CC12M URL元数据不证明图片全集可用；原版SA-1B媒体没有独立下载完成。
- 四个caption集合已有；剩余是版本、选行、配比、去重、评测排除，不是还缺另一套大图片库。

## SFT（Stage 2）

参考18个manifest计数 **20,589,708**，含重复，不是新增二千万唯一图片。参考15k、batch1024、lr1e-4、warmup250，从Stage1 step60k初始化；caption t2i、QA i2t。**V0没有执行这套SFT。**

| 参考SFT集合 | 配置计数 / 重复策略 | 我们的状态和缺口 |
|---|---|---|
| BLIP3o finetune60k | `ft60k_r64_x75`：3,776,625 | 已转换子集35,664对；bucket `blip3o_60k`、review_only；非完整目标范围 |
| DALL-E3 | t2i×52：989,248；caption×4：59,584 | 已转换19,004对；bucket `dalle3`、review_only；核版本/选行并批准SFT入口 |
| ShareGPT4o Image | t2i×52：2,377,284 | registry未登记批准集合；需媒体、转换、split及SFT清单 |
| VQAv2 rewritten v2 | `s13_x7`：3,010,000 | 普通VQAv2可读，但未复现参考重写答案和SFT文件 |
| Cambrian v2 GQA / COCO / OCR | ×2：1,887,666 / 1,269,778 / 635,350 | 相关来源已有，v2选行和SFT manifest未匹配 |
| Cambrian VG / VizWiz | ×2：672,448 / 40,256 | 来源覆盖不等于SFT模板、重复及权重一致 |
| COCO val-image QA | 32,010 | 当前主动排除，不为补数量破坏评测隔离 |
| Cambrian MCQ | ×10：433,570 | 基础QA不等于专门MCQ模板，需选项/答案契约及manifest |
| ScienceQA train MCQ | ×10：53,130 | 当前Cambrian ScienceQA不等于完整专门任务；补媒体/选项/解释和模板验收 |
| SFT caption辅助桶 | COCO×2：827,606；BLIP Short：1,250,000；Long：1,500,000；60k×4：56,932；long_all：1,718,221 | 原caption已有；短/长筛选、60k/DALL子集和组合清单未按参考构建，不算新独立语料 |

Bucket用户根目录为 `/horizon-bucket/robot_lab/users/yaoting.huang-labs/`。来源/准入以 `datasets.json` 为准，原包/转换收据见 `processing.json`。raw JFS存在不能当成集群可用；集群只能读取bucket。

## 还需要补什么

1. 固定V0版本、跨来源去重和评测排除，不重下已批准四组caption。
2. 做JUICE SFT时补ShareGPT4o Image、BLIP3o60k缺失范围，核DALL-E3、rewritten VQAv2、Cambrian v2/MCQ及ScienceQA专门模板。已有review_only先验收再批准。
3. 显式生成Stage2选行/重复采样清单，接初始化和caption t2i/QA i2t；只放大source weight不会恢复重写/筛选语义。
4. 新缓存写自己的新版本目录，不改原bucket；区分raw、候选、合格、配置重复行、实际曝光和唯一图片。

JMaze/VSP等Stage3合成任务不属于这两阶段图文池。RoboTwin2机器人pretrain/SFT计划见 [轨迹计划](../trajectory/robotwin.md)，不与图文SFT混称同一集合。
