# Horizon Manipulation

代码：`juice/dataloader/trajectory/horizon_manipulation/<来源ID>.py`。
各行均支持双臂joint14、EEF7-14、EEF8-16和独立observed state；不是合并媒体库。

| 来源ID | 本体/处理区别 | Norm |
|---|---|---|
| challenge | 来源自有中文任务ID→英文映射 | 本源HWM |
| challenge_finetune | 来源自有英文任务映射 | 本源HWM |
| challenge_self_collect | 保留原指令 | 本源HWM |
| horizon_beijing | Piper URDF；排除Piper-X包 | 本源HWM |
| horizon_beijing_piper_x | 固定Piper-X URDF/TCP | 本源HWM |
| horizon_grasp_anything | 额外grasp指令；库存为Beijing别名 | 本源HWM |
| horizon_shanghai | 固定Shanghai setting | 本源HWM |
| horizon_shanghai_fold_clothes | 折衣来源 | 本源HWM |
| agilex | 关节/夹爪存在异常极值，暂停训练使用 | 本源HWM，未通过关节验收 |
| horizon_pnp | PnP来源 | 本源HWM |
| horizon_shanghai_lowcam | 相机/setting独立 | 本源HWM |
| horizon_shanghai_highcam | 相机/setting独立 | 本源HWM |
| horizon_shanghai_piper_x | Piper-X来源 | 本源HWM |
| horizon_giga_piper | Giga来源 | 本源HWM |
| horizon_giga_piper_x | Giga Piper-X来源 | 本源HWM |
| horizon_agilex_piper | AgileX Piper来源 | 本源HWM |
| horizon_wuwen_piper_x | Wuwen Piper-X来源 | 本源HWM |

本源HWM指固定 `hwm_contracts.json` 各行的joint/gripper scale/shift，不是整个家族一张表。
Action有master夹爪时取master，否则observed；state始终observed。
旧 EEF8/no_state 配方使用逐来源×本体×臂×XYZ 的 train min/max，已发布的统计见[历史记录](../../../normalization/progress.yaml)；新版 `p1/p99` 发布见[发布台账](../../../releases.yaml)。
同地区的Piper与Piper-X独立选源/URDF/上下界；旧EEF8无表视图仍用XYZ米，EEF7 XYZ统计TODO。
Grasp别名不能独立假定一个本体，也不能重复计数；选源/包UUID去重遵守既有配方。
必验：相机、Piper旧版/X的URDF/TCP、master缺失路径、别名去重、英文任务映射。
按 [总流程](../../README.md) 验证后再选入训练。

历史抽样：17源各1条bucket实样的三表示、独立state、归一化反向和五任务通过；不是全量关节验收。
原始 `agilex` 曾发现夹爪约 1895.83、关节约 33088.40 的异常值，旧配方因此从 19 源减为 18 源；其中 `horizon_agilex_piper` 仍保留。
