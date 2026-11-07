# 数据说明入口

更新：2026-11-07。只保留四份专题说明；配置、脚本、JSON登记及历史验收输出保留。

| 问题 | 唯一说明 |
|---|---|
| 当前V0全量VQA+Caption、读取和验证隔离 | [当前数据](TRAINING_DATASETS.md) |
| JUICE pretrain+SFT集合和缺口 | [参考集合](JUICE_PRETRAIN.md) |
| RoboTwin2相关机器人pretrain+SFT计划 | [轨迹计划](trajectory_datasets/ROBOTWIN2.md) |
| 全部轨迹处理、HWM转换、action/state和验收 | [处理总表](trajectory_datasets/HWM_DATASETS.md) |

`dataset_info.json`维护路径；`processing_info.json`指向历史收据；`trajectory_sources.json`和`robotwin2_inventory.json`保留调查快照。旧MD已合并，历史JSON中的原文档名称按当时记录理解，不改冻结实验路径。

5090设置在`training_submit/5090/`；新缓存只写自己的新版本位置，原bucket只读，提交先unset六个代理变量。本次整理不停止本地训练、不覆盖冻结源码、数据或历史输出。
