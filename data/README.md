# 数据说明入口

更新：2026-11-07。只保留四份专题说明；运行必需登记和有效回归保留，重复报告不放进训练源码。

| 问题 | 唯一说明 |
|---|---|
| 当前V0全量VQA+Caption、读取和验证隔离 | [当前数据](TRAINING_DATASETS.md) |
| JUICE pretrain+SFT集合和缺口 | [参考集合](JUICE_PRETRAIN.md) |
| RoboTwin2相关机器人pretrain+SFT计划 | [轨迹计划](trajectory_datasets/ROBOTWIN2.md) |
| 全部轨迹处理、HWM转换、action/state和验收 | [处理总表](trajectory_datasets/HWM_DATASETS.md) |

`dataset_info.json`维护路径；`processing_info.json`指向历史收据；`trajectory_sources.json`为源库存。删除的十份重复轨迹报告在 `.output/robotwin2_mixed_2gpu_fixed_20261107T083633Z/source/data/trajectory_datasets/` 均有逐字一致的冻结副本；历史输出、快照和运行输入不改写。

5090设置在`training_submit/5090/`；新缓存只写自己的新版本位置，原bucket只读，提交先unset六个代理变量。本次整理不停止本地训练、不覆盖冻结源码、数据或历史输出。
