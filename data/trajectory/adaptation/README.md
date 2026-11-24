# 轨迹适配与验收

**Legacy / Frozen**：[旧关节检测结果](joint-check.md)与[逐源快照](joint-check-progress.md)仅用于追溯候选索引；新版清洗与发布状态见[发布台账](../releases.yaml)。

按用途分为 [pretrain](pretrain/README.md) 和 [posttrain](posttrain/README.md)；
这只是数据说明分类，不会改变选源配置或自动把数据加入训练。来源ID、路径和版本
仍以 inventory/来源配置为准，不另建媒体副本。

| 类别 | 来源数 | 当前接口 | 逐源台账 |
|---|---:|---|---|
| ABC/YAM | 1 | joint/EEF7/EEF8；旧ABC reader保留 | [abc130k](pretrain/abc130k/README.md) |
| Horizon/Piper | 17 | joint/EEF7/EEF8 | [horizon_manipulation](pretrain/horizon_manipulation/README.md) |
| RoboTwin | 7 | joint/EEF7/EEF8 | [RoboTwin1](pretrain/robotwin1/README.md) / [RoboTwin2](posttrain/robotwin2/README.md) |
| Table30 | 4 | joint/EEF7/EEF8 | [table30](pretrain/table30/README.md) |
| InternData | 2 | joint/EEF7/EEF8；Lift2库存不完整 | [interna1](pretrain/interna1/README.md) |
| DROID | 1 | 单臂joint/EEF7/EEF8 | [droid](pretrain/droid/README.md) |
| RH20T | 7 | 单臂joint/EEF7/EEF8 | [rh20t](pretrain/rh20t/README.md) |
| AgiBot | 1 | 原生joint20；全身EEF待设计 | [agibot](pretrain/agibot/README.md) |
| BEHAVIOR | 2 | 原生joint20+mobile3；训练norm待补 | [behavior1k](posttrain/behavior1k_lmdb_data/README.md) |
| LIBERO | 4 | native控制读取、EEF转换审计；不猜joint | [libero](posttrain/libero/README.md) |
| RoboCasa | 3 | native控制读取、EEF转换审计；不猜joint | [robocasa](pretrain/robocasa/README.md) |
| RoboDojo | 1 | 原始 LMDB 接口已登记，训练表示待验收 | [robodojo](posttrain/robodojo/README.md) |

原有49个机器人action来源；EgoDex仅保留历史登记，不进入 `action_sources()`。RoboDojo 不计入现有来源数。
“接口支持”不等于已验收全量/实体标定/仿真成功，更不等于自动加入训练。
历史 RoboTwin 训练配方的20源pretrain、5源posttrain和VQA+ABC选源不因文档分类而改变。

## 当前验收

2026-11-14：37个来源各1条bucket实样，111组三表示/独立state/窗口/归一化反向检查、
555次五任务加载通过；7个控制源各1条原生加载通过，但正式EEF norm仍待批准。
Lift2、AgiBot和BEHAVIOR两源的旧catalog存在失败包，不能宣称全量可训。
离线回归和打包安装通过；本次没有新增GPU短训或仿真验收。
可选的HWM现场FK数值对照需要其 `pytorch3d` 依赖，当前基础环境缺少该包，未完成这一项；
不将来源参数回归或实样可读误称为完成了该额外对照。

实样报告保存在：
`/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/2026-11-14/dataset_categories_151522/`
的 `robotwin_load.json`、`trajectory_load.json`、`control_native_load.json`；
类别文档只维护结论，不复制原始日志。

## 表示与归一化口径

- joint按本源原始关节顺序，夹爪保留本源单位；不能按名称统一套Piper参数。
- EEF7每臂 `[xyz,rotvec_xyz,gripper]`，rotvec不是RPY；EEF8每臂 `[xyz,qwxyz,gripper]`。
- joint使用固定HWM `joint_min_max` 表中的 **scale/shift**，`z=(raw-shift)/scale`，反向乘scale加shift，不clipping。
- 旧 EEF8 默认 XYZ 为米，单位四元数不做 affine，夹爪取本源 HWM 参数。
  旧 19 源和 RoboTwin2 ALOHA 的训练集 XYZ min/max 须显式选用匹配统计，不能跨源套用；
  新版发布使用源自带的 `norm_stats.json`，不叠加旧 XYZ。
- **全部EEF7 norm仍为TODO**：旧 `rotvec/π` 只是历史实验配置，不是已确认的来源统计。
- action取未来目标，state独立取anchor t观测；两者若同表示，用同一参数但不同原始值。
  验证集不得用于拟合参数；不丢躯干、底盘、head或有效维mask。

逐数据集接入及验收流程见[数据接入规范](../../../.agent/instructions/data.md)。
