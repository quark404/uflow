# LIBERO与RoboTwin2的预训练 / 后训练选源配方

日期：2026-11-05。这两份YAML是**数据选源与隔离配方**，不是 `TrainConfig`、轨迹collection YAML或集群提交配置；当前标记为 `draft_not_launchable`。它们记录“用哪些、留哪些、接入前缺什么”，没有启动训练，也没有真正生成划分manifest。

| 路线 | 预训练 | 后训练 | 建议 |
|---|---|---|---|
| [LIBERO](libero.yaml) | 核心DROID 39,481条；条件扩展RoboCasa非移动非MG 21,237条、MG 436,964条 | Spatial439、Object464、Goal432、Long382；四个suite各自从同一预训练checkpoint后训练 | **建议先做公开可比的主结果**，但需要打通动作表示和仿真评测 |
| [RoboTwin2-Piper](robotwin2_piper.yaml) | Beijing69,568＋Shanghai9,944＋fold-clothes23,967，共103,479条去重/留验证前库存 | Piper clean5,333条；noise7,996条全部保留，作为默认关闭的扩展实验 | 和现有大规模Piper来源更匹配，适合第二条双臂路线；**不冒充默认ALOHA50任务成绩** |

## 为什么这样选择

**先LIBERO是实验顺序建议，不是已经证明它会比RoboTwin训练效果好。** LIBERO的四个suite可分别对照；先验证单臂动作执行、视频/动作联合预训练是否提升成功率。RoboTwin2-Piper则利用我们已有的真实双臂Piper库存，检验真实预训练到仿真任务的迁移。

两个目标的本体不能混淆：

- LIBERO官方环境默认单臂 `Panda`、`OSC_POSE`、20Hz。DROID的Panda是核心候选，但当前JUICE reader提供的是**绝对关节目标**，不是LIBERO末端命令；要明确跨阶段动作布局以及仿真控制适配。
- RoboCasa有多种机器人设置，包括PandaOmron；`mobile=False`只是记录过滤，**不能证明整个现有语料与LIBERO同本体**。因此两项RoboCasa放在 `conditional_sources`，确认后才升为实际选源。不确认时LIBERO核心只有39,481条，不能宣传成已可训练49.8万条。
- 条件RoboCasa两源全部确认且接入后，LIBERO候选库存最多为**497,682条、去重/验证前**。这是选源计划的潜在数量，不是已接受的训练数量。
- 当前RoboTwin官方榜单固定 **Aloha-AgileX、50任务×50条clean示范**，并分别评测clean/randomized。我们已有大规模真实来源主要是Piper，不是已核实的同本体ALOHA集合。
- 因此第二份配方显式选择**RoboTwin2-Piper、现有27任务库存**。如果必须做默认ALOHA50任务榜单，这份不能直接用；应先核实同本体真实来源，再另建ALOHA路线，不把Horizon Piper强行改名。

## 预训练如何划分

- 两份配方都将 `robotwin*`、`libero_*` 整体排除出预训练：benchmark示范只在相应后训练阶段使用。
- 预训练先去别名/内容重复，再按**采集session优先、完整episode兜底**固定留5%开发验证，seed4242；划分必须早于窗口展开。当前只是规则，manifest尚未生成，不能据此称已隔离完成。
- 跨来源身份按 `resolved_pack + UUID` 处理；这只能去路径别名，另需跨路径内容重复检查。
- LIBERO不把四个suite无说明地混成一个后训练模型；每个suite独立训练、独立评测。1,717条是四个目录的合计，不是每个模型的数据量。
- 源采样概率只是建议：LIBERO扩展全部验收后 DROID/RoboCasa/MG为50%/15%/35%；Piper Beijing/Shanghai/fold为50%/20%/30%。不按轨迹数直接决定概率，避免单一大源垄断batch；实际训练转换时再落实采样器。

## 后训练如何划分

### LIBERO

`posttrain.groups`分别指定四套来源，不使用RoboTwin示范。现有LIBERO LMDB经过过滤，数量不是每suite都正好500条；正式对照前要核查官方数据版本、任务/示范身份和预处理差异，不能简单给目录贴“官方标准完整集”标签。

后训练主要监督是 `action_policy`。先保留预训练checkpoint及独立action schema信息，不将预训练关节目标默默解释为后训练EEF命令。可增加视觉辅助loss，但不作为当前配方默认项。

### RoboTwin2-Piper

默认后训练只取 `aloha_piper_27tasks_clean_200` 包，5,333条；`aloha_piper_27tasks_noise_300` 的7,996条保留为扩展实验。两种配方都需要用独立评测环境seed，不能拿noise训练示范本身当测试集。

**现有 `hwm_selected.yaml` 会同时加载clean和noise。** 配方中的pack选择是待落实的manifest/过滤规则，当前collection loader不能仅靠这些新增键完成过滤。不要直接加载旧collection然后声称是clean-only。

最终评测与开发seed分开；最终seed不用于反复选择checkpoint。Piper评测明确报告任务列表、本体、clean/noise训练数量和评测条件，不与默认ALOHA榜单混报。

## 当前哪些可以直接跑

**两份配方现在都不作为一键训练入口。** 本次没有选择GPU数量、micro、总batch、学习率、步数或提交项目，因此没有新增5090设置，也没有改历史提交配置。

| 路线 | 主要接入缺口 |
|---|---|
| LIBERO | DROID/LIBERO/RoboCasa在现有原生入口仍为deferred归一化；关节/EEF表示转换及checkpoint契约；RoboCasa本体确认；四suite rollout评测 |
| RoboTwin2-Piper | 三个真实来源的逐episode本体验收；真实/仿真夹爪和控制转换；clean-only过滤manifest；Piper资产、任务和评测版本 |
| 两者共同 | 独立train/val manifest、内容去重、有界图像/动作/英文/训练bridge验收、评测seed冻结 |

`supervision.proposed_action_horizon_retained_steps=16`沿用当前任务层的保留步口径，**不是两种benchmark均相同的时间长度**，也不等于控制频率已经对齐。当前均不启用尚未接入的时序语言目标，也不把episode末帧自动当成功标签。

通过这些门槛后，再将选源配方转换为现有collection/task/训练配置。硬件专用启动配置按项目约定放 `submit_config/5090/`，不在本目录写提交脚本。

## 依据

- [HWM来源总览](../HWM_DATASETS.md)、[RoboTwin本体库存](../ROBOTWIN2.md)、[动作语义](../ACTION_NORMALIZATION.md)。
- 现有来源定义：`data/trajectory_sources.json`；目录版本：`data/processing_info.json` 的 `trajectory_inventory`。精确规模复用这些目录报告，不是新扫描结果。
- 官方LIBERO环境：`https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/master/libero/libero/envs/env_wrapper.py`，本次读取默认Panda/OSC_POSE/20Hz。
- 官方RoboTwin榜单：`https://robotwin-platform.github.io/leaderboard`，本次核查默认ALOHA设置和训练示范预算。
- 官方RoboCasa机器人设置：`https://raw.githubusercontent.com/robocasa/robocasa/main/robocasa/environments/kitchen/kitchen.py`，本次读取多机器人/PandaOmron分支；这不是现有LMDB全集本体已经验证的证据。

上述网络来源按2026-11-05读取，训练/评测落地时还需固定代码提交和资产版本。回归检查仅验证配方结构、已登记来源、阶段隔离、计数和阻塞标记，不冒充真实数据或rollout验收。
