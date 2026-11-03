# 轨迹任务：统一规则与训练入口

[数据层](../trajectory_datasets/README.md)统一不同来源为 `Episode`；这里用相同规则构造训练样本，不再为每个来源复制生成代码。当前只用主视角 `top`、224×224、英文任务文字。原始数据仍在只读LMDB，日志与检查产物放JFS。

## 先用哪个配置

| 配置 | 用途 | 任务 / 归一化 |
|---|---|---|
| `abc130k_wam_debug.yaml` | 当前英文联合生成对齐样例：1条卷毛巾轨迹 | 7任务，HWM固定仿射表；可用于有界混训 |
| `abc130k_wam_full.yaml` | 同一套规则覆盖ABC train，复用已发布目录 | 7任务，只有有效英文段才生成L任务；同一HWM表 |
| `abc130k_va2v_full.yaml` | ABC train的无语言动作条件视觉预测 | 仅 `world_model_no_language`，HWM仿射；不读取WAM附加标注 |
| `abc130k_debug.yaml` / `abc130k_full.yaml` | 无外部语言段的V/A对照；debug为1条订书机轨迹 | 4任务；旧debug物理边界，full使用HWM表，模式不可混用 |
| `hwm_debug.yaml` / `hwm_full.yaml` | 共用41来源集合，分别为每源1条 / 全部所选train | 4任务，其他来源仍deferred，不自动添加其他来源的WAM段 |
| `hwm_selected_full.yaml` | 本轮12源全部合格train，来源名单见数据层 | 4任务、来源特定HWM仿射、padded 32D；不混入未经确认的英文子任务段 |
| `train_debug.yaml` | 旧无语言段对照的可选2步微型训练模板 | fixed 14D，指向 `abc130k_debug.yaml`；不是正式训练方案 |
| `../../configs/vla/mixed_vqa_abc130k_debug.yaml` | 单卡2步模板，四源各64条QA＋WAM单轨迹七任务 | padded 32D、HWM仿射；不代表全量训练 |
| `../../configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml` | 基础四源全部合格QA＋ABC full七任务；4×8 H20配方 | padded 32D、HWM仿射；ABC全量构造已验证，四节点训练仍待验收 |

这些是**不同数据范围和监督模式，不是待删除的v1/v2备份**。保留无外部标注对照，避免默默改变已有训练配方。修改任务在对应YAML原位维护；临时实验配置和结果放 `outputs/`，不要再复制一套文档。

## 任务规则

令 `T` 为保留帧数、t为锚点、H为可配置horizon；`A_chunk=action_targets[t+1:t+H+1]`，每行对齐目标观测，不包含t。默认stride=1，逐个有效帧生成；不会每条轨迹或每个语言段只取一条。

| 任务 | 干净条件 → 目标 | 边界 |
|---|---|---|
| `action_policy` | V_t + L_goal → A_chunk | 动作窗口 |
| `goal_prediction` | V_t + L_goal → V_(T-1) | 每个有效非末帧；H不参与，末帧不默认表示成功 |
| `world_model` | V_t + L_goal + A_chunk → V_(t+H) | 已知动作全部有效，目标主图有效 |
| `world_model_no_language` | V_t + A_chunk → V_(t+H) | 与 `world_model` 相同窗口要求，但不使用或筛选语言 |
| `inverse_dynamics` | V_t + L_goal + V_(t+H) → A_chunk | 可选，默认YAML未启用 |
| `joint_va` | V_t + L_goal → V_(t+H) + A_chunk | V/A同时作为目标，不给干净未来答案 |
| `joint_la` | V_t + L_goal → L_sub + A_chunk | 同一英文段内的完整窗口 |
| `joint_lv` | V_t + L_goal → L_sub + V_(t+H) | 同一英文段内，不需要动作标签 |
| `joint_lva` | V_t + L_goal → L_sub + V_(t+H) + A_chunk | 同一英文段内的完整窗口 |

- 默认H=16、`tail=drop`。非L任务可选 `tail=pad`，短尾动作补零并置mask无效，不重复最后动作冒充真值；相应视觉目标取可用末帧。无任何有效动作的窗口不生成动作目标。
- L任务必须 `tail=drop`，满足 `segment.start <= t` 且 `t+H < segment.end_exclusive`；跨段窗口不生成L任务，原V/A任务仍可保留。
- `L_sub`是**当前阶段英文描述**，不是下一段指令或完整计划；V目标是 **t+H一张未来主图**，不是阶段末帧或H帧视频。具体动作行和边界见[七任务实物示例](../../example/README.md)，loss见[混训损失](../../docs/MIXED_TRAINING_LOSS.md)。
- `require_success`需有可靠成功标签才能开启。缺失或错位语言段不回退到中文/全局指令；来源校验见[语言标注](../trajectory_datasets/LANGUAGE_ANNOTATIONS.md)。
- H按保留步而非秒计算；去静态帧后不能假定全来源等间隔。数据划分先于窗口构造，任务不跨episode。

### 无语言动作条件视觉预测

`world_model_no_language` 是新增可选任务，不替换 `world_model`，也不改变现有七任务训练配方。样本的 `condition` 只有 `vision/action/action_mask`，`target` 只有 `future_vision`；例如t=100、H=16时，以主图100和动作行101至116预测主图116。ABC的动作仍是观测关节目标加主手夹爪值，不改成猜测的控制指令。

构造代码复用 `juice/data/trajectories/dataset.py`，跳过未使用指令的英文、未知token和长度筛选，不要求英文子任务段。训练bridge沿用HWM归一化及32D补零；空文本仅作张量接口占位，模型的语言条件mask关闭。动作保持干净条件，只启用 `lambda_img * L_V`，没有动作或文本生成损失；V是未来图像特征，不是直接像素输出。

启用时使用 `abc130k_va2v_full.yaml`，并在训练配置中设置 `vla_tasks: {world_model_no_language: 1.0}`、相同的 `action_horizon`。与其他任务混合时，两份配置中的正权重任务集合必须一致。新增任务ID追加在任务表末尾，旧ID不变；新增目标embedding会改变checkpoint形状，不能把旧checkpoint当成兼容续训。

CPU规则回归：`CUDA_VISIBLE_DEVICES='' python -m unittest tests.test_trajectory_va2v -v`，覆盖动作/图像对齐、无效窗口、尾部mask、语言屏蔽、32D补零及仅视觉loss；不下载模型或读取真实数据。

#### ABC真实数据构建验收（2026-11-02）

取train清单按pack/key排序的前 **1,000条真实轨迹**，覆盖6类原始任务；不是1,000个重复抽样窗口，也不是ABC全量验收。H=16、stride=1、tail=drop，仅主视角。

| 指标 | 实测结果 |
|---|---:|
| 成功构造的有效任务窗口 | **2,780,495** |
| 初始化、动作校验和内存窗口构造 | **43.20秒**，1个CPU rank × 8 I/O线程 |
| 实际取样验收 | **1,000/1,000通过**，每条轨迹取一个中间窗口 |
| 当前图＋未来图实际解码 | **2,000张通过，0失败** |
| 串行读图、归一化及训练batch准备 | **645.89秒**，不含模型编码/训练 |
| 仓库CPU回归 | **521项，无失败，1项跳过** |

验收同时检查动作目标步对齐、HWM仿射、14D补零至32D、不使用源指令、仅视觉目标计数。**构建成功是本轮指标，不代表278万个窗口的全部图像已经逐张验收，更不代表训练收敛或训练速度。** 未启动GPU/模型/优化器，未复制或修改bucket数据，也未保存训练样本筛选索引。

证据与复现脚本统一在 `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/development/abc130k-va2v-20261102/`：`report.json`为验收结果，`tasks.yaml`为有界配置，`validate.py`可用juice环境执行，两个log分别记录真实数据验收和CPU回归。脚本只保存报告和配置，不导出窗口媒体。

## 训练时如何加载

```text
mixed_training + trajectory_config
  → make_mixed_loader → TrajectoryStream → build_task_dataset
  → CPU/Gloo按rank分工读取Episode、动作与英文段
  → 过滤后汇合紧凑episode＋规则＋锚点区间
  → 训练时按域/任务采样，读取主图与动作
  → trajectory_data分别编码条件/目标 → 整步分域loss
```

每次启动/恢复重新生成内存任务描述，不是每batch重扫，也不预写每窗口 `.pt`。正常锚点用range，异常mask用紧凑数组；图片懒加载。已实现跨rank协作、LMDB批量读取、按长度分块与有界I/O，32卡配方使用32×16；方法与最终耗时只在 [数据加载报告](../../DATA_LOADING_OPTIMIZATION.md) 维护。

原始图像保留 `[1,3,224,224]`，编码时为 `[B,3,224,224]`；不拼其他相机。输入英文与目标英文独立编码。语言段或规则改变后重新构建，不复用旧筛选结果。

原始训练bridge支持 fixed / padded连续动作，要求显式归一化契约及provenance。ABC及本轮12源入口沿用来源特定HWM仿射、允许结果超出[-1,1]；未确认的deferred来源拒绝训练。padded允许跨来源宽度不同，但来源内部字段/语义必须稳定，且不支持逐字段部分有效标签。详细边界见 [动作手册](../../docs/ACTION_INTERFACES.md)。

## VQA＋ABC混训

有界debug和full使用同一任务规则，但数据范围不同。当前本地完整模型100步与已提交32卡版本的对应关系见 [训练数据台账](../TRAINING_DATASETS.md)；不要把debug的单条轨迹数量当full数据量。

启动命令、32卡资源和恢复分别维护在 [训练手册](../../docs/TRAIN.md) / [集群手册](../../training_submit/H20/README.md)。VQA答案与轨迹任务共用一套模型、AdamW、EMA；整步目标、独立时间和日志口径见 [混训损失](../../docs/MIXED_TRAINING_LOSS.md)。本页不复制测试流水账或GPU性能数字。

## CPU检查：一个入口

在仓库根目录、juice环境运行；先确认 `outputs` 指向JFS，不下载模型、不启动训练：

```bash
CUDA_VISIBLE_DEVICES='' python -m data.trajectory_tasks.inspect
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m data.trajectory_tasks.inspect --joint --anchor 300 --check-tokenizer
```

默认预览一条ABC英文轨迹；`--joint`比较同一锚点的联合任务和段边界。预览只接受有界配置，普通模式最多16条、Joint限定单条；full配置在打开数据前拒绝。目录规模用 `python -m data.trajectory_datasets.status` 查看；完整七任务规模看 [项目数据表](../../README.md#轨迹数据)。

## 扩展位置

新来源实现Episode adapter；新任务在 `juice/data/trajectories/dataset.py` 声明条件、目标、H和边界，并同步 `juice/train/vla.py` 路由与测试。修改YAML选择任务和权重，不让来源reader知道具体训练任务，不复制一套生成器。总体职责见 [技术路线](../../TECHNICAL_ROADMAP.md)。
