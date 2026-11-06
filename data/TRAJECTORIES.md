# HWM 轨迹数据清单与适配入口

本文保留2026-10-27的HWM路径调查与分类口径，**目录数不是轨迹数**。后续原生加载已覆盖12类reader、41项配置，详见[数据层](trajectory_datasets/README.md)；当前状态以status查询为准，不在此重复后台进度。

当前专项：[动作归一化审计](trajectory_datasets/ACTION_NORMALIZATION.md) · [ABC英文适配及其他来源语言调查](trajectory_datasets/LANGUAGE_ANNOTATIONS.md) · [七任务示例](../example/README.md)。本页记录只读来源调查，不代表所有来源均已加入训练；实际选择见[训练数据台账](TRAINING_DATASETS.md)。

2026-11-05 的 [RoboTwin 2 机械臂统计](trajectory_datasets/ROBOTWIN2.md) 单独维护五种版本及同家族候选；新版 HWM 的八项新增线索不覆盖本页旧快照或原清单。

## 从哪里查

- ABC数据入口：`data/dataset_info.json` → `datasets.abc130k`；完整来源清单见 `data/trajectory_sources.json`，扫描与验收报告见 `data/processing_info.json` → `trajectory_inventory`。
- 路径明细：`data/trajectory_sources.json`。`data_base` 是本次核对的 bucket 根目录；`sources.<名称>.path_patterns` 保留完整路径/通配规则，辅助指令与参考图路径单独记录。
- 核对快照：**2026-10-27 19:05:55，北京时间**。HWM 本地提交为 `6330da1f47b7521aab7cad7d24a9a5c22c6a8801`，清单还保存源配置 SHA256 和代码行号；它们不是数据集本身的版本号。
- 范围：HWM `starVLA/config/dataset_specs.py` 中全部 **41 项配置、12 类 reader**，包括未进入默认混合的配置。另记 RoboTwin LeRobot、AgiBot 历史路径和待确认的 EgoSuite；不把示例占位路径当成已有数据。

HWM 的共享配置通过 `HOLOBRAIN_DATA_BASE` 定位数据，缺省只是 `./data`。本次绝对根目录来自其 Piper 本地 debug 脚本，并已在本机核对；不是 HWM 对所有机器固定使用的默认路径。

## 有哪些轨迹数据

以下领域描述依据 HWM 配置/reader；“目录数”是本次规则命中的候选包、任务或 shard 根目录，**不是轨迹条数，也不是帧数**。

| 数据类 | HWM 配置项数 | 类内去重目录数 | 涉及领域 / 形态 |
|---|---:|---:|---|
| RoboTwin 1.0 / 2.0 | 6 | 17 | 多机器人仿真操作；ALOHA、Piper、UR5、ARX、Franka |
| ABC-130K | 1 | 938 | `yam_dual_arm` 双臂操作；配置分别引用 train / val |
| AgileX / Horizon / Challenge | 9 | 598 | 真实机器人操作、自采桌面任务、抓取、收纳、叠衣等 |
| AgiBot | 1 | 214 | 双臂机器人操作；配置指向去静态帧版本 |
| DROID | 1 | 11 | 多采集机构的真实机器人操作；配置只取 success |
| EgoDex | 1 | 7 | 第一视角人手轨迹、手部关键点与相机几何；不是直接的机器人控制动作 |
| InternData A1 | 2 | 694 | ARX Lift2 / AgileX Split Aloha 两种机器人配置 |
| LIBERO | 4 | 4 | 仿真操作；goal / object / spatial / 10 |
| Table30v2 | 4 | 29 | 多机器人桌面操作；UR5 / ARX5 / ALOHA / DOS W1 |
| BEHAVIOR | 2 | 100 | 仿真操作与导航，两类配置各 50 个目录 |
| RH20T | 7 | 15 | 多机器人操作；Flexiv / UR5 / Franka / KUKA 等配置 |
| RoboCasa | 3 | 350 | 厨房仿真操作；pretrain / MimicGen / target |
| **共享目录清单合计** | **41** | **2,977** | 仅按路径字符串去重，尚未按 episode / 内容去重 |

`agilex` reader 的九项为 `challenge`、`challenge_finetune`、`challenge_self_collect`、`horizon_grasp_anything`、`horizon_beijing`、`horizon_beijing_piper_x`、`horizon_shanghai`、`horizon_shanghai_fold_clothes`、`agilex`。其余各项名称、机器人设置与路径规则均在 JSON 明细中，无需从文档重建路径。

**规模统计分来源更新**：ABC索引/元数据统计共107,524条、302,500,990个保留时间步；后续12源目录和RoboTwin相关来源已有单独统计，见上述专项入口。旧JSON中的 `null` 保留原调查口径，不代表最新目录仍未统计。未知数量不是0，目录数不能直接估算训练步数或时长；ABC七任务窗口统计见项目README。

### 共享 LMDB 清单之外的线索

| 来源 | 已确认内容 | 边界 |
|---|---|---|
| RoboTwin FastWAM LeRobot overlay | 已找到数据目录及 `meta/info.json`；元数据声明 **2,500 episodes、549,787 frames、50 FPS**，包含 state / action 与三路相机字段 | 只读了元数据，没有逐个验证 Parquet / MP4；可能与 RoboTwin LMDB 重叠，不相加；`total_tasks=921032` 的含义/一致性待核对，不作为已确认任务数 |
| AgiBot 历史统计脚本目录 | HWM 统计脚本引用的另一处 LMDB 根目录在本机可见 | 不是共享训练目录所用的过滤版，版本与重复关系待确认，不计入上表 |
| EgoSuite | HWM 已有专门 reader 和配置 | 文档中的 `data/egosuite` 只是示例；本次候选 bucket 位置不可见，实际来源待确认 |

这三项的位置、来源代码和验证范围在 `additional_sources`，不会自动成为 uflow 的可训练 `datasets` 条目。

## 原路径调查检查范围（2026-10-27）

1. 静态解析 HWM 配置，保留原始 glob、排除规则、机器人设置和辅助指令路径；没有导入或运行 HWM 训练配置。
2. 只展开配置指定的有限层级目录，不递归扫描图片树、不做全盘 `du`。41 项均命中目录，但其中一个 Beijing 通配规则没有命中，见下文。
3. 每项只读打开字典序第一个包的 `index`，检查索引记录数，非空时安全解析一条基础索引；采用 `readonly=True, lock=False, create=False`，没有读取动作数组或解码图片。
4. 41 次代表包索引打开均成功；ABC-130K 与 `horizon_grasp_anything` 的首包索引为空。**这不说明整个来源为空，也不能证明其余包可用**。包级计数保存在 `representative_pack`，不冒充来源总量。

## 与当前 VQA 加载有什么不同

HWM 的轨迹 LMDB 通常分为 `index / meta / image / depth`：索引按 episode 保存 `uuid / num_steps / task_name` 等信息；meta 保存观测、关节/位姿、相机及语言信息；image/depth 按时间步保存。具体字段、图片编码、分片和动作处理依 reader 而异，depth 也不一定使用。

**同样是 LMDB，不代表能直接交给当前 `lmdb_vqa`。** 轨迹需要按 episode 取连续时间窗口，保留历史/未来观测、动作、状态及有效掩码；EgoDex 等人手轨迹还需要单独确认几何表示与重定向。现由独立轨迹adapter只读加载，不经过 `lmdb_vqa`，不要求打tar或迁移。

## 原清单风险与当前处理边界

- **划分**：HWM路径包含ABC train/val和EgoDex test；uflow已按split隔离，不能把原glob直接混入train。
- **重复与过滤**：Grasp-Anything与Beijing/Piper-X共享54/2个目录；RoboCasa两个pretrain配置共享300个目录，但mobile/mimicgen过滤不同。uflow保留过滤并按物理包＋UUID去重，不声称跨路径内容去重。
- **来源范围**：HWM共享filter_list只选39项，未含Shanghai fold clothes与BEHAVIOR navigation；uflow清单保留41项，不复制HWM采样权重。
- **路径例外**：原HWM的7项RH20T指令相对路径不可见；当前原生reader从可用元数据读取并已抽查，不表示此外部语言库已修复。Beijing的 `*-place_object_to_blow-*` 规则无匹配，仍需核对。
- **后续验收**：全量媒体/动作质量、时长、语义与归一化、许可和跨源评测隔离仍需分别确认。路径可见、目录ready、抽样通过和训练验证不能混为一谈。

ABC独立全目录的轻量证据快照为 `trajectory_datasets/abc130k_summary.json`；各来源规模、选源和准备方法统一见[数据层](trajectory_datasets/README.md)。具体任务只维护[七任务示例](../example/README.md)，原始调查证据留在JFS，不重复抄录历史计数。
