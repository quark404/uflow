# RoboTwin 2 相关机械臂数据

更新：2026-11-07；库存沿用2026-11-05快照。本文统一维护 **RoboTwin2相关 pretrain + SFT计划**，不按动作维度/厂商混本体。明细见 [robotwin2_inventory.json](robotwin2_inventory.json)，实际当前V0仍仅用ABC轨迹，不因为本页计划自动扩源。

## 直接可对照的 RoboTwin 2 数据

| 来源 | HWM 机器人设置 | train 轨迹 | 保留时间步 | 任务名数 | 目录入口 |
|---|---|---:|---:|---:|---|
| `robotwin2_0` | `aloha_v2`，ALOHA/AgileX 路径 | 29,340 | 6,750,494 | 50 | 已发布 bucket |
| `robotwin2_0_piper` | `piper` | 13,329 | 1,913,920 | 27 | 已发布 bucket |
| `robotwin2_0_ur5_wsg` | `ur5_wsg` | 2,032 | 301,619 | 47 | 原 JFS catalog |
| `robotwin2_0_arx_x5a` | `arx_x5a` | 2,306 | 367,460 | 49 | 原 JFS catalog |
| `robotwin2_0_franka_panda` | `franka_panda` | 2,269 | 335,408 | 48 | 原 JFS catalog |

现有 `hwm_selected.yaml` 中的两个 RoboTwin 2 来源合计 **42,669 条**；五种机器人版本合计 **49,276 条**。不同本体不能混成一种数据量，任务/步数不跨源去重。后三种已补对应HWM FK/TCP数值转换，但归一化、训练和rollout仍未验收，不因目录complete或FK能运行就称GPU训练就绪。

配置媒体入口为 `/horizon-bucket/robot_lab2/datasets/all_data/robotwin2.0/`，经目录映射后，catalog 中的实际包根目录分别为：

- ALOHA v2：`/horizon-bucket/robot_lab2/users/xuewu.lin/robotwin2.0/`；clean 4,474 条，randomized 十片 24,866 条。
- Piper：`/horizon-bucket/robot_lab2/users/tianwei.lin/data/robotwin2/data/`；clean 5,333 条，noise 7,996 条。

其他子目录在 JSON 和原 `../trajectory_sources.json` 中。采用现有完整 catalog，不叠加旧 JFS 的 ALOHA v2 部分失败计数。

## 同机械臂家族候选

| RoboTwin 2 对照组 | 我们已有的相关来源 | 每来源 train 轨迹 | 尚需核实 |
|---|---|---|---|
| ALOHA v2 | RoboTwin 1.0 | 1,700 | HWM 引用同一个 ARX5 命名 URDF，但夹爪归一化和数据版本不同 |
| Piper | Challenge finetune / self collect | 100 / 149 | 底座、关节顺序、夹爪和相机 |
| Piper | Horizon Grasp-Anything / Beijing | 5,839 / 69,568 | 两者有路径别名，不能直接相加 |
| Piper | Horizon Shanghai / fold clothes | 9,944 / 23,967 | 任务范围与相机布局不同 |
| Piper | AgileX / Table30 ALOHA | 15,193 / 10,554 | AgileX 夹爪语义未解决；Table30 ALOHA 的 URDF 实际是 Piper |
| Piper 变体 | Challenge / Beijing Piper-X | 1,588 / 22,929 | Piper-old / Piper-X 各自 URDF，不当作标准 Piper |
| Piper 变体 | InternData AgileX Split ALOHA | 已读部分 66,096，完整数未知 | catalog 有包失败；不能计入可加载全量，也不是相同双臂安装 |
| UR5+WSG | Table30 UR5 / RH20T UR5 / UR5-v2 | 3,073 / 513 / 1,545 | 单双臂、夹爪、末端与控制单位 |
| ARX X5A | Table30 ARX5 | 6,250 | URDF 为 X5A recorded-EE，需核对关节/EE目标 |
| Franka Panda | DROID / RH20T Franka | 39,481 / 622 | DROID 为单臂；RH20T 具体型号与夹爪未确认 |

七组标准 Piper 家族候选（不含 Piper-old、Piper-X、Table30、InternData）原记录 **124,760 条**，按物理包＋UUID去除 **5,273 条**别名后为 **119,487 条**。这是候选集合规模，不是已确认相同硬件或全部可训练数量；也未做跨路径内容去重。

若再包含 Challenge 的 Piper-old 和 Beijing 的 Piper-X，九组候选按相同别名规则去重后为 **143,438 条**；其中包含不同机械臂变体，不能称标准 Piper 数量，不与七组数量相加。

**ABC-130K 不计入同机械臂数量**：HWM 配置引用 `yam_dual_arm`，不是上述 RoboTwin 2 机器人。ALOHA v2 的 URDF 名含 ARX5，真实 Piper 的 URDF 则是 Piper；不能因为同为 14 维就强行合并。

## 新版 HWM 提供的八组线索

用户提供的 `hwm-main.zip` 已解压到与 JUICE-Code 并列的 `/home/users/yaoting.huang-labs/hwm-main/`。归档注释标识 `459c913e…`，不是独立 Git 核验；源配置共 49 项，旧清单 41 项保留不改。

| 新来源名 | 机械臂设置 | 本机命中的候选目录 |
|---|---|---:|
| `horizon_pnp` | Piper-X 405/455 | 9 |
| `horizon_shanghai_lowcam` | Piper 435 low | 61 |
| `horizon_shanghai_highcam` | Piper 435 high | 141 |
| `horizon_shanghai_piper_x` | Piper-X 405/455 | 37 |
| `horizon_giga_piper` | Piper 435 low | 48 |
| `horizon_giga_piper_x` | Giga Piper-X | 120 |
| `horizon_agilex_piper` | AgileX Piper | 164 |
| `horizon_wuwen_piper_x` | Piper-X 435 | 157 |

这些是命中目录，不是轨迹数；新旧Shanghai可能重叠，不当八套全新语料。新名称没有全量新catalog/正式训练，轨迹数仍为`null`；本次已补对应Piper/Piper-X的固定URDF转换契约，不等于全集媒体验收。

## 统计依据与下一步

- 复用现有 `catalog.json` 和只读 SQLite，核对 train/ready 行数、时间步和任务名；本次不解码图片、不读取动作、不重扫原始媒体。
- 已发布目录在自有 `-labs/catalog/hwm_selected/v1_20261103_e96b0d2bddba/`；后三种 RoboTwin 和其他历史来源在 JFS `uflow-data/trajectory_catalogs/hwm_native_v1/`。它们不是媒体副本。
- 先确定评测/训练采用 RoboTwin 2 哪个 embodiment，再核对对应 URDF、关节顺序、夹爪、控制表示、相机与时间对齐。相同家族不直接复用同一归一化表。
- 再对新增匹配目录排除旧源别名，准备独立新版本 catalog，统计真实轨迹及过滤结果；包失败来源先修复，验证集保持隔离。

## 预训练和SFT安排

| 路线 | Pretrain候选 | SFT / 后训练 | 当前缺口 |
|---|---|---|---|
| **标准Piper主线** | Beijing69,568 + Shanghai9,944 + fold-clothes23,967，共103,479条去重/留出前库存 | Piper clean5,333条，noise7,996条保留为默认关闭增强；现有27任务 | 硬件/TCP/夹爪、相机坐标、clean-only manifest和控制器验收 |
| Piper扩展 | 去别名后七组119,487条候选，Table30/InternData等再逐本体验收 | 同Piper SFT；不混Piper-old/X的契约 | 跨路径内容去重、源内master/observed夹爪分组、安装高度校准 |
| 默认ALOHA路线 | 尚未确认足够同本体真实数据，不能以Piper替代 | `robotwin2_0` clean/randomized；正式示范预算和评测协议需固定 | 同本体pretrain来源、v1/v2夹爪及控制接口、50任务协议 |
| 双UR5-WSG | Table30/RH20T单UR5是条件候选，不等于同安装双臂 | 2,032条库存，独立本体SFT | 单双臂、工具/夹爪、固定train/val、rollout |
| 双ARX-X5A | Table30 ARX5为条件候选 | 2,306条库存 | 工具与安装、夹爪映射、时间尺度和评测 |
| 双Panda | DROID/RH20T单Panda为条件候选，不可无说明等同双臂 | 2,269条库存 | 单双臂布局、冗余关节/IK、控制契约和评测 |

`benchmark_recipes/robotwin2_piper.yaml`和`libero.yaml`是`draft_not_launchable`选源计划，不是训练配置。Piper建议源概率50%/20%/30%只是计划，未写入当前V0。

- `robotwin*`示范整体排除出这条路线的pretrain，仅在对应SFT使用；LIBERO示范同理。自己的开发验证优先按session、完整episode兜底，固定seed4242留5%，**计划manifest还没生成**，不同于当前V0已执行的100条轨迹留出。
- 先按resolved pack + UUID去别名，再核内容重复；划分先于窗口，不让同轨迹不同窗口跨训练/验证。最后评测环境seed独立，不使用noise示范本身当测试集。
- `hwm_selected.yaml`同时含Piper clean和noise。声明clean-only不够，必须落实包/episode manifest。
- 预训练joint/FK观测目标不是直接可执行的EEF控制命令；SFT需要IK/控制器和动作head迁移。当前`init_from`动作head迁移限制须核验，不能称已无缝继承。

## 转换和验收结论

49源转换路线及边界集中在 [处理总表](HWM_DATASETS.md)，不再另维护Piper/pretrain-traj/EEF多份说明。标准Piper已有11来源的有界真实FK/ego检查；本次补全部41个joint来源的HWM预设、固定URDF哈希、逐关节state与TCP7/8维数值转换。**没有据此批准跨源共享坐标、归一化或正式EEF训练。**

转成绝对TCP仍需实际工具、底座、夹爪、控制模式确认；做世界/ego坐标要对应标定，不能把identity当作所有源相同世界。Piper-X和YAM不会复用标准Piper URDF。后续新数据缓存只发布自己bucket的新版本，不改原始数据；不停止或修改当前冻结训练。
