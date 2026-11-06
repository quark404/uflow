# RoboTwin 2 相关机械臂数据

核查日期：2026-11-05。按“RoboTwin 2 本身 → 相同机械臂家族候选 → 未收录线索”分类，不按动作维度或厂商名字合并。统计明细和证据地址见 [robotwin2_inventory.json](robotwin2_inventory.json)，本页不改变训练选源。

## 直接可对照的 RoboTwin 2 数据

| 来源 | HWM 机器人设置 | train 轨迹 | 保留时间步 | 任务名数 | 目录入口 |
|---|---|---:|---:|---:|---|
| `robotwin2_0` | `aloha_v2`，ALOHA/AgileX 路径 | 29,340 | 6,750,494 | 50 | 已发布 bucket |
| `robotwin2_0_piper` | `piper` | 13,329 | 1,913,920 | 27 | 已发布 bucket |
| `robotwin2_0_ur5_wsg` | `ur5_wsg` | 2,032 | 301,619 | 47 | 原 JFS catalog |
| `robotwin2_0_arx_x5a` | `arx_x5a` | 2,306 | 367,460 | 49 | 原 JFS catalog |
| `robotwin2_0_franka_panda` | `franka_panda` | 2,269 | 335,408 | 48 | 原 JFS catalog |

现有 `hwm_selected.yaml` 中的两个 RoboTwin 2 来源合计 **42,669 条**；五种机器人版本的目录记录合计 **49,276 条**。这是不同机械臂版本的库存，不是一种机械臂的数据量；任务名和时间步不跨来源去重。后三种仍是 deferred 训练适配，不能因目录 complete 就标为 GPU 训练就绪。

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

这些是配置命中目录，不是轨迹数量；Shanghai 新配置与旧来源可能重叠，不当作八套全新数据。尚未为这些名称生成新 catalog 或接入训练，轨迹数用 `null`。完整路径表达式以固定 HWM 配置为准，不凭目录名字推断已验收。

## 统计依据与下一步

- 复用现有 `catalog.json` 和只读 SQLite，核对 train/ready 行数、时间步和任务名；本次不解码图片、不读取动作、不重扫原始媒体。
- 已发布目录在自有 `-labs/catalog/hwm_selected/v1_20261103_e96b0d2bddba/`；后三种 RoboTwin 和其他历史来源在 JFS `uflow-data/trajectory_catalogs/hwm_native_v1/`。它们不是媒体副本。
- 先确定评测/训练采用 RoboTwin 2 哪个 embodiment，再核对对应 URDF、关节顺序、夹爪、控制表示、相机与时间对齐。相同家族不直接复用同一归一化表。
- 再对新增匹配目录排除旧源别名，准备独立新版本 catalog，统计真实轨迹及过滤结果；包失败来源先修复，验证集保持隔离。

本次只维护来源关系和库存，不启动训练、不发布新 bucket 对象、不修改已批准的来源清单或冻结实验。
