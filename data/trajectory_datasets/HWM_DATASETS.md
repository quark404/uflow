# HWM 轨迹处理总表

更新：2026-11-07。**当前训练仍为全量 V0 图文 + ABC；初期 RoboTwin 选源以 [ROBOTWIN2.md](ROBOTWIN2.md) 为准，不再按“全部机器人都加入”安排。**
历史 41 源库存保留在 [trajectory_sources.json](../trajectory_sources.json)，八个新增 Horizon 源来自固定 HWM 规格，扩展到 49 源的 inventory 发布到自有 bucket 新版本；不覆盖历史调查或冻结结果。

## 初期使用与暂缓

| 组 | 来源 / 库存 | 处理状态 |
|---|---|---|
| RoboTwin1/2 | v1 1,700；v2 ALOHA 29,340、Piper 13,329、UR5 2,032、ARX 2,306、双 Panda 2,269 | 6 源保留，v1 条件 pretrain，v2 独立 posttrain |
| Piper 家族 | **246,898**，17 配置源（Grasp 无独立新增）；含 PnP、Shanghai low/high/X、Giga Piper/X、AgileX Piper、Wuwen X | 原生完整索引及 bucket 扩源版已发布；新增八源规则来自固定 HWM 规格 |
| Table30 ALOHA | 10,554，Piper preset | 保留；安装/TCP 待实体验收 |
| InternData Split ALOHA | **66,096**；152 包完整扫描 | 1 空包不计数；action 取可选 master 夹爪，否则 observed；state 独立 observed |
| ABC/YAM | train 106,165，官方 val 1,359 | 当前 V0 继续使用，**不进入新 RoboTwin 初期计划** |
| 单臂 DROID | 39,481 | 新计划暂缓 |
| 单臂 Table30 | UR5 3,073；ARX5 6,250 | 暂缓，不以单臂替代 RoboTwin 双臂 |
| 单臂 RH20T | Flexiv 2,844/1,493；UR5 513/1,545；Franka 622；KUKA 1,224/895 | 七源暂缓 |
| Table30 DOS-W1 | 12,043 | 暂缓，非初期目标本体 |
| InternData Lift2 | 已读部分 157,710，6 包失败 | 暂缓 |
| AgiBot | 已读部分 112,846，1 包失败 | body/head schema 与语言时间边界待核，暂缓 |
| BEHAVIOR | manipulation/navigation；50 包失败，完整数未知 | torso/mobile 监督与读取待修，暂缓 |
| LIBERO | 四 suite 共 1,717 | 单臂控制源，初期暂缓；不能借“仿真数据”自动加入 |
| RoboCasa | pretrain 21,237、MimicGen 436,964、target 16,299 | 单臂 OSC/底盘控制源，初期暂缓 |
| EgoDex | 314,445 train；人手关键点/姿态 | 排除真人数据；历史调查不删除 |
| LeRobot/OXE/其他示例 | 78 个 HWM 路径项含副本、人类和多本体 | 未逐格式验收，不计作新增可训练数量 |

数量是 episode 不是窗口；“部分”“未知”不等于空数据，别名/转换副本不可相加。
初期 pretrain 去包别名库存 **325,248**，posttrain **49,276**；新增九源 889 个包入口全部扫描，零包失败、11 空包。源选用、去重、固定 train/val manifest 必须先于窗口构建；扩源最终评测 manifest 尚未生成。

## 已有转换能力（能力不等于初期选源）

| 原生源类型 | 数量 | Action / State 能力与限制 |
|---|---:|---|
| joint/FK | 41 | 固定 URDF 转完整 `[T,K,8]`，可选 TCP7/8；新 loader 对初期 25 源提供 joint/eef7/eef8 action+observed state |
| LIBERO 控制 | 4 | 经核实 absolute xyz+rotvec→EEF；state 原 rotvec 右乘 HWM TCP 修正，两指差/0.08；缺原始指位拒绝 |
| RoboCasa OSC | 3 | 验证模式后 p+0.05u、R·Exp(0.5u)；state 使用 observed xyz+qwxyz 和两指差/0.08 |
| EgoDex 人手 | 1 | 关键点/置信度，不是机器人 gripper，当前排除 |

- `eef7` 每臂 `[xyz,rotvec,gripper]`；`eef8` 每臂 `[xyz,qwxyz,gripper]`；旧 `hwm_tcp8` 为 `[gripper,xyz,qwxyz]`。rotvec≠RPY，双臂不截断。
- FK 完整 state 每槽 `[joint_value,xyz,qwxyz]`，包含 link/TCP；槽数不是臂数。
- Piper/InternData 沿用 HWM 的 master-if-available 夹爪策略；新 source 训练标签固定描述该策略，记录实际 native 语义，拒绝未知语义，不改原始目标/尺度。独立 state 不拿 target 回填。ABC 专用 reader 不能从 action 伪造 state。
- 控制命令 t 的目标对齐到观测 t+1，首目标无效；observed state 保持 t。OSC 目标不保证下一步到达。
- AgiBot 输入20→FK18 + head2；BEHAVIOR joint20 + mobile3；body/torso 参与 FK，额外量及 mask 不静默丢弃。
- 控制源不通过逆 FK 猜 joint；未知本体、四元数顺序、控制模式、实际标定拒绝猜测。
- 通用控制源 source-TCP 仍为审计接口；相近双臂的 `hwm_representation_lmdb` 已接训练、验证、采样及独立 observed state，默认关闭 state，不切换运行中训练。

## 归一化待办

- **RoboTwin2 ALOHA v2 joint**：已有 HWM 逐关节/夹爪 scale、shift，正在进行 no-state 对照训练。
- **EEF7，所有来源 TODO**：现有 xyz 不缩放、rotvec 除 π 为历史试验方案，不是已确认的 HWM EEF7 统计。需按来源和训练集研究合理归一化、旋转连续性及各通道 loss 权重，不能把它当作正式结论。
- **其他轨迹源 TODO**：逐源核验已有 joint/夹爪参数与原始单位、动作语义是否匹配；EEF 还需确认各源的 FK、坐标系和分布。即使有 HWM joint 参数，也不等于已验收 EEF7。
- **HWM robot_state 对照**：每槽为 `[关节或夹爪, xyz, qwxyz]`，HWM 仅仿射变换第一个标量，xyz 和四元数原样使用。已有 `eef8` 是其中 TCP slot 的字段换序，不是完整 robot_state；HWM 此处没有可直接套给 EEF7 rotvec 的欧拉角统计。
- 保留旧配置以兼容已训练 checkpoint；替代方案应记录来源、训练集划分和版本，不用验证集拟合，不改只读 bucket。

## 实现、证据与路径

- HWM 来源：`/home/users/yaoting.huang-labs/hwm-main/starVLA/config/holobrain_data_configs/` 及 `dataloader/common/kinematics.py::MultiArmKinematics`。
- 本地实现：`juice/data/trajectories/hwm_conversion.py`；固定 49 源配置、URDF、关节顺序、SHA256：`hwm_contracts.json`。
- 重复历史报告的冻结目录：`.output/robotwin2_mixed_2gpu_fixed_20261107T083633Z/source/data/trajectory_datasets/eef_checks/`；FK 报告为41源×4合成帧，joint/xyz差≤2.98e-8、四元数符号等价差≤2.38e-7，不是全媒体/真机校准。
- 历史真实抽样：`eef_checks/20261105_real_v2/results.json`，19 源/38 条；源码仅保留真实 HWM 对照回归所用的 `piper_20261106_v2.json`、`piper_expansion_20261106_v2.json` 两个 Piper 报告。
- 本次真实验收 **25/25 源通过**，75 组三表示、375 次五任务加载（24 条独立轨迹）；报告 `robotwin2_modalities_20261107.json` 保留在上述冻结目录，选源/转换表集中在 RoboTwin2 文档。
- 本轮 25 源原始数值抽样通过；发布版 24 个有独立数据的来源、72 条分散轨迹、216 张原图的三表示窗口/state/归一化契约通过，回读误差≤1.19e-7；41 源 FK 重验、86 项回归及 18 个全量入口配置通过。最终证据在 `.output/robotwin2_sources_20261107T100935Z/verification_v2/`，不是全集动作/图像或 500 步训练验收。
- 当前 ABC P0 缓存为离线生成、bucket 只读复用；catalog 用 NumPy/SQLite 和有界缓存按窗口读，不是每步扫描所有轨迹。
- 自有 catalog：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/catalog/`；ABC 与 hwm_selected 使用既有版本目录，登记见 `../processing_info.json`。
- RoboTwin 扩源区：上述目录 `robotwin2_pretrain/v1_20261107T104721Z_complete/`；九个新来源完整索引、报告、inventory 已独占发布并校验 SHA256，不自动切换运行中训练。
- ALOHA 媒体：`/horizon-bucket/robot_lab2/users/xuewu.lin/robotwin2.0/`；Piper：`/horizon-bucket/robot_lab2/users/tianwei.lin/data/robotwin2/data/`。
- URDF：`/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814/`；实际源路径见 inventory/本次 load plan，catalog 不是媒体副本。
- 集群只读 bucket；JFS catalog 发布只能写自有 bucket 新版本，不覆写、改名原始数据或历史输出。

Joint/EEF 的固定归一化、state mask、显式 backbone/action-head 迁移已接通；配置及使用集中在 `ROBOTWIN2.md`，不额外保留训练说明。
剩余：全集包验收/混本体拆分、内容去重/新来源固定划分、实体 TCP/夹爪/安装校准、InternData/Table30 惰性窗口 FK、GPU 效率实训、IK/控制器与 rollout。现有小范围检查不能声称全量轨迹已通过。
