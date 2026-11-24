# HWM 轨迹处理总表

以下为2026-11-07已登记库存，不代表正在训练的实时状态。V0图文+ABC与纯RoboTwin是独立配方，
选源以 [RoboTwin手册](robotwin.md) 和实际配置为准，不按“全部机器人都加入”安排。
历史41源库存在 [inventory.json](inventory.json)，八个扩展Horizon源按固定HWM规格发布到自有bucket；
来源配置在 `sources/`，任务规则在 `tasks/`，不覆盖历史调查或冻结结果。

代码按类别放在 `juice/dataloader/trajectory/<类别>/`，类别内各来源独立，不混库、不复制媒体。
各源joint/EEF7/EEF8、归一化依据与必做验证统一见 [适配台账](adaptation/README.md)。
本轮扩大读取/表示接口，不改变下表既有训练配方的选源；EgoDex等无机器人action来源仍排除。
RoboTwin的20个pretrain和5个posttrain来源共用一份选源配置与一份任务配置，
通过参数选择joint/EEF7/EEF8；数据来源、动作表示和任务构造互相独立。

## 初期使用与暂缓

| 组 | 来源 / 库存 | 处理状态 |
|---|---|---|
| RoboTwin1/2 | v1 1,700；v2 ALOHA 29,340、Piper 13,329、UR5 2,032、ARX 2,306、双 Panda 2,269 | 6 源保留，v1 条件 pretrain，v2 独立 posttrain |
| Piper 家族 | **246,898**，17 配置源（Grasp 无独立新增）；含 PnP、Shanghai low/high/X、Giga Piper/X、AgileX Piper、Wuwen X | 原生完整索引及 bucket 扩源版已发布；新增八源规则来自固定 HWM 规格 |
| Table30 ALOHA | 10,554，Piper preset | 保留；安装/TCP 待实体验收 |
| InternData Split ALOHA | **66,096**；152 包完整扫描 | 1 空包不计数；action 取可选 master 夹爪，否则 observed；state 独立 observed |
| ABC/YAM | train 106,165，官方 val 1,359 | 当前 V0 继续使用，**不进入新 RoboTwin 初期计划** |
| 单臂 DROID | 39,481 | joint/EEF7/EEF8+独立state接口已扩展，不自动加入RoboTwin配方 |
| 单臂 Table30 | UR5 3,073；ARX5 6,250 | 三表示接口已扩展，不以单臂替代 RoboTwin 双臂 |
| 单臂 RH20T | Flexiv 2,844/1,493；UR5 513/1,545；Franka 622；KUKA 1,224/895 | 七源三表示接口已扩展，实体验收另做 |
| Table30 DOS-W1 | 12,043 | 双臂三表示接口已扩展，仍非初期RoboTwin选源 |
| InternData Lift2 | 已读部分 157,710，6 包失败 | 三表示接口已扩展；失败包未修，不是全量ready |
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
| joint/FK | 41 | 38个纯机械臂源提供joint/eef7/eef8 action+observed state；AgiBot原生joint20可用，全身EEF另定schema；BEHAVIOR保留joint20+mobile3，归一化未完成 |
| LIBERO 控制 | 4 | 经核实 absolute xyz+rotvec→EEF；state 原 rotvec 右乘 HWM TCP 修正，两指差/0.08；缺原始指位拒绝 |
| RoboCasa OSC | 3 | 验证模式后 p+0.05u、R·Exp(0.5u)；state 使用 observed xyz+qwxyz 和两指差/0.08 |
| EgoDex 人手 | 1 | 关键点/置信度，不是机器人 gripper，当前排除 |

- `eef7` 每臂 `[xyz,rotvec,gripper]`；`eef8` 每臂 `[xyz,qwxyz,gripper]`；旧 `hwm_tcp8` 为 `[gripper,xyz,qwxyz]`。rotvec≠RPY，双臂不截断。
- FK 完整 state 每槽 `[joint_value,xyz,qwxyz]`，包含 link/TCP；槽数不是臂数。
- Piper/InternData 沿用 HWM 的 master-if-available 夹爪策略；新 source 训练标签固定描述该策略，记录实际 native 语义，拒绝未知语义，不改原始目标/尺度。独立 state 不拿 target 回填。ABC 专用 reader 不能从 action 伪造 state。
- 控制命令 t 的目标对齐到观测 t+1，首目标无效；observed state 保持 t。OSC 目标不保证下一步到达。
- AgiBot 输入20→FK18 + head2；BEHAVIOR joint20 + mobile3；body/torso 参与 FK，额外量及 mask 不静默丢弃。
- 控制源不通过逆 FK 猜 joint；未知本体、四元数顺序、控制模式、实际标定拒绝猜测。
- 通用控制源 source-TCP 仍为审计接口；双臂的 `hwm_representation_lmdb` 已接训练、验证和独立observed state，H20用 `--state same|none` 选择，不切换运行中训练。

## 归一化待办

- **RoboTwin2 ALOHA v2 joint**：已有 HWM 逐关节/夹爪 scale、shift；EEF8训练集XYZ统计见RoboTwin手册。
- **EEF7，所有来源 TODO**：现有 xyz 不缩放、rotvec 除 π 为历史试验方案，不是已确认的 HWM EEF7 统计。需按来源和训练集研究合理归一化、旋转连续性及各通道 loss 权重，不能把它当作正式结论。
- **其他轨迹源 TODO**：逐源核验已有 joint/夹爪参数与原始单位、动作语义是否匹配；EEF 还需确认各源的 FK、坐标系和分布。即使有 HWM joint 参数，也不等于已验收 EEF7。
- **HWM robot_state 对照**：每槽为 `[关节或夹爪, xyz, qwxyz]`，HWM 仅仿射变换第一个标量，xyz 和四元数原样使用。已有 `eef8` 是其中 TCP slot 的字段换序，不是完整 robot_state；HWM 此处没有可直接套给 EEF7 rotvec 的欧拉角统计。
- 保留旧配置以兼容已训练 checkpoint；替代方案应记录来源、训练集划分和版本，不用验证集拟合，不改只读 bucket。

## 配置与验证

| 来源配置 / 任务配置 | 用途 |
|---|---|
| `sources/robotwin.yaml` / `tasks/robotwin.yaml` | 当前24源、六类RoboTwin配方 |
| `sources/abc130k.yaml` / `sources/abc130k_subtasks.yaml` | ABC原生来源 / 增加英文子任务标注 |
| `tasks/abc130k.yaml` | ABC七任务全量规则，既有VQA混训继续使用 |
| `sources/hwm.yaml` / `tasks/hwm.yaml` | 历史41源调查，仍含异常 agilex，不作为正式训练配方 |
| `sources/hwm_selected.yaml` / `tasks/hwm_selected.yaml` | 既有选择配方，排除异常 agilex |
| `sources/benchmark_recipes/` | LIBERO / RoboTwin Piper专项配方，不自动加入上述训练 |

固定本体/URDF/关节顺序在 `juice/dataloader/trajectory/common/hwm_contracts.json`，
实现为同目录的 `conversion.py`；
Piper 数值回归继续使用 [`piper_20261106_v2.json`](../../tests/fixtures/kinematics/piper_20261106_v2.json) 和
[`piper_expansion_20261106_v2.json`](../../tests/fixtures/kinematics/piper_expansion_20261106_v2.json)；
动作/state 契约及训练入口见 [robotwin.md](robotwin.md)。
catalog在自有bucket的 `catalog/`，媒体和URDF保留原位置；实际路径以来源配置和inventory为准。
19 源合并 catalog 位于 `/horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/trajectory_catalog/merged_20261117T125000Z/catalog.sqlite`，可用 `--merged-catalog` 指定。

EEF8 action＋state 混训的不含 `agilex` 的 18 源配置、catalog 和原训练集 XYZ 统计子集已发布至
`/horizon-bucket/robot_lab/users/yaoting.huang-labs/catalog/robotwin_pretrain/no_agilex_v1_20261118T2320/`。
`agilex` 已排除，独立来源 `horizon_agilex_piper` 保留；`robotwin2_0`、其不同本体和 `robotwin2_clean_2500`
均未选入，`robotwin1_0` 保留。沿用原固定验证集，移除 8 条 AgileX 后剩 92 条。
`agilex` 已发现关节和夹爪异常极值，暂停使用。其他来源的关节检测结果及限制见
[关节检测](adaptation/joint-check.md)；新筛选索引尚未发布或启用，继续使用原 catalog 和原任务索引，
不采用此前的帧筛选索引。跨路径内容去重仍未完成。
无 XYZ 来源身份的旧任务缓存可能需要离线重新准备，详见 [数据加载](../../docs/loading.md)。多来源轨迹可按来源持久化任务索引：新增来源只需生成新索引，
已有索引按数据集复用，不因运行时或代码版本变化而重建；训练期间仍按完整轨迹划分固定验证集。

```bash
torchrun --standalone --nproc-per-node=32 -m scripts.train.prepare_trajectory_cache \
  --config <recipe/train.yaml> --cache-dir <absolute-index-directory> \
  --set data_preparation_ranks=32 data_preparation_threads=16
```

使用 H20 或 5090 RoboTwin 入口的 `--task-cache-dir <absolute-index-directory>` 读取索引；
全量训练必须指定索引目录，缺失或不兼容时会报错，不会在训练时重新全量构造。
索引先写 JFS，集群使用前须按规范发布到新 bucket 版本。
H20 本地脚本对应环境变量为 `UFLOW_TRAJECTORY_TASK_CACHE_DIR`。
准备命令加 `--verify-only` 可只检查已有索引、验证集和归一化匹配，不重新生成。
先跑 `make test-data`，再按来源验证真实动作、主视角、state和任务加载；离线/抽样通过不代表全媒体、
实体标定或仿真成功率。后续主要待办为逐源EEF统计、内容去重、标定和效率实训。
