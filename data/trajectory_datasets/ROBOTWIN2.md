# RoboTwin2：数据计划与 Action / State

更新：2026-11-07。数量为 episode，不是窗口；完整索引不等于全部媒体或真机回放验收。

| 阶段 | 已有可读索引库存 | 后续计划 |
|---|---:|---|
| Pretrain | **325,248 / 20 配置源** | 19 个有独立 episode 的来源；Grasp 仅别名、不重复采样；初期计划索引已齐 |
| Posttrain / SFT | **49,276 / 5 源** | 五本体独立训练/报告；clean 16,414，randomized/noise 32,862 |

初期只选 RoboTwin 本体及相近双臂：Piper、Piper-old、Piper-X、Split ALOHA。YAM、所有单臂、复杂躯干/底盘、DOS-W1、ego 真人暂缓。真机和相关仿真都可候选，尽量扩充 pretrain；RoboTwin2 示范只用于 posttrain。
325,248 为包+UUID去别名口径，排除 39,750 条别名重复；尚未跨路径内容查重或扣除开发留出，不是官方 SFT 示范预算。扩源 bucket 已发布并通过分散读取回归；当前 ABC/V0 训练不切换。

## 来源与准备状态

| 阶段 / 来源 | 库存或完整扫描范围 | 状态 |
|---|---:|---|
| Pre：Beijing / Shanghai / fold-clothes / AgileX | 69,568 / 9,944 / 23,967 / 15,193 | 既有完整索引；按 HWM 可选 master 夹爪策略，不把全部 AgileX 误标为 observed-only |
| Pre：Challenge / finetune / self-collect | 1,588 / 100 / 149 | 完整索引；各自 Piper-old/Piper preset |
| Pre：Beijing Piper-X / Grasp-Anything | 22,929 / 5,839 | 完整索引；Grasp 的 5,273 条属于 Beijing、566 条属于 Piper-X，泛化别名不优先套 Piper URDF |
| Pre：Table30 ALOHA / RoboTwin1 | 10,554 / 1,700 | 完整索引；前者实际为 Piper preset，后者需核独立评测协议 |
| Pre：PnP | **4,315；9 包；787,276 帧** | 完整索引、零包失败/episode issue；新 bucket 版本已发布 |
| Pre：InternData Split ALOHA | **66,096；152 包** | 完整索引；1 空包、16 非法/短记录排除；action 可选 master，state 始终 observed |
| Pre：Shanghai lowcam | **11,431；61 包；净增 1,487** | 已发布；9,944 条与旧 Shanghai 包别名重合，不重复计数/采样 |
| Pre：Shanghai highcam / Piper-X | **27,018（净增 3,051） / 7,847；141 / 37 包** | 完整索引；各 1 空包，103 / 96 原始错误标记仍排除 |
| Pre：Giga Piper / Giga Piper-X | **9,705 / 26,613；48 / 120 包** | 完整索引；分别排除 3 / 14 非法记录及 1,364 / 2 重复 UUID 行 |
| Pre：AgileX Piper / Wuwen Piper-X | **33,099 / 17,343；164 / 157 包** | 完整索引；分别排除 5 / 6 非法记录及 1,334 / 0 重复 UUID 行；Wuwen 的 8 空包已直接核实 |
| Post：`robotwin2_0` | 29,340；50 任务 | ALOHA v2；clean 4,474 + randomized 24,866 |
| Post：`robotwin2_0_piper` | 13,329；27 任务 | Piper；clean 5,333 + noise 7,996 |
| Post：UR5+WSG / ARX-X5A / 双 Panda | 2,032 / 2,306 / 2,269 | 47 / 49 / 48 任务；各本体独立 SFT |

新增九源的 889 个逐源包入口全部扫描完成，零包失败；其中 11 个为空包，不增加库存。显式 `actual_records` 不放过坏 header、源错误标记或非法长度；有坏包的来源仍阻止发布。
原生索引检查全部 index 记录及 episode header；动作 shard、图像、语言/任务边界在 loader 另行检查。不能把过滤后的库存写成“所有原始帧通过”。
原始路径、HWM 匹配规则和排除规则来自固定 `dataset_specs.py`；不递归扫描无关 bucket，不复制媒体。
新配方始终先选 canonical Beijing/Piper-X，再去 Grasp 包别名；Grasp 无独立新增轨迹，禁止单独按标准 Piper 套全部泛化包。总 episode 数不变，旧运行快照不改。

## TCP7 / TCP8 与归一化

| 选择 | 每臂字段 | 双臂维数 |
|---|---|---:|
| `joint` | 来源固定关节顺序 + 原生夹爪 | 通常 14；双 Panda 16 |
| `eef7` / TCP7 | `[x,y,z,rotvec_x,rotvec_y,rotvec_z,gripper]` | 14 |
| `eef8` / TCP8 | `[x,y,z,qw,qx,qy,qz,gripper]` | 16 |

FK 使用各源固定 URDF、TCP/link、关节顺序，先从**原始关节值**算 base 下绝对 TCP，再做表示归一化；不对归一化关节直接做 FK。
`rotvec = Log(R)`，不是 RPY；TCP8 为单位 `qwxyz`。二者还原为同一旋转矩阵。旧 `hwm_tcp8` 的 `[gripper,xyz,qwxyz]` 顺序不改。
模型归一化为 `z=(raw-shift)/scale`，反向为 `raw=z*scale+shift`。HWM 的 `joint_min_max` 已是 **scale/shift**，不是再用来算一次上下界。
- Joint：按各源固定 HWM affine；EEF 的 xyz 保留米，shift=0、scale=1。
- TCP7：rotvec 除以 π；TCP8：单位四元数不缩放；两者夹爪沿用本源 HWM affine。
- 不 clipping，不从验证数据拟合；无效/padded 通道保持 mask 和模型值 0，回读只比较有效通道。
- Piper/InternData action 沿用 HWM：关节用 observed，**有 master 时夹爪用 master，否则回退 observed**；统一训练标签描述这个固定策略，`native_action_semantics` 保留每条实际选择，未知动作语义仍拒绝。State **独立读取 anchor t 的 observed 关节/夹爪**，不拿 master/action/未来帧回填。

| 来源组 | HWM 迁移依据 |
|---|---|
| RoboTwin1/2 五本体 | `config_robotwin_dataset.py` 各 ALOHA v1/v2、Piper、UR5、ARX、Panda preset |
| 标准 Piper、Piper-old、low/highcam、Giga/AgileX Piper | `config_agilex_dataset.py` 各源 preset；不按目录名统一套 URDF |
| Beijing/Shanghai/Wuwen Piper-X、PnP、Giga Piper-X | 同文件各 Piper-X 435、405/455、Giga preset |
| Table30 ALOHA / InternData Split ALOHA | `config_table30v2_dataset.py` Piper / `config_interna1_dataset.py` Split ALOHA |

本源 base 不证明共同 world 或实体标定；EEF 不是可直接发送的控制命令，无通用 IK。夹爪保留源单位，并非全部已物理统一成 openness。Split ALOHA 未记录安装/升降时沿用 HWM 零值，这一实体校准仍待验收。

## 证据与使用

- 本轮 **41 FK 源 × 4 合成帧**对照 HWM `MultiArmKinematics`：joint/xyz 最大误差 2.98e-8，四元数符号等价误差 2.38e-7；TCP7/8 旋转矩阵等价有回归。
- **25 源 × 三表示 × 五任务**真实 bucket 加载通过；action/observed state 固定归一化及回读最大误差 **2.38e-7**。每源 1 episode（包别名后 24 条独立轨迹），不是全集动作/媒体验收。
- 发布版全集索引读取通过；24 个有独立数据的来源各取首/中/末 episode，共 **72 条轨迹、216 张原图**；joint/TCP7/TCP8 窗口、独立 state、旋转等价及训练归一化契约通过，最大回读误差 **1.19e-7**。pretrain/posttrain 包+UUID 重合为 0，不证明跨路径内容不重复。
- **18 个全量配置入口**（pre/post × 三种 action × 三种 state）通过只准备检查，配置两卡但不分配 GPU；修复可选 master 的 source 标签，不改目标数值或尺度。
- 回归包含 state 独立读取、mask、旧 ABC 兼容、空包/错误记录边界、源清单扩展及不可覆盖发布；本轮 **86 项通过**。
- 证据根：`.output/robotwin2_sources_20261107T100935Z/`；最终 `verification_v2/bucket-readiness.json`、`final-regression.log`、`prepare-entrypoint-regression.json`，FK/原始抽样及失败快照保留在根目录。
- 准备与核验已结束，均用独立 CPU 容器、未分配 GPU；GPU4–7 旧训练及冻结源码不改，不自动切换正在跑的训练。
- 新索引区：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/catalog/robotwin2_pretrain/`；新版本内保存 SQLite、报告、带 SHA256 的来源 inventory。只新建，不覆盖/改名旧 bucket 内容。
- 扩源发布版：`v1_20261107T104721Z_complete`，九个新增来源都收录于版本根的 `PUBLISHED.json` 收据；既有来源复用原 bucket 版本。报告中的原 JFS/catalog 路径仅作历史来源，运行读路径以配置为准。

当前集合：`robotwin2_training.yaml`，**20 pretrain 配置源 + 5 posttrain 源**；均为完整原生索引。十源全量 V0 VQA+caption 保持不变。
入口：`python -m training_submit.5090.train_robotwin2 --stage pretrain --action eef7 --state joint --gpus 2 --run-name <新名称>`；action/state 可独立选 `joint/eef7/eef8`，省略 state 关闭条件 token。
默认全所选 catalog；`--episodes-per-source 4` 只用于短测。当前按完整 episode 固定留出后才构建窗口，train/validation 不共用 episode；跨 session/content 去重及最终评测 seed/manifest 仍需独立协议。
模型双臂 padded16；state 单独投影、不加噪/不算 target loss；VQA/caption 的 state mask 全 False。新 state 模型从旧权重初始化用 backbone-only；resume 严格检查表示、维数及归一化。
`--dataset abc130k` 保留原 joint32/无 state、五任务及全量图文；原 ABC 配方和 bucket 缓存不改。
新来源原生 catalog 可跨表示复用；任务索引当前启动内存生成，`trajectory_task_cache_dir=null`，不冒充旧 ABC P0 缓存。
小范围两卡 `joint/eef7/eef8` 各 10 步、state joint、compile、验证/保存已通过；此前完整 500 步在准备阶段 rank6 SIGSEGV 退出、未进训练，根因未确认，不能当作全集实训成功或 GPU OOM。

本地离线准备：`python -m data.trajectory_datasets.prepare_robotwin2 --hwm-root /home/users/yaoting.huang-labs/hwm-main --work-dir <新输出目录>`；续扫用已有 `prepare.py --config <输出>/collection.yaml --work-dir <原work>`，不覆写历史输出。
HWM 配置/URDF/关节顺序 SHA256：`juice/data/trajectories/hwm_contracts.json`；不是 UniWAM 的转换。全量处理边界见 `HWM_DATASETS.md`。
提交先 unset 六个代理变量。集群媒体、URDF、inventory、catalog 都读 bucket；历史 JFS 表需发布到自有新版本，不将媒体暂存到其他盘。
