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
- Joint：按各源固定 HWM affine。RoboTwin2 ALOHA v2 的逐关节和夹爪参数可直接用于当前 joint 对照训练。
- TCP8 旧默认：xyz 保留米、单位四元数不缩放、夹爪使用本源 HWM affine；字段换序后与 HWM `robot_state` 的 TCP slot 归一化一致，**但不是完整 robot_state**。新的 RoboTwin2 EEF8 对照实验改用下方训练集 XYZ min-max，不改变旧默认及历史模型。
- **TCP7 归一化 TODO**：当前 xyz 保留米、rotvec 除以 π 是旧试验配置，其中 rotvec/π 是我们选取的，并非 HWM EEF7 参数。HWM 此路径没有提供 xyz/欧拉角的统计量：它使用四元数，不能直接把四元数的处理照搬到 rotvec。旧配置仅保留兼容历史模型，不作为已确认的新训练方案；待按训练数据、表示和损失权重评估后确定替代方案。
- 不 clipping，不从验证数据拟合；padded 通道的原始目标填 0，回读只比较有效通道。当前 `padded` 训练范式对全部 16 维计算 action loss（包含补零维），并单独记录 native/padding loss；state 使用有效维 mask。
- Piper/InternData action 沿用 HWM：关节用 observed，**有 master 时夹爪用 master，否则回退 observed**；统一训练标签描述这个固定策略，`native_action_semantics` 保留每条实际选择，未知动作语义仍拒绝。State **独立读取 anchor t 的 observed 关节/夹爪**，不拿 master/action/未来帧回填。

| 来源组 | HWM 迁移依据 |
|---|---|
| RoboTwin1/2 五本体 | `config_robotwin_dataset.py` 各 ALOHA v1/v2、Piper、UR5、ARX、Panda preset |
| 标准 Piper、Piper-old、low/highcam、Giga/AgileX Piper | `config_agilex_dataset.py` 各源 preset；不按目录名统一套 URDF |
| Beijing/Shanghai/Wuwen Piper-X、PnP、Giga Piper-X | 同文件各 Piper-X 435、405/455、Giga preset |
| Table30 ALOHA / InternData Split ALOHA | `config_table30v2_dataset.py` Piper / `config_interna1_dataset.py` Split ALOHA |

**其他轨迹数据归一化 TODO**：逐源核对 action/state 语义、关节及夹爪单位与 HWM 参数，并评估 EEF 坐标系和分布；不能因为已有 joint 参数就认为 EEF7 的 `1/π` 已经过验证。变更须记录数据来源与训练集统计，禁止使用验证集拟合；新旧配置不可直接续训或混用反归一化参数。

## RoboTwin2 EEF8 XYZ 统计与训练

以 `robotwin2_0` 的 ready train catalog 为基础，使用 HWM 固定 URDF 将原始关节目标经 FK 转为 base 坐标系下的双臂 TCP；随机种子 4242 固定留出 100 条验证轨迹，仅用其余 **29,240 条轨迹、6,728,796 个有效帧**统计。覆盖非验证轨迹的全部有效帧，包含可能不参与 horizon=16 任务窗口的帧，并非精确的训练窗口集合。

| 手臂 | 轴 | 最小值（m） | 最大值（m） |
|---|---|---:|---:|
| arm 0 | x | -0.252875 | 0.988904 |
| arm 0 | y | -0.257128 | 0.786000 |
| arm 0 | z | 0.611488 | 1.642502 |
| arm 1 | x | -0.330620 | 0.990758 |
| arm 1 | y | -0.851791 | 0.359361 |
| arm 1 | z | 0.612373 | 1.642429 |

- 每臂每轴独立使用 `2*(x-min)/(max-min)-1`；不裁剪，验证或推理数据超出训练范围时可超过 `[-1,1]`。
- 单位四元数 `qwxyz` 不做 min-max 或额外 affine；FK 标签采用 `qw>=0` 的符号约定，但靠近 180° 时仍有符号分支风险。模型预测不保证单位范数，执行前必须单位化并处理近零范数和符号连续性，不能直接当作有效姿态执行。
- 夹爪沿用该源 HWM 的 `(raw-0.5)/0.5`。双臂动作共 16 维；当前实验不输入 state，仅训练 `V+L→A`。
- 完整精度、验证轨迹、catalog 与 URDF SHA256 保存在 JFS `uflow-training/2026-11-12/robotwin2_eef8_minmax_155025_2707689/stats/xyz_minmax.json`，同时写入训练配置及 checkpoint 归一化契约；每次使用必须匹配相同 catalog、URDF 和验证划分。启用 EEF8 state 时，当前帧 observed state 使用同一套由动作目标拟合的参数，不使用验证数据拟合，观察值超出范围时也不裁剪。其他轨迹来源的 EEF 统计仍为 TODO。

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

## 纯轨迹训练入口

H20 新入口 `python -m training_submit.H20.train_robotwin2` 不加载 VQA/caption；通过 `--stage pretrain|posttrain` 和 `--action eef7|eef8|joint` 组合选择六类。默认分别选择本页的 20 个 pretrain 配置源或 5 个 posttrain 本体；可用 `--sources` 选择子集。默认全量，`--episodes-per-source` 只用于小规模测试。

- 复用本页的 FK、归一化和双臂 padded16；H20 入口默认 state 与 action 使用相同表示（`--state same`），可用 `--state none` 关闭；不允许两者表示不一致。state 读取当前帧的 `joint_positions` 字段，action 是未来目标，不是同一时间步。训练契约将该字段标为 observed；RoboTwin 历史数据的实际 qpos/drive target 来源仍需核实，字段名本身不能证明物理语义。
- 启用 state 时，归一化后的 state 和有效维 mask 拼接，经过独立线性层投影为一个条件 token，参与骨干网络注意力；state 不加噪、不作为生成目标、不单独计算 loss。是否用已拟合的 RoboTwin2 XYZ 参数仍由 `--eef8-xyz-stats` 显式指定，不能把旧默认 EEF8 当作该实验。
- 当前任务为 action_policy、goal_prediction、world_model、joint_va 和 world_model_no_language；只使用主视角。
- 每次运行按 seed 固定留出 `validation_trajectory_episodes` 条轨迹，从训练中排除；每条验证轨迹的每种可用任务固定一个窗口。`validation.jsonl` 记录验证 loss，`validation_split.json` 记录轨迹和窗口；当前随机留出不保证每种本体都有验证样本，也不是仿真成功率评测。
- 默认从零训练；`init_from` 走已有 backbone-only 初始化，不能声称已完整继承 pretrain 的动作头或优化器。恢复训练需使用原有训练器的 checkpoint resume 并满足兼容性检查。

### EEF8 训练诊断日志

新生成的纯轨迹 EEF8 配方自动设置 `eef8_diagnostics: action`（不输入 state）或 `action_state`（EEF8 state）；非 EEF8 配方不启用。训练按原有 `log_every`、首步及正常计划末步记录，固定验证每次记录；若异常时间/STOP 提前结束于非日志步，该步可能没有分组字段。数据分别写入 `log.jsonl`、`validation.jsonl` 的 `domains.trajectory`，启用 TensorBoard 时也写入对应训练和验证 scalar。

- `eef8_xyz_flow_mse`、`eef8_quat_flow_mse`、`eef8_gripper_flow_mse`：按照有效动作维度分别平均 `((预测干净动作−目标)/max(1−t,0.05))²`。它们只拆解原始 flow MSE，不另设损失或权重。
- `eef8_arm{0,1}_gripper_*`：分别记录每臂的 flow MSE、目标和单次去噪预测均值、二者 MAE、相邻有效时间步的目标和预测平均绝对变化及变化比例。`action_state` 还记录当前 state 均值，目标或预测相对当前 state 的有符号/绝对偏移均值及变化比例，以及目标存在变化时预测方向一致的比例。变化比例使用归一化空间阈值 `0.05`（仅供诊断，不是物理动作或成功阈值）；无有效样本的字段不输出，避免把无数据误作零误差。
- 所有夹爪数值处于各源的**归一化空间**，不直接代表物理开合度；不同数据源的归一化契约不同，跨源混合均值需谨慎。相邻预测变化来自已有随机噪声/t 下的单次干净动作估计，并非完整多步采样或闭环执行。训练集、固定验证集的采样口径不同。
- 所有诊断从原有前向结果脱离计算图，独立归约，不修改训练 loss、采样或优化器；不额外采样随机数，但计算和通信会有少量开销。旧日志无法补出这些数据，已提交的冻结源码任务也不会自动获得新字段；需使用包含该改动的新源码运行，或另行对旧 checkpoint 做离线评估。

以下只生成配置、不占 GPU；去掉 `--prepare-only` 会开始训练，输出目录须为新的运行目录：

```bash
python -m training_submit.H20.train_robotwin2 --stage posttrain --action eef7 \
  --gpus 2 --run-name robotwin_post_eef7 --output-root /job_data/uflow --prepare-only
```

本机双 H20 入口见 `training_submit/H20/run_robotwin2_local.sh`，输出 JFS、输入 bucket 只读。默认 micro=32、accum=2、15,000 步、warmup 1,000 步，每卡 16 个 DataLoader workers、每 worker prefetch 16；可通过对应 `UFLOW_*` 环境变量调整，已启动任务不受影响。默认仍仅选每源 4 条、留出 5 条、每 10 步验证且不保存 checkpoint；正式全量训练需显式设置数据范围、验证和保存策略。这组新参数尚未在此任务实测。
当前 H20 镜像不包含该表示适配器所需的 `scipy` 和 `pytorch-kinematics`（包括 joint 模式），短测需要额外的 Python 3.10 依赖目录，通过 `UFLOW_EEF_SITE` 提供；`UFLOW_RUNTIME_SITE` 提供 APSW 等运行时依赖。集群正式运行前需将这些依赖放入镜像或随任务上传，不能依赖开发机 `/tmp`。

本机可用目标镜像准备独立依赖目录，不覆盖镜像中的 Torch/NumPy：

```bash
export UFLOW_EEF_SITE=/tmp/uflow-robotwin-eef-$UID
mkdir -p "$UFLOW_EEF_SITE"
docker run --rm --user "$(id -u):$(id -g)" --network host --entrypoint python \
  -v "$UFLOW_EEF_SITE:/eef" -e HOME=/tmp \
  docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1 \
  -m pip install --no-cache-dir --no-deps --target /eef \
  -i https://art-internal.hobot.cc/artifactory/api/pypi/pypi/simple \
  scipy==1.15.3 pytorch-kinematics==0.7.6 arm-pytorch-utilities==0.4.3 \
  pytorch-seed==0.2.0 lxml==5.4.0 absl-py==2.3.1 matplotlib==3.9.4 \
  contourpy==1.3.2 cycler==0.12.1 fonttools==4.60.1 kiwisolver==1.4.9 \
  pyparsing==3.2.5 python-dateutil==2.9.0.post0 six==1.17.0
export UFLOW_RUNTIME_SITE=/path/to/apsw-and-tensorboard
UFLOW_GPU_DEVICES=4,5 bash training_submit/H20/run_robotwin2_local.sh
```

2026-11-11 本机验证：posttrain EEF7、state joint，五源各取 4 条轨迹；约 1B 模型在两张 H20 上完成 20 步及第 10/20 步验证，loss 和梯度有限。固定验证集为 5 条轨迹、25 个窗口，实际覆盖 4 个本体；验证 loss 为 7.292 / 6.861，短测不足以判断收敛。输出保存在 JFS `uflow-training/2026-11-11/robotwin2_trajectory_172205_799339/`，不含 checkpoint。其他五类只完成配置和自动化回归，尚未逐类 GPU 训练。
