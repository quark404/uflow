# RoboTwin Piper 轨迹预训练：EEF 转换处理记录

更新：2026-11-06。目标是预训练真机轨迹，后训练使用 RoboTwin Piper **clean**。
本页记录选源、已有检查和待处理事项；**不是可直接启动的 EEF 训练配置**。

## 当前实验接口：HWM anchor 相机坐标（2026-11-06）

`hwm_piper_ego_v1` 是默认关闭的新在线模式，依据**本地 HWM 实现**，输出仍是
双臂 16D `[gripper, xyz, qwxyz] × 2`，只提取 HWM `robot_state` 的左右 TCP
slot。它是 JUICE 的候选纯 EEF action，不是 HWM preview 的 14D joint action。
所有转换在读取时发生，不写入原始 LMDB。

### 坐标与来源

采样 anchor 为图像所在时刻 `t`：所有未来 TCP 用同一个 `T_camera(t)←base`
转换，而不是各自用未来时刻的相机外参。将 JUICE 的 `top` 图像映射到 HWM
相应 setting 的最后一个相机；不允许覆盖成其他相机。

| 来源 | HWM 相机 | 从哪里得到 `T_camera(t)←base` |
|---|---|---|
| Beijing、Shanghai、fold-clothes、lowcam、highcam、Giga | `middle` | 读取 episode `extrinsic`，动态矩阵取 anchor |
| 新 AgileX | `front` | 同上 |
| 旧 AgileX | `mid` | 同上；仅外参 key 可按 HWM 代码回退 `middle` |
| Table30 ALOHA | `cam_high` | HWM 默认 `default_camera_parameters.json` 中 ALOHA 标定矩阵取逆；不是 episode 的 extrinsic |
| InternA1 Split ALOHA | `head` | episode `extrinsic` 取 anchor 后求逆 |
| RoboTwin Piper | `head_camera` | episode `extrinsic` 取 anchor，乘 HWM Piper 配置中的 `T_base2world` |

缺少指定图像相机、外参、标定文件，或者矩阵/文件哈希不符时拒绝读取，不回退单位矩阵。
Table30 标定文件与 URDF 都固定哈希；替换 HWM 快照必须重新对照并有意识地更新实现。
各 episode 最近 8 个相机变换缓存于当前 adapter 内。完整 episode 读取用于索引与验证，
其每步使用各自时刻相机；**训练窗口重新计算，整个窗口使用 anchor 相机**。

### 时间及有效性

- 对齐 HWM preview 的 `hist_steps=1`、`state_sampling_static_threshold=0`：以当前
  观测 `t` 为 anchor，目标按 `t+1 … t+H` 连续取原始保留步，不做 30 Hz 重采样。
  `H` 由任务和模型配置共同决定；可以采用 preview 的 48，但接口不强制 48。
  **相同的帧索引不代表相同的物理时间间隔**：各来源和 RoboTwin 的真实帧率、
  时间戳及掉帧情况尚未核实，不能将当前模式说成跨来源统一 Hz 或保证同一
  action chunk 覆盖相同时长。
- 这不是所有 HWM 数据集的原始默认值：Table30/InternA1 的 `SimpleStateSampling`
  默认静止阈值为 `1e-3`。这里统一为 0 是为了动作与图像时间不错位；尚未实现或验证
  非零阈值的训练模式。
- 对 AgileX/Table30/InternA1，按 HWM 的 `SimpleStateSampling` 用观测 joint 检查
  `-3.14 < q < 3.14`，先对观测值限幅，再按配置替换预测步的 master gripper；
  不满足条件的整步 mask。RoboTwin 使用它自己的采样器，不做该限幅。
- HWM 分片读取最多取当前片和必要的下一片，其 `remaining == pred_steps` 边界
  不读取下一片。JUICE 对该边界按 HWM 屏蔽实际不可用步，并过滤可能产生全无效
  action 的 anchor；world-model 样本若因此缺动作也过滤。超出 shard 的 horizon
  明确拒绝。HWM 对无效/尾部 padding 复制最后值；JUICE 用零加 mask，
  因此只保证有效位置和 mask 对齐，不保证 padding 数值相同。
- 当前没有复现 HWM 训练期的随机外参噪声、joint noise、图像重投影/增强；
  因此是无增强参考下的坐标与采样对照，不是整条训练流水线完全一致。

后续若要统一物理时间，应先逐来源核对原始时间戳、单位、帧率和 RGB/joint
同步关系，并与 RoboTwin 确认目标控制周期；视频导出函数的 `fps` 不能作为原始
采样频率证据。先保持本模式不变并报告间隔/掉帧分布，再单独版本化时间重采样：
用时间戳共同选取 RGB 和动作，位移插值、旋转使用球面插值，夹爪按其命令/观测
语义选择处理方式，越界或缺失时 mask；还需验证动作和目标图像落在同一时间轴。
这将是区别于当前 HWM 原始步索引处理的实验，不能声称已实现或已经验收。

### 配置与归一化

例如 Beijing（需将配置加入已准备的 source/catalog，而不是写回数据）：

```python
from juice.data.trajectories.piper_fk import hwm_tcp_normalization

conversion = {
    "type": "hwm_piper_ego_v1",
    "frame": "hwm_ego_camera",
    "gripper_source": "master",  # 缺 master 的 episode 必须单独选 observed
    "calibration_provenance": "HWM episode extrinsic; pinned dataset snapshot",
    "urdf_path": "/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814/agilex/piper/piper_description_dualarm.pruned.urdf",
    "urdf_sha256": "a51af052dc34de4b0630207f2df6d67444e2e9f2a75719bff1b40b7b3fc4c7a2",
}
normalization = hwm_tcp_normalization(
    conversion, "agilex", "horizon_beijing", "horizon_piper_435_low_beijing"
)
# source.action_conversion = conversion；source.normalization = normalization。
# 训练：action_dim=16, action_mode=fixed, action_normalization=hwm_affine；
# task horizon 与 action_horizon 必须一致。
```

Table30 额外提供 `camera_calibration_path`：
`/horizon-bucket/robot_lab2/datasets/all_data/table30v2/lmdb/default_camera_parameters.json`
及 `camera_calibration_sha256`：
`11e623f1a97f2e4cc9d94155f3e1567855248b3b1f7bf4727954515a3373b354`。
来源、setting 和 URDF 哈希见后面的表。Table30/RoboTwin 固定 observed；
InternA1 有 master 时用 master，缺 master 时单独用 observed；AgileX 可显式
选 master 或 observed，选择与 episode 内容不符时报错。**分别按来源的 HWM
min-max 归一化夹爪，xyz/quaternion 不归一化**；这不证明 master/observed
或各来源开合方向、机械安装和真实工具一致。新 ego 与旧固定 frame/native
action 不允许在同一训练选择中混用。
四元数使用 `qwxyz` 且按 `qw >= 0` 选符号；180° 附近仍可能出现符号不连续，
不能因为是四元数就假定时间曲线必然连续。当前训练输出是普通连续通道，不保证
预测四元数单位范数；后续执行桥接必须先检查并归一化，近零范数要拒绝执行。

### 预训练与后训练的 checkpoint 约束

- `resume` 用于继续训练，不是更换来源的微调：checkpoint 中的来源名称、转换
  和归一化合同必须完全一致。HWM ego 还要求保存的 `action_horizon` 与本次一致，
  不兼容时会在数据准备/CUDA 之前报错。这些检查**不锁定** catalog 内容、
  episode 选择、任务设置或 anchor stride；仍需自行冻结并核验数据清单和配置。
- 当前 `hwm_affine` 的 `init_from` 只允许 `init_backbone_only=true`，会重新
  初始化 action 权重。因此**不能把现有接口当成从预训练继承 action head 到
  RoboTwin 后训练**。切勿通过绕过 checkpoint 校验来迁移。
- 后续需要先验收两阶段的夹爪开合方向和语义、各来源的时间间隔与动作定义，
  再设计显式的完整权重迁移合同并测试；即使两边都是 16D、使用各自 HWM
  min-max，也不自动证明 action head 的归一化语义兼容。训练权重初始化与
  同一步优化器/EMA 恢复是两种不同操作。

### 已验证与剩余门槛

`tests.test_hwm_piper_ego` 使用每个来源已记录的 **1 条真实 episode、3 个 anchor、
每个最多 4 个未来步**，比较 HWM 相机读取/标定、`MoveEgoToCam`、
`SimpleStateSampling(static_threshold=0)`、`MultiArmKinematics` 和末端
slot 归一化，真实抽样四元数分量也直接对照，不仅比较等价旋转。
RoboTwin 相机取值按其 loader 代码构造，采样用其实际采样器。
还覆盖动态相机、inline/catalog/collection、分片边界、越界 mask，以及合成数据上的
16D CPU 前向/反向和不兼容 resume 在 CUDA 前报错。不是调用完整 HWM dataset
builder 的图像到模型端到端比较。

尚未做全量逐轨迹/逐帧验收、真实图像投影或真机回放；相机、夹爪语义与物理 TCP
仍须独立核验。未完成差集/附件/跨路径去重、失败包处理、GPU 正式训练与吞吐评估、
EEF→控制器桥接和预训练→后训练 action head 迁移；不要据此直接启动正式混源训练。
具体复现命令是下方 Docker 命令将模块改为 `tests.test_hwm_piper_ego`。

## 当前对齐基准：HWM TCP slot（2026-11-06）

以下是上一轮固定 frame 模式 `hwm_piper_tcp_v1`；新训练优先评估上方
`hwm_piper_ego_v1`，不可混用。固定 frame 模式对齐本地 HWM 当前配置中的
`link6_tcp` 和末端 slot，而不是将飞书摘要中的 finger 中点和 `R @ A` 作为已实现事实：

```
双臂 16D = [left_gripper, left_xyz, left_qwxyz,
            right_gripper, right_xyz, right_qwxyz]
```

它是从 HWM 每关节 8D `robot_state` 中提取两个末端 slot 所构造的动作空间，
**不是说 HWM 原训练 action 就是纯 16D EEF**。关节来自观测状态；夹爪使用来源
指定的 master 或 observed 原始值。归一化复现 HWM 默认的末端 slot 行为：各源
gripper 使用对应 HWM `min_max` scale/shift，xyz 和 quaternion 保持原值，
不裁剪。它不是 EEF xyz z-score；也不能保证不同来源夹爪实际开合语义一致。

Beijing、Shanghai、fold-clothes、新 AgileX、lowcam、highcam、旧 AgileX、
Giga、Table30 ALOHA、InternData Split ALOHA、RoboTwin Piper clean 均有
独立 source/setting 约束，按照 HWM 的相应 URDF、关节索引和 TCP 做 FK。
URDF 哈希锁定本次使用的 HWM 资产，训练读取时转换，不改 LMDB。
InternData 的其他轴置零与本地 HWM FK 一致，**不等于已确认真实升降位置**；
RoboTwin 只通过包目录名筛选 clean，不能证明包内数据身份。Giga 的 pack/UUID、
低高相机差集、附件与去重门槛仍有效。

| source | HWM FK 资产/索引 | 默认夹爪归一化参考 |
|---|---|---|
| Beijing | AgileX Piper / 0–5、8–13 | AgileX 默认 |
| Shanghai | AgileX Piper / 0–5、8–13 | AgileX 默认 |
| Shanghai fold-clothes | AgileX Piper / 0–5、8–13 | AgileX 默认 |
| 新 AgileX、lowcam、highcam、旧 AgileX、Giga | AgileX Piper / 0–5、8–13 | AgileX 默认；master/observed 按 episode 验证 |
| Table30 ALOHA | Table30 Piper / 0–5、8–13 | Table30 ALOHA 左右臂各自的 observed |
| InternData Split ALOHA | Split ALOHA Piper / 1–6、9–14，其他轴零 | InternData Split ALOHA；有 master 时用 master |
| RoboTwin Piper clean | RoboTwin Piper / 0–5、8–13 | RoboTwin Piper observed |

参考系要求显式提供 `common_from_base` 和标定来源；`base` 只允许单位矩阵，
多源训练不能将各自 `base` 当作同一坐标系。此固定 frame 模式仅支持
**配置中固定的变换**，不按每个 episode/anchor 读取相机外参；如需按
anchor 的相机坐标，请使用上方的 `hwm_piper_ego_v1`。
只有在固定变换对目标数据确实有效并完成验证后才能使用。

生成每源归一化配置示例（以下为接口示意，不是经标定的训练配方）：

```python
from juice.data.trajectories.piper_fk import hwm_tcp_normalization

conversion = {
    "type": "hwm_piper_tcp_v1",
    "frame": "base",
    "gripper_source": "master",  # RoboTwin/Table30 用 observed；按实际 episode 验证
    "calibration_provenance": "填写实际坐标及标定版本",
    "urdf_path": "/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814/agilex/piper/piper_description_dualarm.pruned.urdf",
    "urdf_sha256": "a51af052dc34de4b0630207f2df6d67444e2e9f2a75719bff1b40b7b3fc4c7a2",
    "common_from_base": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
}
normalization = hwm_tcp_normalization(
    conversion, "agilex", "horizon_beijing", "horizon_piper_435_low_beijing"
)
# 将 conversion 和 normalization 分别填入 source 的 action_conversion / normalization；
# 训练模型需显式配置 action_dim=16、action_normalization=hwm_affine。
```

比较及回归入口是 `tests.test_hwm_piper_tcp`：真实样本测试读取已有的每源一个
episode、至多 32 帧，用相同的**人工测试矩阵**分别运行 JUICE 在线 loader 和
HWM `MultiArmKinematics`，对比末端 slot 与对应归一化；人工矩阵不是相机标定。
合成测试覆盖 padding、完整 episode/window 一致性、source 限制和 16D 训练反传。
11 个 source 的上述比较均通过；相关轨迹、训练桥接和旧转换回归共 **177 项通过**。
这不是全量数据、相机投影或硬件真值验收。

只读复现 HWM 真实样本对照（从仓库根执行，使用临时目录，不写原始数据）：

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" --cpus 3 --memory 6g \
  --read-only --tmpfs /tmp:rw,size=512m \
  -e HOME=/tmp -e MPLCONFIGDIR=/tmp/matplotlib -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONPATH=/repo:/hwm \
  -e HWM_ROOT=/hwm -e HWM_DATA_BASE=/horizon-bucket/robot_lab2/datasets/all_data \
  -v "$PWD":/repo:ro -v /home/users/yaoting.huang-labs/hwm-main:/hwm:ro \
  -v /horizon-bucket/robot_lab2:/horizon-bucket/robot_lab2:ro \
  -v /horizon-bucket/robot_lab:/horizon-bucket/robot_lab:ro -w /repo \
  --entrypoint python docker.hobot.cc/auto/robot_lab/yuhan.guo-labs/hwm:sam3-pixel-aligned-20260914 \
  -m unittest tests.test_hwm_piper_tcp -v
```

下方原 `14D rotvec + 0–1 gripper` 是此前的实验性替代方案，**并非当前 HWM
对齐基准**；原有报告保留供追溯，不能将其作为对 16D 或实际标定的证明。

## 目标与判断标准

- 双臂保留完整 14D：`[left_x, left_y, left_z, left_rx, left_ry, left_rz, left_gripper, right_x, right_y, right_z, right_rx, right_ry, right_rz, right_gripper]`。位置用米，旋转为弧度制 rotvec，夹爪为标定后的 0=关闭、1=张开。
- 当前真机转换器得到的是**观测到达位姿目标**，夹爪可来自 master 或 observed；它不是原始控制器命令。未来步与图像必须在同一时间轴对齐。
- “数值可算”只说明可以产出候选；“可直接用于训练”还要求来源的机械臂顺序、参考系、实际 TCP、夹爪、时间和去重等验收。FK 与记录位姿可能由同一运动学链生成，数值吻合不是独立物理标定。
- 训练时读取并转换，**不修改原始 LMDB**。Cartesian v1/v2 只覆盖 `agilex` 指定 setting 的 `[T,2,7]` 格式，默认关闭；v1 的 `frame` 仅为标识，不变换坐标，v2 支持显式实测的 base/TCP 刚体变换。Giga、Table30、InternData 和 RoboTwin 使用各自的 FK preset，不能通过改变名字使用 Cartesian codec。

## 第一轮：优先容易对齐的数据

| 来源 | 已知规模及性质 | EEF 状态 | 加入第一轮前的门槛 |
|---|---|---|---|
| `horizon_beijing` | 旧 catalog train 69,568 | 12 条各抽 64 帧、另 3 条逐帧：记录 Cartesian 转 TCP 后与真机 Piper FK 数值一致；已有实验性在线转换器 | 核验 frame/TCP、master/observed、夹爪端点、时间，逐条验收并去重 |
| `horizon_shanghai` | 旧 catalog train 9,944 | 同上，12 条各抽 64 帧、另 3 条逐帧 | 同上，并与 lowcam 去重 |
| `horizon_shanghai_fold_clothes` | 旧 catalog train 23,967 | 同上，12 条各抽 64 帧、另 3 条逐帧 | 同上，并与 highcam 去重 |
| `horizon_agilex_piper` | 当前 HWM 164 包、34,438 原始 index keys | 12 条各抽 64 帧、另 3 条逐帧数值一致；可尝试现有转换器 | 新建 catalog/清单，核对本体、语义、标定、去重与逐条验收 |
| `horizon_shanghai_lowcam` 新增差集 | 相对基线物理包差集 12 包、1,487 原始 index keys | lowcam 整个来源的 12 条各抽 64 帧、另 3 条逐帧数值一致；**这些样本可能与基线重叠，不能代表差集验收** | 固定差集 manifest，专门抽查并逐条验收，做跨路径内容去重 |
| `horizon_shanghai_highcam` 新增差集 | 相对基线物理包差集 18 包、3,150 原始 index keys | highcam 整个来源的 12 条各抽 64 帧、另 3 条逐帧数值一致；**不代表差集验收** | 同 lowcam；疑似 `gripper_sleeve_sharp` 等附件包先隔离，确认实际工具 TCP |
| 旧 `agilex` master 子集 | 旧 catalog 共 15,193；历史逐轨迹语义审计 4,895 master、10,298 observed | 全来源抽 12 条中 master 2 条、observed 10 条均与 FK 数值一致；另 3 条逐帧均为 observed，**不是 master 子集的逐帧验收** | 明确筛选 master episode、单独建立清单和逐帧验收；与新版去重，不将 observed 静默当 master |

三个基线的旧 catalog 库存合计 **103,479 条**，尚未作跨源去重和新的验证集划分。
新版 AgileX 和两类上海物理包差集合计 **39,075 个原始 index keys**；并非去重、过滤与 EEF 验收后的有效轨迹，不能直接加到 103,479 条上。不同版本数据快照也不保证一致。

第一轮抽样的共同证据见 [piper_20261106_v2.json](eef_checks/piper_20261106_v2.json) 和 [piper_20261106_all_frames.json](eef_checks/piper_20261106_all_frames.json)。两次采样有重复，且前者是来源级而不是差集级抽样。对于真机 Cartesian，前者 88 个条目、每条最多 64 帧，最大位置逐分量误差约 `5.96e-8 m`、最大旋转测地误差约 `3.80e-7 rad`；后者 23 条、25,048 帧，分别约 `5.96e-8 m`、`3.72e-7 rad`。这些误差不证明物理 frame/TCP 或夹爪正确。

## 第二轮：扩大规模

| 来源 | 数量 / 已读字段 | 能否转 EEF？ | 当前阻塞及处理 |
|---|---|---|---|
| `horizon_giga_piper` | 当前 HWM 48 包、11,072 原始 index keys；12 条抽样均有 14D joint/master、未发现 Cartesian | **在线 FK 候选已实现**：真实抽样对照 HWM 数值一致，但尚不能认定物理转换正确 | 核实际硬件、URDF、关节顺序、统一 frame/TCP、master 夹爪和时间；对照独立标注/仿真回放。不同包可能共用 raw UUID；新 catalog 使用包含解析后 pack 的逻辑身份、保留 raw UUID 读 LMDB，再做跨路径内容去重 |
| `table30v2_aloha` | 旧 catalog train 10,554；本次 3 包 6 条，joint `[T,14]`、Cartesian `[T,14]`，抽样无 master | **可以计算 FK 候选**，不能直接套第一轮 Cartesian 转换器；记录位姿的分块、四元数、frame 和 TCP 还未确定 | HWM 的 Table30 ALOHA URDF 与第一轮真机 Piper URDF 哈希相同，但相同 URDF 不证明真实安装/记录坐标相同；使用独立 FK preset；确认 exporter、左右臂坐标、工具及 observed 夹爪方向/端点，Table30 自身评测按协议留出 |
| `interna1_agile_split_aloha` | 旧 catalog **部分** 66,096 条，152 包中 151 扫描、1 失败；本次 3 包 6 条 joint/master `[T,14]`，Cartesian `[T,2,4,4]` | **可以用该来源专用 URDF 计算 FK 候选**，也存在可检查的齐次矩阵；两者的具体 frame/TCP 关系未确认，不能直接混进第一轮 | 确认 Split ALOHA 安装及 HWM 指定关节索引、矩阵方向/参考系、master 夹爪、真仿组成和时间；修复或隔离失败包并重建版本化 catalog；专用 FK preset 必须提供实测固定升降轴数值 |

### 本次新增的小样本证据

只读复用了历史动作审计中选定的每源 3 包 6 条轨迹，每条均匀选 64 帧；未读图像、未做全量审计。完整 ID、路径、输入/URDF/脚本哈希和逐条结果见 [piper_expansion_20261106_v2.json](eef_checks/piper_expansion_20261106_v2.json)。

- **Table30**：6 条 384 帧的专用 URDF FK 矩阵均有限，FK 旋转矩阵→rotvec→矩阵最大误差 `3.45e-7`。假设 `[T,14]` 是每臂 `[xyz,xyzw]`，各四元数范数很接近 1，但这不能确认顺序或 frame；在该假设下再套第一轮固定 TCP 变换，抽样最大位置逐分量差约 `0.660 m`、最大旋转差约 `0.641 rad`，**不能直接复用**。此差异可能来自坐标、工具或编码等，不能仅凭该结果确定原因。
- **InternData**：6 条 384 帧的专用 URDF FK 矩阵均有限；记录的 `[T,2,4,4]` 底行、正交性和行列式检查在抽样上近似齐次刚体矩阵，最大正交性误差约 `6.70e-7`。若假设记录矩阵直接就是该 URDF 基座下的 TCP，最大位置逐分量差约 `0.677`（记录位置单位尚需确认）、最大旋转差约 `π rad`；**该假设不成立**，不能据此判定矩阵方向或具体变换。
- 这两项 FK 旋转往返仅验证数值表达，不证明模型与硬件一致；夹爪没有做端点标定，不能产出已验收的完整 14D action。历史报告中 InternData 失败包的错误为 `index length mismatch: declared=None, actual=0`，不是“数据为空”的结论。
- 前一版诊断 [piper_expansion_20261106.json](eef_checks/piper_expansion_20261106.json) 保留作为历史记录；它没有矩阵对照，脚本哈希对应运行时版本。
- 当前结果中的 12 条均完成数值探针，无读取错误；另核对报告脚本哈希、字段形状与上述假设的误差。现有 `tests.test_piper_eef` 回归 7 项通过；这不是对新来源的训练或物理验收。

复现当前第二轮探针，使用有 `torch`、`scipy`、`pytorch_kinematics` 等依赖的 HWM 环境：

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" --cpus 2 --memory 5g \
  --read-only --tmpfs /tmp:rw,size=512m \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e MPLCONFIGDIR=/tmp/matplotlib -e PYTHONPATH=/repo:/hwm \
  -v "$PWD":/repo:ro -v /home/users/yaoting.huang-labs/hwm-main:/hwm:ro \
  -v /horizon-bucket/robot_lab2:/horizon-bucket/robot_lab2:ro \
  -v /horizon-bucket/robot_lab:/horizon-bucket/robot_lab:ro \
  -v /jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/trajectory_catalogs/hwm_action_audit_v1/consolidated.json:/input/action_audit.json:ro \
  -w /repo --entrypoint python docker.hobot.cc/auto/robot_lab/yuhan.guo-labs/hwm:sam3-pixel-aligned-20260914 \
  -m data.trajectory_datasets.audit_piper_expansion_eef --hwm-root /hwm \
  --data-base /horizon-bucket/robot_lab2/datasets/all_data \
  --historical-report /input/action_audit.json > /tmp/piper_expansion_new.json
```

探针使用历史审计的 episode ID，不代表随机或全集抽样；读取完整数值序列，再均匀抽帧做 FK。实际访问仍会产生少量共享存储 I/O。

## 归一化与落地顺序

1. 先固定各来源的物理坐标系和 TCP，确认每臂夹爪端点/开合方向、master/observed、采样频率和命令/观测对齐。需要变换的来源先实现并验收显式坐标变换；不要只把 `frame` 写成同一字符串。
2. 生成版本化 source/pack/episode manifest，处理路径别名与跨路径内容去重、附件过滤、失败包和 session 级 train/val。对入选清单**逐轨迹逐帧**审计，记录通过、拒绝及原因；目前没有完成这一步，现有全量扫描选项也不是 manifest 驱动。
3. 仅用固定 train 集的转换结果拟合共享 XYZ 各维 q01/q99，候选 `shift=(q99+q01)/2`、`scale=(q99-q01)/2`；rotvec 候选 `shift=0, scale=π`，已标定夹爪候选 `shift=scale=0.5`。记录采样权重/统计版本，val 和 RoboTwin 不参与拟合；报告范围外比例，不静默截断。已提供受清单约束的统计实现，**尚未拟合正式统计**。
4. 使用 `hwm_affine` 和与每源转换配置匹配的 provenance；旧 14D 关节归一化不能用于 14D EEF。当前固定 action 模式拒绝 master 与 observed 语义混用。完成代码测试、真实小样本训练和 GPU 吞吐后再决定扩源。
5. RoboTwin Piper clean 作为后训练，不把 noise 默认混入；当前 clean 的 FK、仿真 frame/TCP/夹爪及 EEF→IK/执行器均未验收，现有评测入口是 qpos。现有 checkpoint `resume` 要求来源和归一化精确匹配，`init_from` 对 affine action head 仅支持 backbone-only；因此预训练到后训练的 action head 迁移也仍需实现和测试。

当前在线实现、转换公式、完整测试范围及进一步背景见 [ROBOTWIN_PIPER_EEF.md](ROBOTWIN_PIPER_EEF.md)；旧动作范围检查见 [ACTION_NORMALIZATION.md](ACTION_NORMALIZATION.md)。

## 本次搭建：分来源在线转换（默认关闭）

按每臂 `[xyz(m), rotvec(rad), openness]` 输出，共 14D；它是两只 EEF，而不是 14 个关节。读取动作时生成，原始数据不变。以下是**代码支持范围，不是物理验收或已启用的训练配方**。

| 数据集 | 转换入口 / 当前处理 | 明确不能省略的工作 |
|---|---|---|
| Beijing、Shanghai、fold-clothes | 原始 `[T,2,7]` Cartesian，`piper_recorded_xyzw_v1`；若来源基座或实际工具需变换用 v2 | 确认各源和各 episode 的基座/TCP/夹爪/时间，不因共用转换器就认为同框架 |
| 新 AgileX | 同上，需新 catalog | 逐条验证本体、master/observed、去重 |
| Shanghai lowcam 差集 | 同上 | 先确定物理包差集 manifest，跨路径内容去重；已有来源级抽样不代表差集 |
| Shanghai highcam 差集 | 同上 | 附件包单独隔离并标定真实工具，不能把普通夹爪变换用于附件 |
| 旧 AgileX master 子集 | 同上 | 分离含 master 的轨迹并验收；非 master 输入会在转换时拒绝，当前未生成 master 清单 |
| Giga | `piper_fk_urdf_v1`，使用 AgileX Piper 专用 URDF 和 0–5 / 8–13 关节映射 | 要新 catalog 开启 `identity_policy: pack_uuid`；这不是跨包内容去重，需实测 base/TCP/夹爪 |
| Table30 ALOHA | `piper_fk_urdf_v1`，Table30 专用 URDF、0–5 / 8–13；保留 observed 夹爪来源 | 记录的 Cartesian 格式/坐标未确认；不得套 v1；确认装配、工具、夹爪和 benchmark 留出 |
| InternData Split ALOHA | `piper_fk_urdf_v1`，专用 URDF、1–6 / 9–14 | 必须显式提供实测 `lifting_joint`；验证安装、矩阵语义、真仿组成，失败包需处理 |
| RoboTwin 2.0 Piper clean | `piper_fk_urdf_v1`，仿真专用 URDF，运行时限制 clean 包 | 确认 simulator 坐标和夹爪；EEF→IK/执行器与回放尚未实现；noise 禁止此入口 |

新增转换器与训练 bridge 位于 `juice/data/trajectories/{piper_eef,piper_fk,hwm}.py` 和 `juice/train/trajectory_data.py`。FK 使用显式 `common_from_base @ T_base_link @ tcp_from_link[arm]`；Cartesian v2 使用 `common_from_base @ T_base_candidate @ candidate_from_tcp[arm]`，候选 TCP 为 v1 解出的 TCP。矩阵必须为有效的齐次刚体变换；数值和来源必须由实测提供，不因写了相同 `frame` 就视为对齐。InternData/Table30 的 window 目前回退为读取完整 episode，吞吐有待测量。

### 本次 FK 真实样本回归

[eef_checks/piper_fk_online_20261106_v2.json](eef_checks/piper_fk_online_20261106_v2.json) 使用旧审计选出的 Giga 3、Table30 6、InternData 6、RoboTwin clean 2 条，每条最多 64 帧，共 17 条、1,088 帧。在线 codec 与同版本 HWM FK 对照，最大 XYZ 逐分量差为 `0 m`，最大旋转测地角差 `1.46e-7 rad`；夹爪只验证了使用虚拟宽端点的运算。报告保留 URDF、输入和代码哈希与逐条身份。测试用的 identity frame/TCP、InternData 零升降和宽端点**都不是物理标定，不可复制为训练参数**。两侧复用相同运动学库/URDF，只能验证代码与 HWM 一致，不构成独立硬件真值。

复现（只输出到新本地文件；原 LMDB/旧报告不变）：

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" --cpus 2 --memory 5g \
  --read-only --tmpfs /tmp:rw,size=512m \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e MPLCONFIGDIR=/tmp/matplotlib -e PYTHONPATH=/repo:/hwm \
  -v "$PWD":/repo:ro -v /home/users/yaoting.huang-labs/hwm-main:/hwm:ro \
  -v /horizon-bucket/robot_lab2:/horizon-bucket/robot_lab2:ro \
  -v /horizon-bucket/robot_lab:/horizon-bucket/robot_lab:ro -w /repo \
  --entrypoint python docker.hobot.cc/auto/robot_lab/yuhan.guo-labs/hwm:sam3-pixel-aligned-20260914 \
  -m data.trajectory_datasets.audit_piper_fk_online --hwm-root /hwm \
  --data-base /horizon-bucket/robot_lab2/datasets/all_data \
  --recorded-report /repo/data/trajectory_datasets/eef_checks/piper_20261106_v2.json \
  --expansion-report /repo/data/trajectory_datasets/eef_checks/piper_expansion_20261106_v2.json > /tmp/new_fk_audit.json
```

### 归一化工具和来源契约

`juice/data/trajectories/eef_statistics.py` 及 `python -m data.trajectory_datasets.fit_piper_eef_stats` 通过明确的 train manifest 和独立来源配置读取已发布、签名一致的 catalog。manifest 格式为 `{"version":1,"split":"train","episodes":[{"source":"来源名","pack":"绝对包路径","uuid":"原始UUID"}]}`。输入必须与 manifest 精确匹配；拒绝重复物理包 UUID、非 train、缺失项、不同 frame 或 master/observed 语义。每条从有效帧均匀选最多指定上限，所有选中帧等权；短轨迹可能少于上限。总体采样预算最多 200 万帧，超出需调整上限或重新固定清单。

只用这些 train 样本对左右 XYZ 各轴分别拟合 q01/q99，rotvec 的 `shift=0, scale=π`，openness 的 `shift=scale=0.5`，不截断。输出是按来源索引的 `hwm_affine` 配置，带转换契约、manifest/config/catalog 哈希、采样策略和各源采样数量。示例命令（这些文件必须先经人工标定、划分、验收后生成）：

```bash
python -m data.trajectory_datasets.fit_piper_eef_stats \
  --manifest /path/to/verified-train-manifest.json \
  --source-config /path/to/verified-beijing-source.yaml \
  --source-config /path/to/verified-shanghai-source.yaml \
  --max-frames-per-episode 16 > /tmp/new-eef-statistics.json
```

将每源对应的输出条目分别放入该源的 `normalization`，并保留对应 `action_conversion`；不要使用旧的关节统计。程序能检查 train 标签和 catalog 成员，但**无法证明清单中的 session 与 val/test 隔离，也无法自动发现跨路径内容重复**；这些必须先外部验收。没有经过验收的 manifest、来源参数时不可拟合正式统计。
