# RoboTwin Piper：预训练选源与在线 EEF 转换

更新：2026-11-06。**当前是实验性读取接口和数值抽样，不是可直接启动的预训练／后训练配方。** 原始 LMDB、历史 catalog、现有训练配置和实验输出均不修改。

> 下方保留的是此前实验性 14D rotvec 转换与诊断记录。新的 HWM 对齐基准为
> `hwm_piper_ego_v1` 双臂 16D TCP slot，按图像 anchor 转到 HWM 相机坐标；
> 区别、使用约束及剩余验收见 [pretrain_traj.md](pretrain_traj.md)。旧 14D
> 结果不能当作新格式或硬件标定验收。

## 数据选择记录

- 基线预训练：`horizon_beijing`、`horizon_shanghai`、`horizon_shanghai_fold_clothes`。已有旧 catalog 的 train 库存分别为 69,568、9,944、23,967 条，合计 103,479 条；这是去重和划分验证集之前的库存，不是 EEF 验收通过数。
- 扩展优先考虑 `horizon_agilex_piper`，以及 `horizon_shanghai_lowcam`、`horizon_shanghai_highcam` 中扣除基线的物理包差集。当前 HWM 配置命中及索引数分别为 164 包／34,438 keys、12 个差集包／1,487 keys、18 个差集包／3,150 keys。索引 key 数并未过滤 error、验证轨迹或内容去重，不能直接加到基线。highcam 中部分夹爪附件需单独核 TCP。
- `horizon_giga_piper` 为 48 包／11,072 个原始 index keys，抽样缺 Cartesian；现已提供默认关闭的在线 FK 候选，但不能直接开训。不同包可能有相同 raw UUID；已提供可选 pack+UUID 身份，须新建 catalog，且仍需跨路径内容去重。
- 旧 `agilex` 有 15,193 条已登记轨迹，历史审计 4,895 master、10,298 observed 夹爪；不能静默当成统一语义。`challenge_self_collect` 149 条可进一步查重；`table30v2_aloha`、`interna1_agile_split_aloha` 需要分别验证安装、帧和关节映射。
- 后训练目标是 `robotwin2_0_piper` clean，旧 catalog 库存 5,333 条；noise 7,996 条单列，默认不混入。现有 `hwm_selected.yaml` 同时包含 clean 和 noise，不是 clean-only 过滤。

上述新来源的计数来自当前 HWM 的路径发现，与旧冻结 catalog 不保证是同一快照；不同路径仍可能内容重复。Piper-X、Piper-old 和其他本体不能因 action 维度同为 14 而归入本体一致集合。

## 转换契约

实验性类型 `piper_recorded_xyzw_v1` 假定记录的每臂 Cartesian 是 `[x,y,z,qx,qy,qz,qw]`，且相对于 HWM 对应 Piper URDF 的 TCP：

```
T_base_recorded = T_base_tcp @ D
D.translation = [0, 0, -0.14] m
D.rotation = Rz(+pi/2)
T_base_tcp = T_base_recorded @ inverse(D)
```

输出为 `[left_xyz, left_rotvec, left_openness, right_xyz, right_rotvec, right_openness]`；位置单位米、rotvec 单位弧度。pose 是**观测到达状态**，不是控制器原始指令。夹爪取同目标帧的 master 或 observed，按每臂闭合／张开端点线性映射到 0／1，越界报错而非截断。零四元数、非单位四元数、错误维数或不匹配的夹爪来源会拒绝；非有限观测导致整帧 mask，满足现有训练 bridge 的逐帧有效性要求。rotvec 在 π 处有分支，比较姿态应比较旋转矩阵或测地角。

该假设是根据数值对照得出的候选，记录和 FK 可能共享同一运动学来源，因此**不证明实际相机／物理 TCP／夹爪标定正确**。两个来源写相同 `frame` 字符串也不能证明真实安装一致。不得把夹爪端点、frame 或统计值用猜测值填入正式训练。

## 真实数据抽样审计

可复现机器报告：[eef_checks/piper_20261106_v2.json](eef_checks/piper_20261106_v2.json)，包含脚本、转换器及 HWM 源文件的 SHA256；先前结果保留为 `piper_20261106.json`。`audit_piper_eef.py` 使用当前 HWM 配置路径，每来源最多均匀选 6 个包，每包取索引中前 2 条合格记录，逐条读取完整 joint/master/Cartesian 序列并选最多 64 帧验证；不读取图像。低／高相机和基线有包重叠，因此以下是**采样条目而非唯一轨迹数**。日志中的夹爪端点是仅用于运行数学转换的宽虚拟区间，不是训练标定。

| 来源 | 采样条目 | 结论 |
|---|---:|---|
| Beijing | 12 | 记录转换结果与真机 Piper URDF FK 数值一致 |
| Shanghai | 12 | 同上 |
| fold-clothes | 12 | 同上 |
| 新 AgileX Piper | 12 | 同上 |
| Shanghai lowcam / highcam | 各 12 | 同上，但各有基线重叠，非差集全覆盖 |
| 旧 AgileX | 12 | 同上；样本 observed/master 具体见 JSON，整体已知混合 |
| Challenge self-collect | 4 | 同上 |
| Giga Piper | 12 | 抽样 Cartesian 缺失；FK 有有限结果，物理及标签含义未验收 |
| RoboTwin Piper clean | 2 | Cartesian 为 `[T,14]` 而非该转换器要求的 `[T,2,7]`；FK 有有限结果，但真实仿真 Cartesian 编码、坐标系和 TCP 未验收 |

共 102 个采样条目、6,528 个采样时间步（含重复包／轨迹）；88 个真机 Cartesian 条目对 FK 的最大位置逐分量误差 `5.97e-8 m`、最大旋转测地误差 `3.80e-7 rad`。这只说明抽样数值匹配，**不等于每条轨迹均正确**。脚本的 `--packs 0 --episodes-per-pack 0 --frames 0` 可以对当前 HWM 所有命中包逐条逐帧计算，但可能产生很大共享存储 I/O，且不是已固定的去重 train manifest；应先固定入选范围，再安排受控全量验收，不能把它的原始总数当训练数。

另做了一轮每来源最多 3 个包、每包 1 条轨迹的**整条逐帧**验证，报告见 [piper_20261106_all_frames.json](eef_checks/piper_20261106_all_frames.json)。27 个条目共 29,627 帧，包含重复包／轨迹；其中 23 个真机 Cartesian 条目共 25,048 帧与 FK 数值一致，最大位置逐分量误差 `5.97e-8 m`、最大旋转测地误差 `3.72e-7 rad`。Giga 3 条和 RoboTwin clean 1 条仅取得有限 FK 候选，不能作为一致性或物理正确性验证。这仍不是全集，也不能替代物理标定。

复现当前有界审计，在仓库根执行（结果只写本地新文件；勿指向原始数据或旧报告）：

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" --cpus 2 --memory 5g \
  --read-only --tmpfs /tmp:rw,size=512m \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e MPLCONFIGDIR=/tmp/matplotlib -e PYTHONPATH=/repo:/hwm \
  -v "$PWD":/repo:ro -v /home/users/yaoting.huang-labs/hwm-main:/hwm:ro \
  -v /horizon-bucket/robot_lab2:/horizon-bucket/robot_lab2:ro \
  -v /horizon-bucket/robot_lab:/horizon-bucket/robot_lab:ro -w /repo \
  --entrypoint python docker.hobot.cc/auto/robot_lab/yuhan.guo-labs/hwm:sam3-pixel-aligned-20260914 \
  -m data.trajectory_datasets.audit_piper_eef --hwm-root /hwm \
  --data-base /horizon-bucket/robot_lab2/datasets/all_data \
  --packs 6 --episodes-per-pack 2 --frames 64 > /tmp/piper_eef_audit.json
```

真机 URDF SHA256 `a51af052dc34de4b0630207f2df6d67444e2e9f2a75719bff1b40b7b3fc4c7a2`；仿真 URDF SHA256 `feed1958561bb1b40b851c45962d5a590114c7c63a78727ae56a1a4c555ab65e`。路径、轨迹、误差及逐条状态在 JSON。

## 在线接入与归一化

`juice/data/trajectories/hwm.py` 的完整 episode 和按需 window 两条读取路径均支持可选转换；默认缺省时维持原有关节行为。仅在 source 的 `action_conversion` 或 collection 对应 source 的 `overrides.<source>.action_conversion` 显式提供全部字段后开启。例如 v1：

```yaml
type: piper_recorded_xyzw_v1
frame: VERIFIED_COMMON_FRAME_ID  # 仅示意，必须先完成真实标定
gripper_source: master          # 或 observed，必须与该 episode 一致
gripper_closed: [LEFT_CLOSED, RIGHT_CLOSED]  # 需替换为实测数字
gripper_open: [LEFT_OPEN, RIGHT_OPEN]        # 需替换为实测数字
calibration_provenance: VERIFIED_CALIBRATION_VERSION
```

转换读取原始 Cartesian 和 joint，不写回 LMDB；不存在 Cartesian 的 Giga 和 RoboTwin、Piper-X、不同本体不会走此 Cartesian 入口；Giga 和 RoboTwin clean 可使用下述独立 FK 候选。涉及附件或混合本体的包仍须人工隔离；代码无法从格式判断物理 TCP 是否正确。当前固定 action 模式会检查所有来源的字段和语义一致，`master` 与 `observed` 刻意具有不同的语义标识，不能直接混合。

训练要求新的 `hwm_affine` 14D 统计，`fields` 必须与 `EEF_FIELDS` 相同，`semantics` 必须是转换器给出的值；`provenance.action_conversion` 必须完整等于该源配置，checkpoint 随现有 normalization 一起保存该契约。**旧 `agilex_hwm_min_max` 和 `robotwin_piper_hwm_min_max` 是关节统计，不可用于 EEF。** 推荐先按 session/episode 去重及固定 train/val，再只对 train 的统一参考系拟合 xyz 各维 q01/q99；`shift=(q99+q01)/2`，`scale=(q99-q01)/2`，rotvec 用 π，openness 用 `shift=scale=0.5`。所有分量需版本化、正尺度和分位采样权重记录；affine 不截断，单独报告验证集超出比例。已实现清单驱动的统计工具，尚未拟合或生成正式统计表。

当前 checkpoint 的 `resume` 要求按 source 的 normalization 整体相等，`init_from` 对 affine action head 只允许 backbone-only；因此换到 RoboTwin 后训练时，**不能直接声称已有完整 action head 的预训练→后训练迁移**，需要在明确兼容契约后单独实现并测试迁移。

## 测试与剩余门槛

- 合成测试覆盖数学与夹爪、四元数符号和 π、异常拒绝、完整 episode／跨 shard window／padding 等价、原始值未变、旧 catalog 复用、normalization 契约、训练 batch 及 CPU 小模型 forward/backward；并回归 HWM 原有关节路径。
- 仍需生成去重、session 级 train/val 和 clean-only manifest，逐条验收选中数据及报告过滤原因，独立确认每来源真实 frame/TCP/夹爪、master/observed 含义和时间同步，再用固定 train 拟合归一化。
- RoboTwin 还需确认 simulator exporter、sim URDF/FK 帧、夹爪、控制频率，并实现 EEF→IK/控制器回放；现有评测入口是 qpos，不能直接喂 14D EEF。
- 尚未进行真实来源 EEF 训练、GPU 性能测试、仿真闭环回放或全量物理校准，也未批准任何来源正式训练。

## 各来源参数及在线接口（新增，实验性）

逐源状态、测试结果及归一化命令见 [pretrain_traj.md](pretrain_traj.md#本次搭建分来源在线转换默认关闭)。以下是接口说明，不提供假标定值，也不是可启动的配置。

需要统一实测坐标和工具时，Cartesian v2 在 v1 字段上增加：

```yaml
type: piper_recorded_xyzw_v2
frame: VERIFIED_COMMON_FRAME
# gripper_source / gripper_closed / gripper_open / calibration_provenance 同 v1，必须实测
common_from_base: VERIFIED_4_BY_4_MATRIX
candidate_from_tcp: VERIFIED_LEFT_AND_RIGHT_4_BY_4_MATRICES
```

关系是 `T_common_tcp = T_common_base @ T_base_candidate @ T_candidate_tcp[arm]`，`candidate` 是 v1 计算出的候选 TCP。两个占位符必须分别替换为 4×4 数字矩阵及左右 2 个 4×4 数字矩阵，矩阵的方向不能颠倒。

FK 来源使用如下完整字段；`tcp_from_link` 是左右各一组，`fixed_joints` 必须显式声明，所有占位符都要替换并独立验证：

```yaml
type: piper_fk_urdf_v1
frame: VERIFIED_COMMON_FRAME
gripper_source: VERIFIED_MASTER_OR_OBSERVED
gripper_closed: [VERIFIED_LEFT_CLOSED, VERIFIED_RIGHT_CLOSED]
gripper_open: [VERIFIED_LEFT_OPEN, VERIFIED_RIGHT_OPEN]
calibration_provenance: VERIFIED_CALIBRATION_VERSION
urdf_path: ABSOLUTE_URDF_PATH
urdf_sha256: EXACT_URDF_SHA256
common_from_base: VERIFIED_4_BY_4_MATRIX
tcp_from_link: VERIFIED_LEFT_AND_RIGHT_4_BY_4_MATRICES
fixed_joints: VERIFIED_FIXED_JOINT_MAPPING
```

URDF 路径都在 `/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814/` 下：

| source / family / setting | URDF 相对路径 | URDF SHA256 | fixed_joints |
|---|---|---|---|
| `horizon_giga_piper` / `agilex` / `horizon_piper_435_low_shanghai` | `agilex/piper/piper_description_dualarm.pruned.urdf` | `a51af052dc34de4b0630207f2df6d67444e2e9f2a75719bff1b40b7b3fc4c7a2` | `{}` |
| `table30v2_aloha` / `table30v2` / `aloha` | `table30v2/aloha/piper_description_dualarm.pruned.urdf` | `a51af052dc34de4b0630207f2df6d67444e2e9f2a75719bff1b40b7b3fc4c7a2` | `{}` |
| `interna1_agile_split_aloha` / `interna1` / `interna1_agile_split_aloha` | `interna1/agile_split_aloha/split_aloha_mid_360_with_piper.sanitized.pruned.urdf` | `a1b55c862a7b180f9ef03ad58b0f96a8d094a77f9b1adc95808e8c3947f365ec` | `{lifting_joint: 实测值}` |
| `robotwin2_0_piper` / `robotwin` / `piper` | `robotwin/piper/robotwin2_dual_arm_piper.pruned.urdf` | `feed1958561bb1b40b851c45962d5a590114c7c63a78727ae56a1a4c555ab65e` | `{}` |

FK 采用 `T_common_tcp = T_common_base @ T_base_link @ T_link_tcp[arm]`，来源、family、setting、URDF 哈希、关节名及顺序必须全部匹配。使用者还要自己确认实测 URDF 与工具安装、夹爪端点、坐标参考系和时间；HWM URDF 相同不证明 Table30 与 AgileX 的物理安装相同。需要 `pytorch_kinematics==0.7.6` 和 SciPy，可安装可选依赖 `juice[piper-eef]`。RoboTwin 的 clean 门禁检查解析后包目录名 `aloha_piper_27tasks_clean_200`；这不是对包内容身份的验收，仍需固定 clean manifest。

Giga 的 `options.identity_policy: pack_uuid` 仅对新 catalog 生效，以 `(resolved_pack, raw_uuid)` 识别 episode；raw UUID 仍用于读取 LMDB，对外 ID 为 pack 路径哈希加原 UUID。该选项改变 catalog 签名，不复用旧 catalog，也不解决跨路径内容重复。实验性训练 manifest 筛选已接入 catalog；具体差集、session 级划分和 clean manifest 仍需生成并验收。

