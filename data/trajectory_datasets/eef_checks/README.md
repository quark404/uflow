# 单臂 EEF 3+3+1：真实路径检查与转换验证

日期：2026-11-05。当前仓库是 `/home/users/yaoting.huang-labs/hwm-main`；旧 inventory 中的 `/home/users/yaoting.huang-labs/hwm` 已不存在。本次直接读取当前 HWM `starVLA/config/dataset_specs.py`，将 `HOLOBRAIN_DATA_BASE` 显式设为 `/horizon-bucket/robot_lab2/datasets/all_data`，没有沿用旧路径表作为检查输入。

## 先看结论

**检查了 19 个来源配置、38 条真实轨迹，每条取首 32 个样本。16 条生成了 7D sidecar，共 512 行；文件校验通过。** 这不是全量转换，也不是模型训练或机器人回放验收。

| 来源 | 真实检查 | 7D 实验 | 当前判断 |
|---|---:|---:|---|
| LIBERO goal/object/spatial/10 | 8 条 / 256 行 | 8 条通过 | 已有 xyz+rotvec+gripper；按 HWM 映射夹爪。包的 absolute/delta 生成契约仍需核实，不能把所有 LIBERO 混为同一种控制 |
| RoboCasa pretrain/pretrain_mg/target | 6 条 / 192 行 | 6 条通过 | 优先候选；复用实际 HWM OSC helper，从同一命令步观测构造目标位姿。仅覆盖 mobile=false、base motion=0、固定 control_mode=-1 的样本 |
| DROID | 2 条 / 64 行 | 2 条通过 | 本次转换的是观测 Cartesian pose，不是 action command；无需先对关节做 FK。Euler xyz、TCP、坐标系要和当前包 exporter 一致 |
| Table30 UR5/ARX5 | 4 条 / 128 行 | 暂不转换 | 有单臂 xyz+四元数和夹爪宽度；四元数顺序/TCP、ARX5 夹爪物理范围待确认 |
| RH20T 七个 cfg | 14 条 / 448 行 | 暂不转换 | 有单臂七维 Cartesian 数据，但它是 xyz+四元数，不是用户要求的 xyz+三个旋转参数+夹爪；顺序、TCP和夹爪映射待确认，且发现异常四元数 |
| Table30 ALOHA/DOS-W1 | 4 条 / 128 行 | 不作为完整单臂数据 | 实际 Cartesian 和关节数组均为 14D；不能丢掉一只手后宣称无损转换 |

ABC/YAM、AgileX/Piper 双臂、RoboTwin 双臂、InternData 双臂及 AgiBot/BEHAVIOR 的完整任务也不能直接压成单臂 7D。允许拆臂时须保留 arm_id、另臂条件及身体/底盘状态，否则改变任务语义。本次没有重新抽查这些非单臂候选；原方案见 `../EEF_CONVERSION.md`。

## HWM 实际路径

以下是**本次真正打开 index/meta 的物理路径**，不是仅检查文件夹名称。完整配置路径、各来源过滤条件、symlink 解析、UUID、字段键名和存储 shape 均在 `20261105_real_v2/results.json`。每来源本轮成功取样于一个 pack；其余配置路径未逐包打开。

| 来源 | 解析后的实际 pack |
|---|---|
| DROID | `/horizon-bucket/robot_lab/users/xuewu.lin/droid_raw_1.0.1_lmdb_1215_filter_static_0.01/AUTOLab/success` |
| LIBERO goal | `/horizon-bucket/robot_lab/users/shijie.wu/LIBERO-datasets/lmdb_abs/libero_goal_abs` |
| LIBERO object | `/horizon-bucket/robot_lab/users/shijie.wu/LIBERO-datasets/lmdb_abs/libero_object_abs` |
| LIBERO spatial | `/horizon-bucket/robot_lab/users/shijie.wu/LIBERO-datasets/lmdb_abs/libero_spatial_abs` |
| LIBERO 10 | `/horizon-bucket/robot_lab/users/shijie.wu/LIBERO-datasets/lmdb_abs/libero_10_abs` |
| Table30 UR5 | `/horizon-bucket/robot_lab/users/xuewu.lin/table30v2/lmdb/ur5/arrange_fruits` |
| Table30 ARX5 | `/horizon-bucket/robot_lab/users/xuewu.lin/table30v2/lmdb/arx5/arrange_flowers` |
| Table30 ALOHA | `/horizon-bucket/robot_lab/users/xuewu.lin/table30v2/lmdb/aloha/lint_roller_remove_dirt` |
| Table30 DOS-W1 | `/horizon-bucket/robot_lab/users/xuewu.lin/table30v2/lmdb/dos_w1/fold_the_clothes` |
| RH20T Flexiv / Flexiv v2 | `/horizon-bucket/robot_lab2/users/shujie.luo/data/rh20t_2/RH20T_cfg1/shard_000`、`/horizon-bucket/robot_lab2/users/shujie.luo/data/rh20t_2/RH20T_cfg2/shard_000` |
| RH20T UR5 / UR5 v2 | `/horizon-bucket/robot_lab2/users/shujie.luo/data/rh20t_2/RH20T_cfg3/shard_000`、`/horizon-bucket/robot_lab2/users/shujie.luo/data/rh20t_2/RH20T_cfg4/shard_000` |
| RH20T Franka | `/horizon-bucket/robot_lab2/users/shujie.luo/data/rh20t_2/RH20T_cfg5/shard_000` |
| RH20T Kuka / Kuka v2 | `/horizon-bucket/robot_lab2/users/shujie.luo/data/rh20t_2/RH20T_cfg6/shard_000`、`/horizon-bucket/robot_lab2/users/shujie.luo/data/rh20t_2/RH20T_cfg7/shard_000` |
| RoboCasa pretrain / pretrain_mg | `/horizon-bucket/robot_lab/users/xuewu.lin/robocasa/v1.0/lmdb/pretrain/atomic/AdjustToasterOvenTemperature`；同 pack 按 if_mimicgen 分别选不同 UUID，不把两个来源的路径重复计为两份数据 |
| RoboCasa target | `/horizon-bucket/robot_lab/users/xuewu.lin/robocasa/v1.0/lmdb/target/atomic/CloseBlenderLid` |

HWM 默认 `DATA_BASE` 是 `./data`；上述 bucket 是本机显式选择，并非 HWM 对所有机器的默认路径。

## 7D 实验契约

输出顺序为 `[x, y, z, rotvec_x, rotvec_y, rotvec_z, openness]`。旋转向量用弧度，位置不做归一化、不改变来源参考系。**本次仅保留原位姿来源的尺度，不能靠数值有限就证明不同来源的位置单位、TCP 和坐标系已经统一。** 开合度为 `[0,1]`，越大越开；缺失或越界不伪造有效值。

- LIBERO：读取 `action`，按实际 HWM reader 的 rotvec 解释旋转，`openness=(1-native_gripper)/2`；未把不同 absolute/delta 包混为一种动作。
- RoboCasa：读取同一步 `observation/ee_state`（wxyz）和 `action/osc_action`；实际 helper 使用 `p_target=p_current+0.05*u_xyz`、`R_target=R_current @ Exp(0.5*u_rot)`；夹爪同上。**目标不是下一步实际到达的位置**。
- DROID：读取 `observation/robot_state/cartesian_position`，以 Euler xyz 构造矩阵后转 rotvec，`openness=1-observed_gripper`；保存 `skip_action` 原时间位置。这里是实现假设下的表示验证，不是已证明当前 exporter 的 TCP/旋转约定正确。HWM DROID 源码的 `xyzrpy_to_matrix` 及原 DROID `droid/misc/transformations.py` 使用 Euler xyz，但相机外参与包的观测语义仍不能混同。
- Table30/RH20T：暂不输出猜测的 sidecar。四元数单位范数无法区分 wxyz/xyzw，两种错误约定也都可能数学往返，所以不能用 roundtrip 通过冒充物理正确。

LIBERO/RoboCasa 命令在 source step t 发出，保存到 destination t+1，首行 mask=false；最后一条无后继目标观测的命令不进入对齐目标，但仍保存在 `native_eef`。DROID 观测目标保持原 t，skip_action 不压缩时间轴。sidecar 包含 `eef/valid/native_eef/native_valid/source_step/destination_step`；UUID 和 pack 存于 JSON。

位姿无效时整组 xyz/rotation mask=false；夹爪独立 mask。旋转验收比较矩阵，不比较 rotvec 三个分量，避免 π 分支误判。冗余关节姿态、接触状态和控制器细节不会由 7D 自动恢复。

## 实际验证证据

| 检查 | 实际结果 |
|---|---|
| 当前 HWM 路径、index/meta、来源过滤、真实数值字段 | 19 来源 / 38 轨迹；本轮读取错误 0；不代表 19 来源全部转换可用 |
| LIBERO 八条的旋转矩阵重建 | 最大绝对误差不超过 `8.89e-16` |
| RoboCasa 六条 OSC→7D→原 OSC | 最大误差 `2.07e-15`；位置 scale 检查不超过 `5.56e-17` |
| DROID 两条旋转矩阵重建 | 最大误差 `6.39e-16`；每条前 32 帧有 5 帧 skip，均在原位置屏蔽，保留 27 个有效观测 |
| 本地 16 个 NPZ 文件独立验收 | 512 行；SHA256、7D shape、有限输出、夹爪范围、mask、原时间对齐全部通过 |
| 单元测试 | 7 项：零/π旋转、独立有效 mask、skip 不压缩、输入维度、越界夹爪、命令/夹爪对齐、不能从单位范数猜四元数顺序、sidecar 篡改检测（部分合并为同一 test） |

**发现的数据质量问题：RH20T Kuka cfg6 第二条样本** `RH20T_cfg6/task_0001_user_0014_scene_0002_cfg_0006`，七维 Cartesian 尾四维的范数偏离 1 最大约 **0.35294**。当前还没有证明这些尾四维的完整编码契约，因此记录为“若作为四元数则异常”，不是直接认定某个转换正确。没有静默归一化或覆盖数据；需要查 exporter/插值/无效帧策略，随后按 mask 验收。

`synthetic_20261105.json` 重跑了实际 HWM FK/helper 的独立 CPU 测试，仍发现 HWM RPY 正 pitch=π/2 分支矩阵重建误差约 `0.7788`。合成 URDF 的 FK 能运行，不代表真实 Panda/YAM 等本体已验证；匹配的真实 URDF/TCP 资产未验收。本方案不依赖该 RPY 反解分支，也没有修改 HWM。

`20261105_real_v1/` 是保留的第一轮诊断记录：探针误要求 control_mode=0，拒绝了实际 -1 的 RoboCasa 样本。它不能用于判断 RoboCasa 数据不可用。修正后单独跑 `20261105_real_v2/`；没有覆盖第一轮证据。

## 文件与复现

- `../eef_single_arm.py`：从当前 HWM catalog 解析路径，限额读取真实数字字段、转换和输出 sidecar。
- `../verify_eef_sidecars.py`：无需打开源数据的独立输出验收；请不要使用 `python -O`，验收依赖断言。
- `20261105_real_v2/results.json`：每源配置路径、实际 pack、UUID、字段、误差和输入/输出哈希。
- `20261105_real_v2/sidecar_verification.json`：独立文件验收结果。
- `20261105_real_v2/*.npz`：16 个单臂小样本输出；不是可直接混入生产训练的新全集。
- `unit_tests_20261105.log`、`synthetic_20261105.json`：测试证据。

从 JUICE-Code 根目录使用已安装 lmdb/scipy/torch 的环境运行：

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m data.trajectory_datasets.eef_single_arm \
  --hwm-root /home/users/yaoting.huang-labs/hwm-main \
  --data-base /horizon-bucket/robot_lab2/datasets/all_data \
  --output data/trajectory_datasets/eef_checks/NEW_RUN

python -m data.trajectory_datasets.verify_eef_sidecars \
  data/trajectory_datasets/eef_checks/NEW_RUN
python -m unittest tests.test_single_arm_eef
```

输出目录必须是新的，脚本拒绝覆盖。实际实验使用现有 HWM 镜像 `docker.hobot.cc/auto/robot_lab/yuhan.guo-labs/hwm:sam3-pixel-aligned-20260914`，无 GPU、无网络、1 CPU/4GiB；HWM、JUICE 和 bucket 均只读挂载，仅结果目录可写，且以宿主 uid/gid 运行。JUICE 当前训练镜像不一定有 scipy，未给它安装任何依赖。

## 边界与下一步

本次采用确定性首部采样：最多两个 pack、每 pack 128 个 index record、每来源最多两个实际 episode 尝试；读取首时间分片、按单字段现有 32MiB 限制解码，再保留前 32 帧。没有全量扫描动作、图片解码、模型训练、held-out 精度评估、模拟器回放或真实机器人执行。确定性首部可能遗漏长尾问题，512 行也不代表全量合格率。

优先做 RoboCasa 固定控制模式的更大规模抽样和模拟器验收；LIBERO 核 abs 包生成/执行契约；DROID 核实际包 Euler/TCP/坐标系后区分观测目标与真正 action target；Table30/RH20T 先拿 exporter 或校准解释四元数顺序与夹爪，再补转换。不要直接用旧关节 checkpoint resume 新 EEF 数据，新归一化统计只使用固定 train split。

prefetch 测试保持原冻结训练配置与数据表示，没有切换为 EEF；本探针不停止训练。只读采样仍会产生少量共享存储 I/O，不能宣称对同机性能测量绝对零影响。
