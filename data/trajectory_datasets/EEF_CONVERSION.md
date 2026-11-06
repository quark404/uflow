# 轨迹 action → EEF：来源转换方案与独立验收

日期：2026-11-05。**仅准备方案与独立 CPU 小测试，未改训练、数据集、归一化表、验证集或正在运行的 prefetch 对照。**

## 结论

HWM 有正向运动学（FK）、末端位姿转换、RoboCasa 控制命令解码和人手几何实现，但**没有可以不区分来源、直接把所有 action 转成同一种 7D 控制命令的通用函数**。

- 单臂可以输出 `[x,y,z,rx,ry,rz,gripper]`；双臂必须保留左右臂，建议 `[left_7D,right_7D]`，共 14D。
- 关节观测做 FK 得到的是**实际到达的末端位姿目标**，不是未记录的末端控制命令。ABC 当前是观测关节目标＋master 夹爪，两者也不能统称为观测状态。
- EEF 不能无损代替关节动作：冗余臂的关节姿态、头部、腰部、升降和底盘信息可能丢失。执行端还需要本体控制器/IK，并明确如何处理这些额外自由度。
- 建议第一版采用 **绝对 TCP 位姿＋旋转向量 rotvec（弧度）＋绝对开合度**。这是待确认的新契约，不是当前训练设置。内部保留旋转矩阵/四元数；不要把 RPY、rotvec、6D rotation 当成同一种旋转编码。
- rotvec仍有π附近的表示跳变；验收旋转应比较矩阵或旋转测地误差，不把三个角分量的普通差值当作真实姿态误差。

目前 4 卡 prefetch 对照的轨迹来源是 **ABC-130K**，VQA 是五来源混合；不是下表所有轨迹同时训练。

## HWM 已有实现及复用边界

以下路径相对于 `/home/users/yaoting.huang-labs/hwm-main/`：

| 实现 | 能复用什么 | 不能据此假定什么 |
|---|---|---|
| `starVLA/dataloader/common/kinematics.py` → `MultiArmKinematics` | URDF FK；按 preset 关节顺序散射；指定位姿 link/TCP；可应用 `embodiedment_mat` | 默认返回每个 link 的状态，不是直接返回单臂 7D action |
| `starVLA/config/holobrain_data_configs/config_*_dataset.py` | 本体、URDF、关节顺序、TCP/finger link、固定工具变换及部分坐标配置 | 同为 14D、同属一个数据族就能共用本体 |
| `starVLA/utils/rotation_convert.py` | RPY 位姿与相邻局部 SE(3) 增量的往返 | 不是关节 FK；不处理夹爪；不是固定锚点未来目标转换 |
| `starVLA/dataloader/holobrain_dataset/robocasa/utils.py` | OSC 命令与绝对 EEF pose 往返 | 其尺度与旋转组合不能直接套给其他数据集 |
| `starVLA/dataloader/holobrain_dataset/libero/libero_lmdb_dataset.py`、`libero/utils.py` | HoloBrain 包的 rotvec→wxyz；观测姿态含固定工具旋转修正 | 原始 LIBERO 环境命令与这个包具有相同 absolute/delta 语义 |
| `examples/simBenchmarks/LIBERO/train_files/libero_eef10_codec.py` | 明确名为 `libero_native_delta_eef10` 的原生 delta 命令 codec；3D rotvec↔6D rotation；夹爪符号反转 | 10D codec 是用户要求的 7D；能直接用于所有 HoloBrain LIBERO 包 |
| `starVLA/dataloader/holobrain_dataset/horizon_ego/transforms.py` → `EgoHandPoseTransform` | 双手掌坐标 `palm_anatomy_v2`；拇指/食指中点 TCP；指尖距离 openness；独立有效 mask | 人手 openness 等于机械夹爪控制，或可以无条件做机器人动作监督 |

`docs/guides/action-representation.md` 主要说明关节绝对/相对动作及归一化，不是全集 EEF 转换说明。其 Piper `action_mode: rel` 为所有未来关节减同一个观测锚点，夹爪保持绝对，**不是**相邻步 `delta`。

## 各原生轨迹族怎么转

原生字段依据 JUICE `juice/data/trajectories/hwm.py`、`abc130k.py`；本体候选依据当前 HWM preset。旧 `trajectory_sources.json` 引用另一份 HWM 提交，正式接入前必须核对版本。表内均为准备方案，**不是全集转换通过清单**。

| 轨迹族/本体 | 当前原生动作 | EEF 转换路线 | 必须保留或核验 |
|---|---|---|---|
| **ABC-130K / YAM 双臂** | 左6关节＋master夹爪，右6关节＋master夹爪 | `config_abc130k_dataset.py` 的 YAM FK，取 `left_link_6_tcp/right_link_6_tcp`；每臂 xyz＋rotvec＋原夹爪映射，输出14D | HWM joint id 为 `0..5`、`8..13`；不能用 Piper URDF。夹爪是目标步 master intent。当前配置 base/world 设 identity，仍需核包版本 |
| **AgileX、Challenge、Horizon / Piper 系列** | 通常14D，观测关节＋可用master夹爪 | `config_agilex_dataset.py`，分别选 `piper_old/piper/piper_x` 及集合 setting；末端 link＋preset工具变换或TCP | Piper-X与旧Piper区分；来源内 master/observed 夹爪混合不能静默改语义；校准按集合选择 |
| **RoboTwin1 / ALOHA** | 双臂14D观测目标 | `config_robotwin_dataset.py` 对应ALOHA配置FK，输出14D | v1夹爪物理范围与v2不同，不共用映射 |
| **RoboTwin2 / ALOHA、Piper、UR5-WSG、ARX-X5A、Panda等** | 双臂14D或16D | 逐机器人 setting 选 `config_robotwin_dataset.py`；6/7关节臂分别映射，最终均可取每臂7D | Panda是7关节，不能按6关节切；TCP及左右安装位姿不同。新增来源库存见 `ROBOTWIN2.md` |
| **AgiBot / G1-120s** | 20D，左右7关节＋夹爪＋头部/身体 | `config_agibot_dataset.py`；HWM排除头部后，身体 pitch/lift仍参与FK；取两臂 `Link7_l_tcp/Link7_r_tcp` | JUICE raw20D需要按HWM选择/重排到实际FK输入，不能直接传20D；身体参与末端位置，底座参考需声明；编码器大值表示closed，HWM夹爪表用负scale翻转 |
| **DROID / Panda** | 7关节＋观测夹爪，共8D | `config_droid_dataset.py` Panda FK，取preset工具位姿，输出7D | `skip_action` 在原步保留为无效，不能压缩时间轴；观测夹爪不等于master控制 |
| **InternData-A1 / Lift2、Split ALOHA、Genie1** | 当前原生reader为14D | `config_interna1_dataset.py` 对应本体FK；输出双臂14D | 不按 `intern_piper` 名称猜本体；真实关节顺序、升降状态/固定高度、工具坐标必须核验；LeRobot版本另审 |
| **Table30v2 / UR5、ARX5、DOS-W1等** | 单臂7D或双臂14D | `config_table30v2_dataset.py` 逐setting的FK与工具link；单双臂分别输出7D/14D | 不同本体关节顺序/夹爪单位不能共用；身体/安装偏移按preset处理 |
| **BEHAVIOR / R1-Pro** | 20D观测关节＋3D mobile轨迹，共23D；保留原robot_action | `config_behavior_dataset.py` torso＋左右臂FK；如输出world pose，再复合时间对应底盘位姿 | torso不能先丢再做FK；底盘保留独立通道或明确base-relative监督。仅14D EEF不能完整替代23D动作 |
| **RH20T / Flexiv、UR5、Franka、Kuka** | 来源特定7D/8D | `config_rh20t_dataset.py` 对应robot/cfg的FK，取指定TCP；输出7D | 夹爪类型/单位、关节数量、相机时间偏移及校准按来源；缺失夹爪应独立mask，不造零标签 |
| **LIBERO / HoloBrain包** | 当前reader保留7D原生EE命令 | 已是EEF形状，核rotvec/absolute契约后重排及夹爪映射即可，无需FK；观测pose可用于校验 | JUICE README目前称绝对EE命令，但源码直接取 `action` 不足以证明所有包都绝对；包生成/版本须确认。HWM观测姿态有固定工具旋转，命令不能盲目再旋转 |
| **LIBERO / native delta EEF10配方** | 环境xyz＋axis-angle增量＋夹爪 | 保持native delta命令；若要求绝对位姿，另按该控制器的缩放、平移参考系及旋转组合从观测解码 | 与上一行独立契约；EEF10只是编码，不会做pose组合/控制器缩放 |
| **RoboCasa / OSC** | 6D OSC＋夹爪；观测 `ee_state` 留存 | HWM `osc_action_to_ee_pose`：`p_target=p_current+0.05*u_xyz`，`R_target=R_current @ Exp(0.5*u_rot)`；转rotvec；gripper按master映射 | 位置增量在当前pose参考系，旋转右乘；wxyz四元数。必须用发命令时的观测，不是到达后观测；mobile/control mode及base状态不能凭单臂7D恢复 |
| **EgoDex / 人手** | 命名关键点XYZ＋完整transforms/confidence | 从名称选择腕、拇指/食指尖及MCP，复用 `EgoHandPoseTransform`；双手pose＋指尖距离 | 这是human-hand EEF辅助表示，不是robot action；先按HWM source adapter完成landmark/锚点相机映射，保留geometry/confidence/开合独立mask |

其他 LeRobot/OXE/RoboMIND/人类视频入口见 `HWM_DATASETS.md`。这些不是当前原生12类reader的已验收全集：须逐子集核 `features`、控制器、机器人、单位、绝对/增量、时间戳及夹爪定义，**不能凭目录标签自动套转换**。同一轨迹的LMDB/LeRobot副本不能重复计为新数据。

## ABC 首个落地方案

1. 保留当前数据与评测，另建离线版本化 EEF sidecar，不覆盖现有 LMDB/catalog。
2. 只读原始物理关节；归一化动作须先按旧表反归一化、去padding。读取同目标步的master夹爪。
3. 从匹配的 YAM URDF/preset散射左右关节，做批量 CPU FK；取两个TCP矩阵，不把手腕link当TCP。
4. 位置采用明确base/world参考系，单位米；矩阵转rotvec，弧度；夹爪先保留原值和语义，核验开合方向/范围后输出统一openness。
5. 若某臂所依赖关节、身体状态或校准无效，该臂位姿整体无效；夹爪独立mask。保留UUID、目标步、原关节、语言/图像对齐与左右臂身份。
6. 小规模验收后再全量转换；新增EEF归一化统计只用固定train split，validation/test复用。标记URDF/codec/stats哈希，不能用旧关节checkpoint直接resume。

**当前障碍**：本次静态核查9个preset文件里的24条不同URDF字面量路径，在当前 `hwm-main` checkout 相对路径下均不存在。此结论不是全磁盘搜索；动态fallback、其他挂载或其他repo的资产尚未验收。需要先拿到匹配YAM资产和校准，不能随便下载类似机械臂模型替代。

EEF缓存准备可以以后单独并行化；**不要把每个batch FK加到当前4卡训练热路径，也不要在这轮prefetch测试中换数据表示**。

## 独立 CPU 测试结果

工具 `probe_hwm_eef.py` 正常导入实际 HWM 模块；不执行其脚本main，不改源码，不用mock替代FK。使用现有依赖齐全的HWM镜像，无GPU、无网络，限制2CPU/4GiB；未修改JUICE训练镜像。

完整证据：`.output/eef_probe_20261105/final.json`，包含源码SHA256和URDF路径检查。首轮输出另保留为 `result.json`。

| 小测试 | 结果 | 能证明的范围 |
|---|---|---|
| 32个随机位姿，普通姿态 absolute↔local delta | 位置最大绝对误差 `1.72e-15`，旋转矩阵误差 `2.00e-15` | HWM普通姿态数学往返可用，不等于各控制器语义一致 |
| RPY万向节锁，roll=0.3、pitch=+π/2、yaw=0.7 | **失败：旋转矩阵重建误差 `0.7788`** | `batched_R_to_rpy`正pitch奇异分支存在问题，不直接用于全集codec |
| 同参数pitch=-π/2 | 矩阵误差 `1.11e-16` | 此负pitch样例通过，不证明所有奇异情况 |
| RoboCasa 32组小范围OSC→pose→OSC | 最大误差 `9.99e-16` | 实际HWM helper的编码/解码自洽；还需真实数据/模拟器核验尺度和参考系 |
| LIBERO native delta 7D↔EEF10 | 最大误差 `2.98e-8` | 小范围输入codec可往返，不代表HoloBrain原生包契约 |
| 实际 `MultiArmKinematics`＋临时合成URDF | TCP平移、旋转、夹爪携带、外部坐标变换通过 | FK基础路径能运行；**没有真实YAM/Piper资产或episode验收** |
| 实际人手geometry＋合成双手关键点 | TCP中点、0.04m开合距离、旋转行列式、退化几何mask通过 | 人手geometry可运行；未验收真实EgoDex命名/相机映射和机器人retargeting |

已定位的RPY问题不在本次修改范围：HWM仓库保持只读；推荐新7D用rotvec避免依赖该RPY分支，同时不能声称已经修复。

复现完整小测试（仅在有该本地镜像的机器上；输出到独立文件，不指向训练目录）：

```bash
docker run --rm --network none --cpus 2 --memory 4g \
  --read-only --tmpfs /tmp:rw,size=128m \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e MPLCONFIGDIR=/tmp/matplotlib -e PYTHONDONTWRITEBYTECODE=1 \
  -v /home/users/yaoting.huang-labs/hwm-main:/hwm:ro \
  -v /home/users/yaoting.huang-labs/JUICE-Code/data/trajectory_datasets/probe_hwm_eef.py:/probe.py:ro \
  --entrypoint python \
  docker.hobot.cc/auto/robot_lab/yuhan.guo-labs/hwm:sam3-pixel-aligned-20260914 \
  /probe.py --hwm-root /hwm
```

测试脚本退出0表示普通路径断言通过、审计完成；奇异分支问题会记录在JSON的 `warnings`，**不表示所有检查通过**。还未做真实本体FK误差、完整数据转换、模拟器回放或新动作训练。
