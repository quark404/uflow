# 轨迹动作范围与 HWM 归一化审计

日期：**2026-10-28**。结论：**参考 HWM 的“按来源、按字段处理”，不采用“所有非夹爪维度统一裁剪到 ±π”。** 原始物理值、有效性检查和模型归一化是三个不同概念。本次只做 CPU 抽查，不改训练配方，不执行 GPU 训练，也不把抽样极值当作全集上下界。

## 1. 检查范围与复现

- 覆盖 `trajectory_sources.json` 中 **41项配置、12类reader**，按配置累计 **244条轨迹抽查记录、14,766个观测步**。不做跨配置内容去重，不能把此数作为独立数据规模。
- 固定种子 `20261028`：每来源随机打乱包，最多取3个有可读记录的包，目标6条episode；每条随机选两个32步块，不读图片。单包来源从同一包选6条。RoboCasa MimicGen在有限候选包预算内取到4条，其他40项各6条。
- ABC排除显式val；EgoDex排除test。RoboCasa保留 `if_mobile/if_mimicgen` 区分。其他来源沿用现有目录分组，尚未据此建立新的训练/验证划分。
- 另查 RoboTwin LeRobot overlay、AgiBot历史目录，各6条；EgoSuite没有确认的实际根目录，未抽查。补充来源不加入上面的41项规模。
- 每维记录有限值数、min/max、1%/50%/99%分位数、超出±π/±3.14/±1的次数。完整报告在JFS，入口为 `../processing_info.json` 的 `trajectory_inventory.action_normalization_report`；包含UUID、窗口、包路径、配置哈希、HWM提交和各阶段报告出处。
- 只复现与标量范围有关的字段替换、裁剪/掩码、所选缩放表；**不是完整HWM DataLoader/模型验收**。未执行FK、图像处理、训练噪声、运动起点跳转、时间插值及完整人体几何有效性流程。

检查程序：`audit_hwm_actions.py`。只读打开LMDB；NumPy数组使用受限反序列化，InternData中的Torch张量通过受限全局名单及 `weights_only=True`、CPU映射读取，不使用任意 `pickle.load`。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  python -m data.trajectory_datasets.audit_hwm_actions \
  --hwm ../hwm --include-additional \
  --output outputs/data-check/hwm-action-audit.json
```

本机 `outputs` 已链接至JFS。默认检查全部41项，`--sources abc130k droid` 可限制来源；同一程序、配置和种子可用 `--resume` 复用成功项。源目录清单变化可能改变随机选择，因此报告记录了实际UUID和时间窗口。

本次合并报告保留原始阶段记录：主报告中EgoDex的字段名检查失败，后续报告补齐原始关键点抽查并保留兼容警告；AgiBot历史目录在核对 `任务/shard_*` 层级后补查。不是修改原始数据来消除失败。

## 2. HWM 并没有一个统一的 ±π 规则

| 来源 | 归一化之前的标量处理 | 注意事项 |
|---|---|---|
| RoboTwin | `robotwin.SimpleStateSampling` 不裁剪关节到±π | 不应给Franka额外套ABC的限制 |
| ABC / AgileX / InternData / Table30v2 / RH20T | 共用采样器默认 `limitation=3.14`，对原始观测生成有效掩码并裁剪 | 是截断，不是线性压缩；ABC/AgileX/InternData随后替换master夹爪 |
| DROID | 同一采样器显式改为 `limitation=2*3.14=6.28` | 还涉及skip_action、预测步数变化和上采样；本次不复现完整时间处理 |
| AgiBot | 非夹爪维度±3.14，夹爪单独±1000 | 原始20维包含头部和升降量；HWM随后去掉头部两维，不能把剩余全部维度都叫关节角 |
| BEHAVIOR | 专用采样器不统一裁剪±π；torso第3维置0，动作夹爪-1/+1映射0/0.1 | 另有移动底盘轨迹，不是纯机械臂关节角向量 |
| LIBERO / RoboCasa | 使用末端位姿/控制与夹爪，而不是把所有动作维度当关节角 | XYZ、旋转向量/四元数、夹爪必须分开解释 |
| EgoDex | 人手关键点/变换矩阵，后续构造手部位姿与指尖间距 | 当前配置对手部开合采用z-score；不是机器人关节角 |

核对实现位于HWM的 `starVLA/config/holobrain_data_configs/config_*_dataset.py` 及对应reader；关键入口为 `horizon_manipulation/lmdb_transforms.py:313`、`robotwin/lmdb_transforms.py:193`、`agibot/transforms.py:196`、`behavior/transforms.py:121`。DROID的6.28覆盖在 `config_droid_dataset.py:117`。

## 3. 逐来源抽样结果

下表“原始范围”是**抽到的目标标量中关节角通道**的合并范围，不包含夹爪、已识别的升降量/固定torso通道；“缩放后”是按HWM有效性规则保留的目标关节通道、应用所选表后的**无量纲数值**，不是弧度。每个维度的完整结果在JSON中。所有极值仅属于此次抽样。

| 配置来源 | episode记录 | 原始关节角范围（rad） | 超±π标量数 | HWM缩放后关节通道范围 |
|---|---:|---|---:|---|
| `robotwin1_0` | 6 | [-1.495, 2.449] | 0 | [-0.978, 0.799] |
| `robotwin2_0` | 6 | [-1.642, 2.385] | 0 | [-0.951, 0.769] |
| `robotwin2_0_ur5_wsg` | 6 | [-2.315, 2.136] | 0 | [-0.983, 0.712] |
| `robotwin2_0_arx_x5a` | 6 | [-3.053, 2.528] | 0 | [-1.019, 0.853] |
| `robotwin2_0_franka_panda` | 6 | [-2.839, 3.268] | 21 | [-0.982, 1.244] |
| `robotwin2_0_piper` | 6 | [-2.803, 2.569] | 0 | [-1.000, 1.000] |
| `abc130k` | 6 | [-1.355, 2.451] | 0 | [-2.841, 2.855] |
| `challenge` | 6 | [-2.313, 2.523] | 0 | [-0.988, 0.999] |
| `challenge_finetune` | 6 | [-1.689, 2.199] | 0 | [-0.973, 0.980] |
| `challenge_self_collect` | 6 | [-2.058, 2.289] | 0 | [-0.975, 0.985] |
| `horizon_grasp_anything` | 6 | [-2.528, 2.546] | 0 | [-0.661, 0.927] |
| `horizon_beijing` | 6 | [-2.158, 2.497] | 0 | [-0.954, 0.963] |
| `horizon_beijing_piper_x` | 6 | [-1.455, 1.966] | 0 | [-0.599, 0.659] |
| `horizon_shanghai` | 6 | [-2.320, 2.507] | 0 | [-0.969, 0.971] |
| `horizon_shanghai_fold_clothes` | 6 | [-2.560, 2.666] | 0 | [-0.681, 0.925] |
| `agilex` | 6 | [-2.127, 2.317] | 0 | [-0.975, 0.981] |
| `agibot` | 6 | [-1.912, 2.237] | 0 | [-4.986, 5.154] |
| `droid` | 6 | [-2.760, 4.228] | 30 | [-0.888, 0.973] |
| `egodex` | 6 | 非机器人关节动作 | — | 旧报告字段定位有误，见下方更正 |
| `interna1_arx_lift2` | 6 | [-1.258, 2.863] | 0 | [-0.999, 0.998] |
| `interna1_agile_split_aloha` | 6 | [-1.936, 2.483] | 0 | [-0.966, 0.966] |
| `libero_goal` | 6 | 末端位姿/夹爪动作 | — | 不以关节角口径统计 |
| `libero_object` | 6 | 末端位姿/夹爪动作 | — | 不以关节角口径统计 |
| `libero_spatial` | 6 | 末端位姿/夹爪动作 | — | 不以关节角口径统计 |
| `libero_10` | 6 | 末端位姿/夹爪动作 | — | 不以关节角口径统计 |
| `table30v2_ur5` | 6 | [-2.146, 1.571] | 0 | [-0.735, 0.732] |
| `table30v2_arx5` | 6 | [-1.121, 2.179] | 0 | [-0.701, 0.864] |
| `table30v2_aloha` | 6 | [-1.793, 2.438] | 0 | [-1.000, 1.000] |
| `table30v2_dos_w1` | 6 | [-2.121, 2.088] | 0 | [-0.951, 0.898] |
| `behavior_manipulation` | 6 | [-2.530, 1.658] | 0 | [-1.099, 1.038] |
| `behavior_navigation` | 6 | [-1.631, 1.455] | 0 | [-1.007, 1.002] |
| `rh20t_flexiv` | 6 | [-1.608, 2.459] | 0 | [-0.578, 0.827] |
| `rh20t_flexiv_v2` | 6 | [-0.762, 2.249] | 0 | [-0.390, 0.792] |
| `rh20t_ur5` | 6 | [-2.145, 1.958] | 0 | [-0.404, 0.839] |
| `rh20t_ur5_v2` | 6 | [-2.782, 2.061] | 0 | [-0.790, 0.751] |
| `rh20t_franka` | 6 | [-2.376, 2.857] | 0 | [-0.502, 0.820] |
| `rh20t_kuka` | 6 | [-1.702, 2.226] | 0 | [-0.646, 0.646] |
| `rh20t_kuka_v2` | 6 | [-1.686, 1.510] | 0 | [-0.623, 0.641] |
| `robocasa_pretrain` | 6 | 末端位姿/OSC控制 | — | 不以关节角口径统计 |
| `robocasa_pretrain_mg` | 4 | 末端位姿/OSC控制 | — | 不以关节角口径统计 |
| `robocasa_target` | 6 | 末端位姿/OSC控制 | — | 不以关节角口径统计 |

33项标量关节来源中，**本次**有2项出现超±π值：DROID原始第5列（第6关节）最大4.227919；RoboTwin Franka原始第13列（右臂第6关节）最大3.268340。这里列号从0开始。其余31项此次没有抽到超限，不代表全集不存在。

补充：LeRobot overlay原始关节范围[-1.444, 2.902]，AgiBot历史目录[-2.032, 2.210]，此次均未抽到超±π；它们与共享清单的重复关系仍未确认。EgoSuite仍缺实际来源。

## 4. 夹爪与归一化不能混为一谈

HWM的固定表使用 `normalized = (raw - shift) / scale`，反变换为 `raw = normalized * scale + shift`。**`[scale, shift]` 不是 `[min, max]`，也没有统一的输出裁剪。** `min_max` 是所选配置表名称，不能由名字推断输出必在[-1,1]或[-π,π]；负scale还承担开合方向翻转。源码：`hwm/starVLA/dataloader/holobrain_scale_shift.py:69`。

- ABC此次master夹爪在[0,1]；关节缩放后约[-2.841,2.855]，不是严格[-1,1]。
- AgiBot此次原始夹爪：左[35.156,120.686]、右[34.978,117.520]，不是[0,1]。配置使用负scale翻转“数值越大越闭合”的方向；关节缩放后可到[-4.986,5.154]，连±π都不是统一的归一化输出限制。20维中的升降量也不能当弧度处理。
- DROID原始夹爪采用closedness，所选夹爪scale=-0.5、shift=0.5；不能丢掉符号只保留上下界。
- AgileX等来源的夹爪是另一种物理范围；此次Challenge约[-0.0007,0.0524]。轻微负值不应在未经确认时二值化。
- BEHAVIOR原始动作夹爪是-1/+1，HWM先映射成0/0.1；LIBERO/RoboCasa则有各自的开合映射和末端位姿表示。

HWM保存的 `dataset_statistics.json` 主要导出已选择的配置表，不是在开训时扫描全集拟合；见 `hwm/starVLA/dataloader/holobrain_datasets.py:102`。本次没有找到足以证明所有历史表都来自当前完整train划分的统计记录。

## 5. 已发现的兼容问题

**EgoDex（2026-10-28 更正）**：此前把 `egodex_lmdb_dataset.py:71` 的 `meta` 误看成 episode 的 `meta_data` 字典，实际是整个 meta LMDB。`transform_names` 位于全局键，并不缺失；本次读取的真实样本有68个命名变换，并非先前文中的55个（那是测试夹具维度）。旧 `consolidated.json` 保留作历史审计证据，其缺少名称的兼容警告已失效。统一原生适配器正确读取全局名称、保留变换/confidence，并输出命名关键点XYZ；不据此声称复现HWM完整手部几何和训练流程。另有压缩后的index长度与旧meta_data长度不一致，实际数组须严格符合index长度。

**InternData**：所抽样的动作以Torch Tensor pickle保存，不能只用ABC的NumPy数组解码器。审计工具已支持受限CPU读取；这不等于生产训练adapter已经适配InternData。

**RoboCasa**：MimicGen与普通pretrain共享目录，仍按记录标志过滤；此次MimicGen只有4条，不能为了凑6条混入普通pretrain或mobile记录。

## 6. uflow 的处理建议与当前状态

1. **采用HWM的来源特定固定仿射表作为兼容基线，而不是全来源统一除以π。** 来源adapter需声明字段顺序、单位、绝对/相对动作、夹爪方向、有效性策略及表的版本/出处。
2. **将物理有效性和模型缩放分开。** 不能对DROID/Franka强加±π；不能对XYZ、四元数、升降量使用关节角规则。遇到未验证越界先记录/隔离，不静默饱和成监督真值。
3. **ABC已接入显式 `hwm_affine` 连续动作模式（2026-10-28）。** 用户确认直接沿用HWM现有表，不重新拟合、不要求结果落在[-1,1]。原 `bounded` 模式继续检查边界；两种模式不能通过resume静默互换。
4. **任务时间规则不照搬HWM的运动起点跳转。** 我们的未来动作与未来图像必须对应同一时间窗口，缩放不应改变锚点和目标帧。异构来源另行确认观测位置与控制命令的时间含义。
5. **正式训练前仍需train流式核验。** 小样本用来发现单位/维数/符号错误，不足以证明全集无异常；val只复用已确定参数、不参与拟合。若改用新的train统计，生成新版本，而不是覆盖HWM历史表。

### ABC当前训练契约

- 来源配置使用 `normalization: {mode: hwm_affine, profile: abc130k_hwm_min_max}`，训练/模型配置使用 `action_normalization: hwm_affine`。ABC普通目录、WAM full和WAM单轨迹debug共用同一表；其他来源仍须单独确认，不能套ABC表。
- 精确14维参数集中在 `juice/data/trajectories/normalization.py` 的 `HWM_ABC130K_MIN_MAX`。出处是HWM commit `6330da1f47b7521aab7cad7d24a9a5c22c6a8801` 的 `config_abc130k_dataset.py`，setting=`abc130k_dual_arm`，实际选用method=`min_max`，不是另一个 `z_score` 分支。
- 每行顺序为 `[scale, shift]`：`a_norm = (a_raw - shift) / scale`；逆变换 `a_raw = a_norm * scale + shift`。两方向均不裁剪归一化值；有限非零负scale也合法。不因值超过1而拒绝、饱和或重算参数。
- 字段为左6关节、左master夹爪、右6关节、右master夹爪。保留现有绝对观测关节目标＋master夹爪语义，先归一化14维、再补零到32维；取物理输出时先去掉18维padding，再调用 `denormalize_action`。`sample_vla` 尚不自动执行物理反归一化。
- 仍校验字段顺序、语义、维度、有效mask、NaN/Inf。checkpoint保存完整表、出处及模式；恢复要求当前表完全匹配。新表必须新版本，旧bounded checkpoint需显式迁移，不能直接resume。
- **这里只对齐HWM仿射缩放，不声称复现完整HWM预处理。** HWM另有原始±3.14裁剪/mask与运动起点处理；uflow不新增这些操作，保留当前原始有效性、逐帧锚点与horizon。表名 `min_max` 本身不能证明覆盖真实全集极值，也不据此推测作者为何选择这些数值。

原始数据未修改，没有全量重打包。实际HWM函数/表对照、本地真实GPU混训和恢复结果统一在 [混训验收](../../docs/MIXED_TRAINING_LOSS.md#验证与后续)。**本地短测是集群启动前的必要条件，不代替全集/32卡验收。**

### 本轮12源契约（2026-11-03）

`hwm_selected.yaml`为独立选源入口，未修改ABC表或原41源deferred配置。沿用同一HWM提交的min_max默认分支，参数集中在 `normalization.py → HWM_NATIVE_MIN_MAX`，不使用z_score或重新拟合。

- Challenge/Horizon八源：AgileX默认表，绝对观测关节＋可用master夹爪。
- 外部 `agilex`：抽样没有master序列，用独立语义profile保留观测夹爪；缩放参数仍是同一AgileX表。来源内部语义变化仍报错，不静默混用。
- RoboTwin三个来源分别采用ALOHA v1、ALOHA v2、Piper表；特别不能将v1的物理夹爪范围当作v2的0/1范围。
- 所有来源先对原生14维做 `(raw-shift)/scale`，再补零到32维并屏蔽padding损失。不裁剪、不更改目标步、不套用ABC统计。

每源两条真实轨迹的动作、归一化和运行时窗口已检查；全量初始化仍逐条核对字段、语义、有限值和有效mask。英文帧级标注、本地GPU短训和集群验证不属于这项通过结论。

**全量复验更新（2026-11-03）**：12源在准备约12.8万条时未通过当前单来源单语义检查。随后仅读取审计覆盖12源全部 **187,807条**轨迹的元数据与动作，未遍历每一视频帧：`agilex` 中 **10,298条**采用观测夹爪，**4,895条**采用master夹爪，均为14维；当前 `agilex_observed_hwm_min_max` 仅声明前者。HWM会在master状态存在时使用master夹爪，但本项目尚未明确同一来源混合两种语义的训练契约；不能静默跳过检查或宣称这12源已经可联合训练。此次全量读取审计未通过来源级训练契约验收，只用于统计与读取速度分析。
