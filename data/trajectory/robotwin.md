# RoboTwin：数据与训练

> **Legacy / Frozen 统计口径**：下文保留旧 RoboTwin 配方的选源、XYZ 和运行说明；新版清洗记录仅见[发布台账](releases.yaml)。

**旧 Pretrain：348,323 条净 Catalog 轨迹 / 19 个独立来源；Posttrain：49,276 条 / 5 个本体。**
旧 XYZ 拟合覆盖全部 19 个 pretrain 来源，逐源记录见[旧 XYZ 统计](normalization/progress.yaml)。
Pretrain保留双臂RoboTwin、Piper/Piper-old/Piper-X、Split ALOHA相关真机和仿真；
ABC、YAM、单臂、复杂躯干与ego真人数据不加入此配方，ABC旧联合训练入口不变。
修正后已排除33,911条包+UUID别名重复；尚未跨路径做内容查重。
完整XYZ拟合和发布已完成；catalog计数不等于已训练样本数。

## 数据安排

| 阶段 / 来源 | catalog episode |
|---|---:|
| Pre：Beijing / Shanghai / fold-clothes / AgileX | 65,605 / 9,944 / 23,967 / 15,193 |
| Pre：Challenge / finetune / self-collect | 1,588 / 100 / 149 |
| Pre：Beijing Piper-X / Grasp-Anything | 49,967 / 5,839；Grasp全部为别名，不独立选源 |
| Pre：Table30 ALOHA / RoboTwin1 / PnP | 10,554 / 1,700 / 4,315 |
| Pre：InternData Split ALOHA | 66,096 |
| Pre：Shanghai lowcam / highcam / Piper-X | 11,431 / 27,018 / 7,847；前两者净增1,487 / 3,051 |
| Pre：Giga Piper / Giga Piper-X / AgileX Piper / Wuwen Piper-X | 9,705 / 26,613 / 33,099 / 17,343 |
| Post：RoboTwin2 ALOHA v2 | 29,340；50任务；clean4,474 + randomized24,866 |
| Post：RoboTwin2 Piper | 13,329；27任务；clean5,333 + noise7,996 |
| Post：UR5+WSG / ARX-X5A / 双Panda | 2,032 / 2,306 / 2,269 |

路径与选源在 `sources/robotwin.yaml`，五任务在 `tasks/robotwin.yaml`。
Pretrain XYZ按每个来源全训练帧拟合：challenge/finetune/self_collect，Beijing/Piper-X，
Shanghai/fold-clothes/lowcam/highcam/Piper-X，AgileX，RoboTwin1，Table30 ALOHA，
InternData Split ALOHA，PnP，Giga Piper/Piper-X，AgileX Piper，Wuwen Piper-X。
来源adapter在 `juice/dataloader/trajectory/<类别>/<来源ID>.py`，逐源转化台账在
[adaptation](adaptation/README.md)。catalog跨表示复用；图片按需从bucket读取，不复制媒体。
Grasp别名不得独立套Piper-X本体；新EEF8统计配方只选19个净贡献来源。

## Action / State

| 表示 | 每臂字段 | 双臂原生维数 |
|---|---|---:|
| joint | 本源固定关节顺序 + 夹爪 | 通常14；双Panda16 |
| EEF7 | `[x,y,z,rotvec_x,rotvec_y,rotvec_z,gripper]` | 14 |
| EEF8 | `[x,y,z,qw,qx,qy,qz,gripper]` | 16 |

原始关节经固定URDF/FK转成source base坐标系的绝对TCP；rotvec=Log(R)，不是RPY。
固定HWM契约和URDF哈希在 `juice/dataloader/trajectory/common/hwm_contracts.json`；
不同来源不共用猜测的URDF、关节顺序或夹爪单位。旧`hwm_tcp8=[gripper,xyz,qwxyz]`不改。
RoboTwin模型补齐16维，ABC旧配方补齐32维；action padding维参与loss，state用有效维mask。
Action是未来目标；state独立读取anchor t的observed关节，不从未来动作回填。
Piper/InternData action夹爪有master取master，否则observed；state始终取observed。
`--state none`使`state_dim=0`，不注入state条件token；FK仍需要原始关节。
启用state时支持joint/EEF7/EEF8，作为干净条件，不单算loss；实际qpos/drive-target语义仍须逐源核实。

## 固定归一化

统一 `z=(raw-shift)/scale`；反向 `raw=z*scale+shift`，不clipping、不用验证集拟合。
HWM依据：`starVLA/dataloader/holobrain_scale_shift.py`、
`starVLA/config/holobrain_data_configs/`、`docs/guides/action-representation.md`。
HWM选择预先固定的collection/本体表，不按episode/batch重算；其HoloBrain槽只缩放
第一个关节/夹爪标量，XYZ米和单位四元数不缩放。Joint直接用本源HWM的scale/shift。

**新Pretrain EEF8/no_state**：按来源×机械臂本体×左右臂×XYZ轴固定训练集完整有效帧min/max，
采用 `scale=(max-min)/2`、`shift=(max+min)/2`，即映射至[-1,1]。
北京Piper=`horizon_beijing`，Piper-X=`horizon_beijing_piper_x`：按`*piper_x*`覆盖复合夹爪名称，URDF/上下界独立。
不是混合池/同地区共用一组，更不是每轨迹归一化；新增XYZ统计不能声称HWM已有XYZ表。
qwxyz不额外affine；夹爪沿用本源HWM表。state如启用EEF8，使用相同固定参数。
统计包括可能未进入H=16窗口的有效帧，排除固定完整验证episode，不能用少量样本代替全集。
统计携带源ID、catalog/URDF哈希及验证身份，并随配置/checkpoint保存。
标签四元数单位化且qw>=0；推理需单位化、处理近零范数和符号连续，分量MAE不是旋转角误差。

Posttrain ALOHA v2旧表在 `normalization/robotwin2_0.yaml`，不得套到19个pretrain来源。
EEF7新统计仍TODO；历史xyz米、rotvec/π仅保留实验兼容。

## 准备与训练

离线入口 `scripts/data/trajectory/fit_robotwin_xyz.py`：
`--train-config <全量joint配方> --output <新JSON>`复用训练loader生成固定验证并拟合；
或传 `--collection <joint源配方> --validation-split <对应JSON>`复用已有固定留出。
完整审核格式为 `{version: 2, sources: {源ID: 完整统计}}`；可复用YAML按源保存min/max和审核文件路径。
`--export-statistics <已拟合JSON> --output <新YAML>`只导出配置，不重读轨迹/重拟合。
5090联合训练使用 `python -m deployment.5090.submit.launcher robotwin`，参数为
`--stage pretrain --action eef8 --state none --eef8-xyz-stats <JSON或YAML>`；
同一入口支持joint/EEF7和posttrain，`--dataset abc130k`保留ABC。
VQA+caption使用[当前全量扩展配方](../vqa/README.md)，不将caption伪装成QA。
H20 入口 `deployment/H20/submit/launcher.py` 支持纯轨迹和图文混训，具体资源参数见平台手册。
H20本地默认`--state same`，也可用`--state none`；默认`compile_model=true`、`micro=64`、
`accum=2`、15,000步、warmup 1,000步，学习率从`1e-6`升至`1e-4`后按cosine衰减至
`1e-6`，每5,000步保存checkpoint；两卡global batch为256。
本地Docker入口默认每来源最多1,000条，`UFLOW_EPISODES_PER_SOURCE=full`才使用全量。
默认全所选catalog；`--episodes-per-source`仅小测，不能用于多源全集XYZ拟合。
五任务为policy、goal、world model、joint VA、无语言world model；任务权重独立于来源权重。
固定完整轨迹先从训练排除，每可用任务取一个固定验证窗口；默认100条，每1,000步验证loss。
TensorBoard必须开启，checkpoint全部保留；validation loss不是仿真成功率。
完整轨迹任务索引须在 JFS 离线构建并经授权发布；训练启动时只读取兼容索引，不在训练时重建。

```bash
torchrun --standalone --nproc-per-node=32 -m scripts.train.prepare_trajectory_cache \
  --config <recipe/train.yaml> --cache-dir <absolute-index-directory> \
  --set data_preparation_ranks=32 data_preparation_threads=16
```

加 `--verify-only` 可检查既有索引与验证集、归一化的匹配情况。H20 / 5090 RoboTwin 入口用
`--task-cache-dir` 指定索引；H20 本地脚本对应 `UFLOW_TRAJECTORY_TASK_CACHE_DIR`。
旧 5090 短训入口为 `deployment/5090/scripts/run_full_pretrain_smoke.sh <run_name> <Bucket任务索引目录>`。
从零训练默认，resume必须保持表示/norm/划分兼容。
EEF8配方可记录XYZ、四元数、夹爪的flow MSE和预测MAE；默认MAE为归一化量，
四元数分量MAE不等于旋转角误差，这些诊断指标也不是任务成功率。

## 验证状态

2026-11-14：25来源×3表示、375次五任务加载及anchor state核对通过，9份选源等价。
2026-11-15：19个净贡献pretrain来源各一条bucket实样通过EEF8读取、单位四元数及affine反向检查。
这些是接口测试，不等于全集媒体、真机标定或训练成功率；测试上下界不作为生产统计。
**北京旧Piper catalog混有18包/3,963条Piper-X；修正分源catalog和全集XYZ已发布。**
旧325,248条因未选全Piper-X复合名称目录少计23,075条；新计数及XYZ状态见`normalization/progress.yaml`。
已保留JFS审计，并导出19份逐数据集YAML及总表到bucket新版本
`juice_artifacts/xyz_minmax/robotwin_pretrain/v2_20261115/`，联合500步测试必须使用修正后的pretrain表。
总表为`pretrain.yaml`；发布清单21个文件的SHA256已回读核对。统计采用seed 4242留出的100条整轨迹，
与训练配置的catalog、URDF和固定验证身份仍须在启动时核对；不以此认定全量媒体或联合训练已验收。
图文已统一JUICE-Code-pre的128/12，无逐源扩窗；归一化按数据集固定。
