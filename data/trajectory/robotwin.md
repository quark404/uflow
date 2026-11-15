# RoboTwin：数据与训练

本页维护 pretrain/posttrain × joint/EEF7/EEF8 六类接口及统一动作/state 契约。
来源数量来自既有完整索引记录，不等于全集媒体、真机标定或仿真成功率验收。
全轨迹范围见 [README](README.md)，选源入口为 `sources/robotwin.yaml`，任务入口为 `tasks/robotwin.yaml`。

## 来源接口

`juice/dataloader/trajectory/` 按类别分文件夹、类别内一源一文件：
如 `horizon_manipulation/horizon_beijing.py`、`robotwin/robotwin2_0.py`。
各源管理family、阶段和语言策略，从固定HWM契约取本源关节/夹爪参数、URDF和关节顺序；
共享LMDB/FK/任务后端，不把25个来源混成一个库。注册表的stage决定pre/post集合。
下面20个pretrain、5个posttrain均接入joint/EEF7/EEF8及同表示state；不是仅支持ALOHA。
Grasp别名没有独立新增数据，保留其身份但训练前去重复，不能独立套错Piper-X本体。

2026-11-14接入验证：25来源×3表示、375次五任务加载及anchor state核对通过；
9份新旧选源结果等价，原生catalog和ABC缓存身份保留。这是bucket有界实样验证，不是全量短训。

## 选源

Pretrain：**325,248 条 / 20 配置源**，19个来源有独立 episode，Grasp 仅别名；
排除39,750条包+UUID别名重复，尚未跨路径内容查重。Posttrain：**49,276 条 / 5本体**，
clean16,414、randomized/noise32,862；各本体独立训练和报告。

| 阶段/来源 | 索引库存 episode |
|---|---:|
| Pre：Beijing / Shanghai / fold-clothes / AgileX | 69,568 / 9,944 / 23,967 / 15,193 |
| Pre：Challenge / finetune / self-collect | 1,588 / 100 / 149 |
| Pre：Beijing Piper-X / Grasp-Anything | 22,929 / 5,839（Grasp全部与前者两组重复） |
| Pre：Table30 ALOHA / RoboTwin1 / PnP | 10,554 / 1,700 / 4,315 |
| Pre：InternData Split ALOHA | 66,096 |
| Pre：Shanghai lowcam / highcam / Piper-X | 11,431 / 27,018 / 7,847；前两者净增1,487 / 3,051 |
| Pre：Giga Piper / Giga Piper-X / AgileX Piper / Wuwen Piper-X | 9,705 / 26,613 / 33,099 / 17,343 |
| Post：RoboTwin2 ALOHA v2 | 29,340；50任务；clean4,474 + randomized24,866 |
| Post：RoboTwin2 Piper | 13,329；27任务；clean5,333 + noise7,996 |
| Post：UR5+WSG / ARX-X5A / 双Panda | 2,032 / 2,306 / 2,269 |

初期选双臂 RoboTwin、Piper/Piper-old/Piper-X、Split ALOHA；ABC、YAM、单臂及复杂躯干暂不加入。
原生 catalog 跨表示复用，媒体不复制；来源、包去重与 train/val 必须先于窗口展开。
固定 HWM 规格与 URDF 哈希在 `juice/dataloader/trajectory/common/hwm_contracts.json`，
不能凭目录名称统一套 Piper URDF。全集选源不会自动切换既有 VQA+ABC 混训。

## 动作与 State

| 表示 | 每臂字段 | 双臂原生维数 |
|---|---|---:|
| joint | 固定关节顺序 + 夹爪 | 通常14；双Panda16 |
| EEF7 | `[x,y,z,rotvec_x,rotvec_y,rotvec_z,gripper]` | 14 |
| EEF8 | `[x,y,z,qw,qx,qy,qz,gripper]` | 16 |

FK 从原始关节值计算 base 坐标系下的绝对 TCP；rotvec=Log(R)，不是 RPY。
旧 `hwm_tcp8` 的 `[gripper,xyz,qwxyz]` 不改。此六类训练模型补齐16维，ABC旧配方补齐32维；
action padded范式包括填充维loss，state用有效维mask，不能混淆两种口径。

Action 是未来目标；state 单独读取 anchor t 的 `joint_positions`，不从 action/未来帧回填。
H20 默认 state 与 action 同表示（`--state same`），`--state none` 关闭；
state 使用同一归一化，投影为一个条件token，不加噪、不作为生成目标、不单算loss。
历史 LMDB 字段的实际 qpos/drive-target 来源仍须逐来源核实，字段名本身不能证明物理语义。
Piper/InternData action 的夹爪按 HWM：有master取master，否则observed；state始终独立observed。

## 归一化

统一 `z=(raw-shift)/scale`，反向 `raw=z*scale+shift`；不clipping，不用验证集拟合。
Joint沿用本源 HWM scale/shift，不把它误当上下界再转换一次。
旧 EEF8 默认xyz保留米、单位四元数不缩放、夹爪沿用本源affine；
不是完整 HWM robot_state，也不是下方新统计方案。

RoboTwin2 EEF8 新方案：固定seed4242留出100条验证轨迹，剩余**29,240条、6,728,796有效帧**
经固定URDF/FK拟合每臂XYZ min-max；包含未必进入H=16窗口的有效帧。

| 手臂 | x最小/最大（m） | y最小/最大（m） | z最小/最大（m） |
|---|---|---|---|
| 0 | -0.252875 / 0.988904 | -0.257128 / 0.786000 | 0.611488 / 1.642502 |
| 1 | -0.330620 / 0.990758 | -0.851791 / 0.359361 | 0.612373 / 1.642429 |

- XYZ按 `2*(x-min)/(max-min)-1`，推理或state超范围可超过[-1,1]；不裁剪。
- 单位四元数qwxyz不额外affine，标签qw>=0；近180°有符号分支风险，执行前须单位化、
  处理近零范数并保持符号连续。模型输出不天然保证有效旋转。
- 此ALOHA源夹爪沿用 `(raw-0.5)/0.5`，不能推广到所有本体。
- 完整精度、验证划分、catalog/URDF哈希见JFS
  `uflow-training/2026-11-12/robotwin2_eef8_minmax_155025_2707689/stats/xyz_minmax.json`，
  并写配置/checkpoint；用 `--eef8-xyz-stats` 显式选择。EEF8 state复用同一组参数。
- **EEF7及其他来源归一化TODO**：历史xyz保留米、rotvec/π不是已确认HWM EEF7统计；
  替代方案需逐源训练集依据，不混用历史checkpoint反归一化。

## 训练入口

```bash
python -m deployment.H20.train_robotwin2 --stage posttrain --action eef8 --state same --help
python -m scripts.data.trajectory.prepare_robotwin2 --help
```

六类只切CLI参数：`--stage pretrain|posttrain --action joint|eef7|eef8`；
例如 `--stage posttrain --sources robotwin2_0_piper --action eef8 --state same`。
RoboTwin任务配置不再引用ABC配方，启动时组合本源catalog、表示和任务；horizon/任务配比独立修改。
`--tasks action_policy world_model_no_language --task-weights action_policy=3 world_model_no_language=1`
设置VL→A与VA→V的3:1抽样，权重0不生成该任务；混训仍保留VQA/Caption目标。
各层配比说明见[训练手册](../../docs/train.md#任务配比)。

H20入口只加载轨迹，`--stage pretrain|posttrain`、`--action joint|eef7|eef8`选择六类；
默认全所选catalog，`--sources`选子集，`--episodes-per-source`仅用于小测。
默认任务为policy、goal、world model、joint VA及无语言world model，只用主视角。
按完整episode固定留出；验证每条轨迹每可用任务固定一窗口，日志为`validation.jsonl`
和`validation_split.json`，不是仿真成功率。新轨迹任务索引启动内存生成，不伪装成ABC旧P0缓存。
新训练强制启用TensorBoard和固定验证；默认100条留出轨迹、每1,000步验证，不参与训练。
H20本地训练默认`compile_model=true`、`micro=64`、`accum=2`、15,000步、warmup 1,000步，
每5,000步保存checkpoint；两卡global batch为256。不同任务的实际显存需单独验证。

本地Docker入口默认每来源最多1,000条，`UFLOW_EPISODES_PER_SOURCE=full`才使用全量；
直接CLI的小测可用 `--sources robotwin2_0 --episodes-per-source 1000`。搭配已有
`--eef8-xyz-stats` 时，保留统计文件原来的100条验证轨迹，按训练seed抽900条训练轨迹；
运行目录的 `recipe/episode_subset.json` 只记录身份，不复制bucket媒体、不重新拟合归一化。
验证轨迹和任务窗口在本次训练中固定，且从训练采样排除。
单卡micro64/accum2的global batch为128；短测用 `validation_every=10` 保留实际验证。

5090入口仍为 `deployment/5090/train_robotwin2.py`，保留VQA联合链路，可独立选择action/state；
平台差异不扩散到共享训练器。从零训练为默认，`init_from`只继承backbone；
resume需原配置/表示/归一化兼容，不能声称完整继承pretrain动作头和优化器。

EEF8配方按实际state启用`eef8_diagnostics: action|action_state`，在正常训练/验证日志
记录XYZ/四元数/夹爪flow MSE、clean prediction MAE和相邻变化；
MAE是真实预测绝对误差，不用MSE替代，不新增loss权重或去噪步骤。
默认MAE是归一化量；物理XYZ与原生夹爪需使用本源scale反归一化，
四元数分量MAE不等于旋转角误差，诊断指标也不是任务成功阈值。
相关回归在`tests/dataloader/trajectory/`、`tests/deployment/h20/`；
历史数值证据在`tests/fixtures/kinematics/`和冻结输出，仿真使用说明在`evaluation/simulation/`。
