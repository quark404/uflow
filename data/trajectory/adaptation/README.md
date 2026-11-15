# 轨迹适配与验收

文件夹名称与 `juice/dataloader/trajectory/<类别>/` 一致。类别内逐来源记录，
来源ID、路径和版本仍以inventory/来源配置为准，不另建媒体副本。

| 类别 | 来源数 | 当前接口 | 逐源台账 |
|---|---:|---|---|
| ABC/YAM | 1 | joint/EEF7/EEF8；旧ABC reader保留 | [abc130k](abc130k/README.md) |
| Horizon/Piper | 17 | joint/EEF7/EEF8 | [horizon_manipulation](horizon_manipulation/README.md) |
| RoboTwin | 6 | joint/EEF7/EEF8 | [robotwin](robotwin/README.md) |
| Table30 | 4 | joint/EEF7/EEF8 | [table30](table30/README.md) |
| InternData | 2 | joint/EEF7/EEF8；Lift2库存不完整 | [interna1](interna1/README.md) |
| DROID | 1 | 单臂joint/EEF7/EEF8 | [droid](droid/README.md) |
| RH20T | 7 | 单臂joint/EEF7/EEF8 | [rh20t](rh20t/README.md) |
| AgiBot | 1 | 原生joint20；全身EEF待设计 | [agibot](agibot/README.md) |
| BEHAVIOR | 2 | 原生joint20+mobile3；训练norm待补 | [behavior](behavior/README.md) |
| LIBERO | 4 | native控制读取、EEF转换审计；不猜joint | [libero](libero/README.md) |
| RoboCasa | 3 | native控制读取、EEF转换审计；不猜joint | [robocasa](robocasa/README.md) |

共48个机器人action来源；EgoDex仅保留历史登记，不进入 `action_sources()`。
“接口支持”不等于已验收全量/实体标定/仿真成功，更不等于自动加入训练。
RoboTwin既有20源pretrain、5源posttrain和VQA+ABC选源不改。

## 当前验收

2026-11-14：37个来源各1条bucket实样，111组三表示/独立state/窗口/归一化反向检查、
555次五任务加载通过；7个控制源各1条原生加载通过，但正式EEF norm仍待批准。
Lift2、AgiBot和BEHAVIOR两源的旧catalog存在失败包，不能宣称全量可训。
离线回归和打包安装通过；本次没有新增GPU短训或仿真验收。
可选的HWM现场FK数值对照需要其 `pytorch3d` 依赖，当前基础环境缺少该包，未完成这一项；
不将来源参数回归或实样可读误称为完成了该额外对照。

实样报告保存在：
`/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/2026-11-14/dataset_categories_151522/`
的 `robotwin_load.json`、`trajectory_load.json`、`control_native_load.json`；
类别文档只维护结论，不复制原始日志。

## 表示与归一化口径

- joint按本源原始关节顺序，夹爪保留本源单位；不能按名称统一套Piper参数。
- EEF7每臂 `[xyz,rotvec_xyz,gripper]`，rotvec不是RPY；EEF8每臂 `[xyz,qwxyz,gripper]`。
- joint使用固定HWM `joint_min_max` 表中的 **scale/shift**，`z=(raw-shift)/scale`，反向乘scale加shift，不clipping。
- EEF8默认XYZ仍为米，单位四元数不做affine，夹爪取本源HWM参数。
  只有RoboTwin2 ALOHA v2有已拟合的训练集XYZ min-max，须显式选择匹配统计，不能跨源套用。
- **全部EEF7 norm仍为TODO**：旧 `rotvec/π` 只是历史实验配置，不是已确认的来源统计。
- action取未来目标，state独立取anchor t观测；两者若同表示，用同一参数但不同原始值。
  验证集不得用于拟合参数；不丢躯干、底盘、head或有效维mask。

## 每个数据集必须走的流程

1. **登记/契约**：来源版本、主视角、英文描述、单位、关节顺序/URDF哈希、command/observed时间对齐。
2. **原生读取**：选定完整catalog；查index/meta/image和长度、mask。失败包、别名、验证拆分先处理。
3. **表示/归一化**：比对joint与FK；EEF检查TCP/四元数顺序、范数和符号。
   检查独立state、chunk顺序/末端padding、归一化→反向归一化；无依据标TODO，不填虚构上下界。
4. **训练数据链路**：读主视角并构造policy/world/joint等任务；验证实际tokenizer和同配置DataLoader批次。
5. **短训/准入**：经授权使用正式训练入口短训，检查有限loss、验证隔离、checkpoint契约；
   记录运行报告后才更新配方来源/比例，不以CPU抽样替代训练验收。

```bash
make test-data
python -m scripts.data.trajectory.check_sources \
  --config data/trajectory/sources/hwm.yaml --sources droid table30v2_ur5 \
  --samples-per-source 1
python -m scripts.data.trajectory.check_sources \
  --config data/trajectory/sources/robotwin.yaml --sources robotwin2_0
```

脚本复用catalog和原bucket媒体，不建立新索引、不做媒体转换。默认每来源一条，
检查三表示/独立state/归一化反向/五类任务；未完成norm来源仅记录原生读取，不冒称训练通过。
报告默认stdout；保存用 `--report /jfs-public/.../<日期>/<运行>/acceptance.json`。
全量catalog有失败会明确报错，不能用部分库存冒称全量ready。
