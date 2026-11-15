# 动作与可选接口

通用混训配方使用**原生连续动作归一化后补零到32D**；动作宽度和State输入均可配置，
并非所有训练都固定为32D无State。本次RoboTwin EEF8 policy两版使用16D动作，
分别为无State与16D观测State。模型与去噪见 [架构说明](architecture.md)，
来源转换见 [轨迹处理](../data/trajectory/README.md)。

## 当前动作链路

```text
原生动作 [H,d]，字段顺序/语义由来源定义
  → 对应来源的显式归一化
  → 按配置尾部补零为 [H,action_dim]（通用配方为32）
  → 连续 Flow 加噪、MM-RiT 预测干净动作
  → 推理截回前 d 维，按同一来源参数反归一化
```

- ABC 使用 HWM affine 参数，不额外强行裁剪到 [-1,1]；字段、参数及 provenance 随 checkpoint 校验。其他来源不能套 ABC 参数，`deferred` 不能进入训练。
- 32 是通用配方的模型张量宽度，不是机器人自由度。原生7D/8D/14D/16D不必先转成同一种7D控制，超过配置宽度则报错，不静默截断。
- padding 通道的干净目标为零，仍参与有效时间步内的全部动作维损失；它们不是物理关节，也不是缺失标签。VQA 没有动作目标，整组动作不监督。
- padding 不统一单位、坐标系、absolute/delta、夹爪极性或控制周期；必须在来源 adapter 明确。不要假设 `state[t]=action[t-1]`；只有显式启用State时才输入当前观测，不能输入未来标签。
- 条件视觉/语言与目标视觉/语言独立编码；联合生成的所有目标都加噪，不能把真实目标 Plan 作为干净条件泄漏给动作分支。

归一化和转换边界见 [轨迹处理](../data/trajectory/README.md)。当前padded接口不使用逐字段mask/layout embedding，不能因维度可拼接就称跨机器人语义已对齐。

## 可选分支，不属于当前32卡基线

| 模式 / 配置 | 用途 | 额外要求 |
|---|---|---|
| `action_mode: fixed` | 同宽、同字段动作 | 来源必须有相同动作布局与语义 |
| `action_mode: padded` | 当前32D直接连续动作 | 保留原生维度，按来源归一化；不使用动作 tokenizer |
| `configs/vla/heterogeneous_action.yaml` | 命名字段布局、逐维有效性与 layout 条件 | 显式 `action_fields/action_layouts`；缓存接口可用，原始轨迹混训未按此模式验收 |
| `configs/vla/x_tokenizer_frozen.yaml` | 冻结动作编码器的 latent Flow 实验 | 本地匹配的 checkpoint、字段布局、归一化和重建验收；未完成真实权重效果验证 |

这些路径有接口单测，不表示全部已经用于真实预训练或闭环控制。改变动作模式、宽度或 codec 不能直接 resume 不兼容 checkpoint；有意迁移需显式重新初始化对应动作分支。

## 冻结特征缓存接口

当前主线训练直接从 LMDB/轨迹取样，不要求导出特征缓存。兼容分支 `juice/dataloader/vla.py` 接受 manifest：每行一个 `.pt` 字典路径，一个窗口一条记录，使用 `weights_only=True` 读取。

| 字段 | 形状 / 含义 |
|---|---|
| `current_vision` | `[256,D_v]`，当前图像特征 |
| `instruction` / `instruction_mask` | `[text_canvas,512]` / 有效内容与 EOS mask |
| `future_vision` / `goal_vision` | 可选目标图像特征，是否存在决定可用任务 |
| `language_plan` / `language_plan_mask` | 可选目标语言及有效 mask，与指令分开编码 |
| `action` / `action_mask` | 原生 `[H,d]` 动作与可选有效时间步 mask |
| `action_native_dim` | padded 模式的原生宽度，尤其无动作标签时需明确接口 |
| `action_normalization` | 使用 HWM affine 时的来源归一化契约 |

特征尺寸/缩放须匹配 `representations.py`，不能将缓存视为任意 embedding。缺失目标不能用全零有效标签冒充；源 split 应先按轨迹划分，再切窗口。

示例 `configs/vla/action_baseline.yaml` 中的 manifest 和计数是占位值，必须用真实缓存替换。通过数据和环境检查后才使用标准训练 CLI；不要在当前 bucket 上生成这些缓存。

## 异构字段与冻结 tokenizer

异构缓存需明确 `action_layout`，可带 `action_dim_mask`；无效字段不能混入有效元素分母。该分支与 padded32 的损失计数单位不同，后续接入混训需另行验证整步归约，不是只切一个开关。

冻结 tokenizer 路径由 `juice/model/action_codec.py` 管理：编码、缩放、解码使用同一 checkpoint 契约。可选 `codec_dof_mask`、`codec_robot_type_id` 和 `codec_obs_state` 必须匹配 codec；anchor 仅在明确启用时允许，启用后不能再称整个系统完全无 State 依赖。生成动作时不能编码真实动作目标作为条件。

真实权重接入前，使用已有 `scripts.inference.validate_x_tokenizer` 对代表性轨迹检查有效动作重建误差，再考虑训练；单测的合成 backend 不能证明真实 codec 重建质量。当前无新增权重下载、tokenizer 安装或机器人部署。

## 设计来源与限制

32D padding / 原生宽度截回的历史依据是 OpenPI 提交 `215abfb217dbac7d5f1273282331b9b1866c0479`，对应 `src/openpi/transforms.py`、`models/pi0_config.py`、`policies/droid_policy.py`、`policies/aloha_policy.py`。仅借鉴动作接口，不是复现完整 π0.5 架构、归一化或训练目标。

“统一7D末端控制”是另一项语义转换：必须有坐标系、旋转约定、控制周期，关节控制还可能需要机器人运动学与参考状态。双臂14D不能无损截成7D；没有可靠转换依据时保留原生动作，不实现猜测性的通用转换器。
