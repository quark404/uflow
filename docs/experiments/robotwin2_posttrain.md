# RoboTwin2 后训练

除 `beta` 外，下列成功率均基于 Clean2500 的 15k checkpoint，同 seed 交集 9,316 局（Clean 4,905 局、Randomized 4,411 局）；SR 顺序为总体 / Clean / Randomized。

## `mix-state`：五任务加 16D state 作为主干基线。

**参考** 内部假设 / 待补充 paper；[Clean2500 基线配方](../../.agent/instructions/posttrain.md#2-clean2500-baseline)。｜**做法与结果** 五任务按 `6:1:1:1:1` 混训，使用 16D state；同 seed SR 为 34.0% / 54.5% / 11.2%。｜**结论与处置** 保留，为本组同 seed 对照的最高总体 SR。

## `drop25`：Clean 最佳但 Randomized 退步，只留开关。

**参考** 内部假设 / 待补充 paper。｜**做法与结果** `state_dropout_prob=0.25`；同 seed SR 为 32.8% / 57.9% / 5.0%。｜**结论与处置** 不替换基线，保留开关供后续配合视觉增广验证。

## `l003`：降低图像损失权重未改善结果，接口保留且默认不变。

**参考** 内部假设 / 待补充 paper；[损失配置](../loss.md)。｜**做法与结果** `lambda_img=0.03`；同 seed SR 为 32.4% / 52.0% / 10.6%。｜**结论与处置** 保留超参接口，默认仍为 `1.0`。

## `vl2a-state`：纯动作策略保留为对照配方。

**参考** 内部假设 / 待补充 paper；[训练任务配置](../train.md)。｜**做法与结果** 仅用 `action_policy`；同 seed SR 为 31.8% / 52.2% / 9.1%。｜**结论与处置** 保留纯动作配方，不替换五任务主干。

## `rngfixed-conv`：时序卷积未超过基线。

**参考** 内部假设 / 待补充 paper；历史 Clean2500 架构消融配方（移除前见提交 `925b761^`）。｜**做法与结果** 修正初始化随机流后评估 `action_temporal_conv`；同 seed SR 为 33.6% / 54.0% / 10.9%。｜**结论与处置** 清理卷积分支。

## `objective`：动作 token 任务编号注入在两种模式均退步。

**参考** 内部假设 / 待补充 paper；历史 Clean2500 架构消融配方（`925b761^`）。｜**做法与结果** 启用任务嵌入并用 `action_objective_injection` 注入动作 token；同 seed SR 为 32.6% / 53.1% / 9.8%。｜**结论与处置** 清理动作 token 注入分支，不把结果归因于时间 token 嵌入本身。

## `rngfixed-film`：状态 FiLM 与 role embedding 未改善结果。

**参考** 内部假设 / 待补充 paper；历史 Clean2500 架构消融配方（`925b761^`）。｜**做法与结果** 修正初始化随机流后评估 `state_film` 与 `state_role_embed`；同 seed SR 为 32.2% / 53.7% / 8.3%。｜**结论与处置** 清理这两个结构分支，保留基线 state 输入。

## `rngfixed-vision`：视觉门控在两种模式均退步。

**参考** 内部假设 / 待补充 paper；历史 Clean2500 架构消融配方（`925b761^`）。｜**做法与结果** 修正初始化随机流后评估 `action_vision_gate`；同 seed SR 为 29.9% / 50.6% / 7.0%。｜**结论与处置** 清理视觉门控分支。

## `frequency`：频域动作消融明显落后于基线。

**参考** 内部假设 / 待补充 paper；历史配方记为 FreqFM 风格，未注明论文出处（`925b761^`）。｜**做法与结果** 用序列 DCT 和训练集拟合尺度做 16 频带动作目标消融；同 seed SR 为 24.0% / 40.6% / 5.6%。｜**结论与处置** 移除频域动作分支与配方。

## `beta`：停评后移除动作 Beta 与 V/L Uniform 的耦合配方。

**参考** 内部假设 / 待补充 paper；[现行时间采样配置](../loss.md)。｜**做法与结果** 15k checkpoint，动作 `beta_noise`、V/L `uniform`；独立停评样本共 8,875 局，Clean SR 35.7%、Randomized SR 5.8%，各模式分母和总体 SR 未留档，不与 9,316 局交集直接比较。｜**结论与处置** 清理耦合配方，V/L 固定为 `logit_normal`；不据此判断独立动作 Beta 的效果。

## `use_objective_embedding=False`：新训练默认关闭任务编号嵌入，历史权重保持原行为。

**参考** 内部假设 / 待补充 paper；[训练与 checkpoint 契约](../train.md)。｜**做法与结果** 新训练不创建或注入任务编号嵌入；后训练与续训从旧配置或 `objective_embed.weight` 识别并继承原行为，未单独做闭环 SR 对照。｜**结论与处置** 保留可选开关和旧权重兼容，不把 `objective` 组的 SR 当作本开关的独立证据。
