# Clean2500 架构消融

以 EEF8＋state、五任务 6:1:1:1:1、`lambda_img=1` 为基线，各实验单独开启一个开关；默认训练行为不变。

| 实验 | 配置 | 改动 |
|---|---|---|
| film | `state_film=true` | 在原 state token 外，mask-aware FiLM 调制动作 token；state role 和调制层零初始化。 |
| vision | `action_vision_gate=true` | 用动作时间均值对当前观测的 SigLIP2 特征做零初始化通道残差门控；不修改目标图像。 |
| conv | `action_temporal_conv=true` | 动作编码后沿 horizon 做零初始化的 3 核卷积残差。 |
| objective | `action_objective_injection=true` | 将任务 embedding 加到每个动作 token。 |
| freq | `action_frequency_scales=[...]` | horizon DCT、按训练集 PSD 开方归一化，在同一频域做 flow；采样结束 IDCT。只使用有效动作通道，不改变 state。 |

`freq` 是 FreqFM 风格的频域归一化消融，不包含论文中的其他频率自适应损失或 guidance。先使用 `fit_psd.py` 从训练集排除固定验证轨迹后拟合；本次使用随机 128 条训练轨迹、每条最多 8 个完整 H16 窗口，跨有效通道池化，尺度下限 0.05，属于采样估计而非全量统计；这些尺度仅对应 Clean2500，换训练数据或 horizon 须重新拟合。频域 `loss_A` 与基线物理坐标 loss 不可直接比较；EEF8 诊断先反变换，仍以归一化物理坐标计算。提交时用 `--experiments freq --psd <stats.json>`，数值写入训练配置和 checkpoint，统计记录保存在提交目录。

2026-11-20 首批 `c2a_1120_mask_time_{film,vision,conv}` 新增层消耗了初始化随机数，不是严格单变量对照；这三组已停止，修正版通过隔离随机数状态保持共同参数初值一致。

恢复基线时保持 `state_film`、`action_vision_gate`、`action_temporal_conv`、`action_objective_injection` 为 `false`，`action_frequency_scales` 为空，并关闭其他 flow 消融（`flow_time_weight_max=null`、时间分布均为 `logit_normal`、`state_dropout_prob=0`）。原始代码快照保存在 `~/uflow-operations/c2f_20261120_beta/source`；快照内参数默认值和具体任务提交时的 override 需分别查看。当前默认代码与该快照的五任务 loss、参数、梯度和随机数状态已在 CPU 上逐位对齐，旧模型权重可严格加载。

```bash
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  python deployment/H20/scripts/clean2500_architecture/submit.py \
  --directory ~/uflow-operations/<unique-directory> --group <unique-group> --dry-run
```

移除 `--dry-run` 才提交；`--experiments film vision` 可选择子集。任务为北京 H20 2 卡、15k steps、micro 64、accum 2、workers 16、prefetch 32，固定验证每 1k、保存每 5k、TensorBoard 开启。
