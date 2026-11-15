---
name: results-analysis
description: Produce one concise uflow report per training run with frozen config and original logs, smoothed loss trends, quantitative last-k-step improvements, and actual XYZ/quaternion/gripper MAE. Compare runs without substituting flow MSE for MAE or generating redundant CSV exports.
metadata:
  upstream: https://github.com/Boom5426/nature-paper-skills/blob/fb9615908cbd806985df14d572e5309e9599af77/skills/research/results-analysis/SKILL.md
  upstream-sha256: 9265a9817bc3e3cf3ce68860d9c5a5cac7f24c8c04865f0fc64e7e4872d7ee44
  adapted-on: "2026-11-14"
---

# 训练报告

每次训练只维护一份简短报告，回答：**最后几k步还在下降吗、下降多少、动作MAE如何，
是否值得继续训练**。没有TensorBoard时使用原始 `log.jsonl` / `validation.jsonl`，
不补造event；读取细节见 [tensorboard](../tensorboard/SKILL.md)。

## 一次训练一个目录

`docs/.report/<日期>/<训练run-id>/` 固定保存：

- `config.json`：原始完整配置，不能用另一版或手写摘要代替。
- `log.jsonl`、`validation.jsonl`、`result.json`：该run实际存在的原始文件，各一份。
- `recipe/`与`validation_split.json`：有来源归一化/任务配方或固定验证划分时，保留原件。
- `report.md`：结论优先，通常一页；`summary.json`只保留核心统计与来源/checkpoint身份。
- `trend.png`：全程平滑趋势与最后10k步放大；确有MAE观测才增加一张MAE图。
- 若重新计算checkpoint的MAE，单独保存 `mae.json`，记录checkpoint、样本、随机种子和口径。

**默认不导出CSV、不复制checkpoint、不每次分析另建一套目录。** 更新同一run的报告；
多run比较只增加一份简短对比说明，引用各run的完整配置，不重复复制表格和日志。
原始仿真视频、动作与逐seed收据仍在 `evaluation/.result/`，不能因整理报告删除。

从JSONL生成单run报告：
`python .codex/skills/results-analysis/scripts/report.py --run <训练目录> --output <该run报告目录>`。
补算EEF8 MAE用 `python -m scripts.eval.trajectory_mae --run <训练目录> --output <报告目录>/mae.json`，
需要该训练的recipe、固定划分、checkpoint及匹配的EEF运行依赖；不修改历史validation.jsonl。

## 下降幅度与平滑

先核对实际step、记录频率、重复/续训与固定验证划分。训练每20步记录，
窗口均值是已记录观测的均值，不声称每步都有数据。

优先比较末5k与前5k、末3k与前3k；给出两窗口均值、记录点数、
绝对差和相对下降 `(前窗口均值-后窗口均值)/前窗口均值`。
train与固定validation分别判断：训练继续降但验证不降，要写“泛化指标平台”，
不能仅凭首末两点或最后1000步一个均值宣称继续收敛。
末段斜率可作补充，但不能把相关step当独立重复实验做显著性推断。

训练曲线默认使用**1000 optimizer-step的尾随滑动均值**，写清实际观测点数；
稀疏验证默认3次检查的尾随均值，保留原始验证点。
展示全程与末10k局部，注明warmup、坐标轴和平滑范围；窗口统计始终用原始值，
不从平滑后的曲线计算收益、不跨缺失/续训间隔连线。
不要输出只剩密集原始噪声、无法判断末段趋势的图。

## 动作指标必须是实际MAE

EEF8验证优先列 `eef8_{xyz,quat,gripper}_prediction_mae`：
它们是**干净动作预测与标签的绝对误差**，不是带时间分母的 `*_flow_mse`。
物理XYZ MAE需按该来源各维scale反归一化，注明mm/m；夹爪注明归一化或原生坐标。
四元数逐分量MAE注明qwxyz、是否单位化及q/-q对齐；分量MAE不等于姿态角误差。
padding、无效时间步和不存在的手臂不能进入原生MAE分母。

**缺少历史XYZ/四元数MAE就明确写缺项，绝不换成MSE或开平方冒充MAE。**
经用户授权可用现有checkpoint和原固定验证窗口重新计算，只代表这些checkpoint时点，
不能捏造此前每1k步的MAE曲线。区分单次加噪输入下clean预测MAE、20轮去噪MAE与闭环成功率。
已有真实MAE日志时，同样统计末5k/末3k窗口；只有归一化指标时按原单位展示，不猜物理scale。
重新计算的MAE必须属于同一run的checkpoint和固定划分，不能拿另一版结果拼入报告。

## 对齐与交付

核对模型、state/action表示、归一化、数据、batch/micro/accum、LR/warmup、seed和终止状态；
比较时明确step/样本量/墙钟轴，不能混用不同规模的旧结果。
速度区分累计 `sec_per_step` 和当步时间；成功率保留完整计划分母，错误与未测seed单列。
只写测得的事实；诊断使用 [debug](../debug/SKILL.md)，不重复创建失败过程报告。
报告不自动修改训练、归一化或发布数据；所有生成内容Git忽略。
