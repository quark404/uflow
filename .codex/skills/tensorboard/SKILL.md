---
name: tensorboard
description: Analyze uflow training curves using TensorBoard events when available and original JSONL or CSV logs otherwise. Recover scalar series, compare training and fixed validation, and diagnose empty dashboards; do not infer convergence from plots alone.
metadata:
  upstream: https://github.com/Orchestra-Research/AI-Research-SKILLs/blob/0a9ded4c36de3cf1280e4e9f4467ae502679cc50/13-mlops/tensorboard/SKILL.md
  upstream-sha256: 717c4b05f88bbc888d54cc51fa390ae225d687b3b86fb616e36cc7fc26108020
  adapted-on: "2026-11-14"
---

# TensorBoard 读取与可视化

基于上游TensorBoard流程，仅保留本项目PyTorch事件与性能分析。
不安装TensorFlow、不重装torch、不为大模型默认启用全量histogram或graph。
统计结论交给 [results-analysis](../results-analysis/SKILL.md)，异常定位交给 [debug](../debug/SKILL.md)。

## 找到真实事件

- 查看冻结配置：`tensorboard_dir` 优先于 `TENSORBOARD_DIR`，配置根下追加 `run_name`；
  未配置根目录时为运行目录下 `tensorboard/`。
- 集群写 `/job_tboard/<run_name>/`；平台页面路径是否对应须实际核对，不硬编码job ID。
- 只有全局rank0写事件。缺少dashboard先查事件是否存在、实际tag、写入进度和目录挂载；
  不创建空目录后就声称展示成功，也不重启正在运行的训练。
- 找不到event、事件为空或所需tag缺失时，直接使用同run的原始日志继续分析，
  不将缺少TensorBoard当作阻塞，也不要求重训或开启writer来补历史数据。

```bash
tensorboard --inspect --logdir "$RUN_EVENT_DIR"
tensorboard --logdir "$EVENT_PARENT" --host 127.0.0.1 --port 16006
```

启动服务须属于用户请求，并先检查端口；多模型用独立run子目录或 `--logdir_spec`。
默认localhost，不擅自暴露公网。已有event文件只读，不重写step、不合成未记录的点。

## 读取曲线

- 用 `EventAccumulator`，`size_guidance={"scalars": 0, "tensors": 0}`，
  `Reload()` 后枚举 `Tags()`；读取原始 `step/wall_time/value`，避免默认抽样容量截断。
- 本项目writer产生simple scalar：关注 `train/loss*`、`validation/loss*`、
  `optim/lr`、`optim/grad_norm`、`performance/*`、`memory/*`；
  EEF8细分项以实际tag为准，不假设所有run都有。
- 若tag只在 `tensors`，先确认是标量，再用TensorBoard的 `tensor_util.make_ndarray` 解码；
  text/config、图像和histogram不能当scalar求平均。
- 读取完整run目录，保留session/resume的purge语义。发现同step重复、回退或事件截断时，
  记录选取策略和缺失区间，不悄悄混入重启前的失效曲线。
- 核对同run的 `log.jsonl`、`validation.jsonl` 和配置；稀疏日志点不能冒充每一步。
  `performance/sec_per_step` 为累计训练均值，`last_step_seconds` 为当步，
  启动、validation和checkpoint耗时分别统计，以该版本实现为准。

## 输出

默认展示1000训练step尾随滑动均值与末10k放大，稀疏验证保留原始点并显示3次检查尾随均值；
窗口统计仍用原始观测。比较前先对齐step/样本量/时间轴及loss口径。
输出按 [results-analysis](../results-analysis/SKILL.md) 的一次训练一份规范；
默认不导出CSV，不以噪声原始曲线替代末段下降幅度分析，
不把event文件搬进Git，不因缺少指标修改在跑任务。依赖缺失时说明缺项，
按用户授权补充项目TensorBoard依赖，不直接安装另一套训练环境。

## 没有事件时使用日志

读取 `config.json`、`result.json`、`log.jsonl` 和 `validation.jsonl`；
CSV仅在该run确实使用CSV记录时读取。保留原始step、字段与缺失区间，
说明各曲线来自event还是log；两者覆盖同一步时核对口径，不重复计入。
先检查有限数值、单调step、重复/续训记录和实际记录频率，再画曲线和统计窗口。
没有记录的step不补成观测值，缺少验证日志不能用训练loss代替。
默认保留完整配置、原始JSONL和必要PNG/核心统计，不额外导出CSV；除非用户要求，不启动TensorBoard服务、
不把日志重新编码成假冒的原训练event。统计和结论仍交给 `results-analysis`。
