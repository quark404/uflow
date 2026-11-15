# TensorBoard 指标

入口和配方见 [5090训练](README.md)，共用写入器为
`juice/training/monitoring/tensorboard.py`。只维护标签解释，不复制每轮测试日志。

## 显示设置

- 集群事件写 `/job_tboard/<run_name>/`；平台文件浏览对应 `tboardlog/`，不是训练output。
- 提交凭据保持umask077；训练事件使用可供平台读取的目录755/文件644。
- rank0写入并flush启动标量和`run/config`；启动检查结束关闭writer后再创建数据worker，
  避免后台写线程跨fork。只有event文件、不含数据不能证明页面可显示。
- 每个点对应记录的optimizer step；日志间隔、验证间隔和最终保存以当次`run/config`为准。
- resume保留checkpoint步，START标记隐藏之后废弃点；不删除历史event文件。
  同秒重建writer有时间戳排序保护，不增加每step开销。

```bash
tensorboard --logdir /job_tboard --samples_per_plugin scalars=100000
```

记录中的TensorBoard2.21服务不使用`scalars=0`（HTTP后端会返回空曲线）；
默认抽样展示不等于event丢点。历史事件与当前配置不可混为同一组参数。

## 常看曲线

| 标签 | 含义 |
|---|---|
| `train/loss`、`train/loss_V`、`train/loss_L`、`train/loss_A` | 训练总loss与模态误差 |
| `train/loss_task_*` | 各实际出现任务的loss，不给未启用目标伪造零值 |
| `validation/loss` | 按当前配置域权重合成的固定留出loss |
| `validation/image_text/loss`、`loss_V`、`loss_L`、`loss_task_*` | 流式VQA+caption验证，旧键名为兼容保留 |
| `validation/vqa/loss` | 旧仅QA验证域的兼容标签，不代表新图文只有VQA |
| `validation/trajectory/loss`、`loss_task_*` | 固定轨迹窗口验证 |
| `validation/trajectory/loss_A_native` | 真实动作维误差，与包含padding的总动作误差区分 |
| `validation/seconds` | 本次完整验证耗时 |
| `startup/writer_ready`、`run/config` | 写入器状态与真实运行配置 |

优化/性能、文本与采样诊断标签以写入器映射和实际事件为准，不另维护一份字段全集。
EEF8额外通道指标见 [RoboTwin](../../data/trajectory/robotwin.md)。
Flow loss不等于VQA正确率或仿真成功率；训练与验证归约口径也不应直接混比绝对值。

## 空白页面排查

1. 核对平台logdir实际指向、event是否包含标量、目录和文件权限。
2. 核对run/config、JSONL与event点数、验证step及固定划分fingerprint。
3. 用实际TensorBoard HTTP后端读取曲线，再检查平台接口；本机回放不证明平台页面可读。
4. 不通过改训练loss、伪造step0曲线或重写历史日志解决显示问题。

已保留启动、恢复、同秒排序、HTTP读取和JSONL对齐的CPU回归；
真实事件检查通过不等于当前平台页面已验收。测试在 `tests/training/test_tensorboard_logging.py`。
