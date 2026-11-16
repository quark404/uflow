# 5090 当前基线

图文协议为 `language_protocol: pre`：128文本槽、12答案窗、联合QA编码、
question-only条件及PAD-tail监督；caption保留三任务。
具体契约见 [V/L对齐](LANGUAGE_ALIGNMENT.md)，入口见 [部署说明](../README.md)。

## 保留的设置

| 项目 | 设置 |
|---|---|
| micro | 新启动统一8；accum按目标batch配置，global batch=GPU×micro×accum |
| batch4096 | 32卡×micro8×accum16 |
| 轨迹显存 | `trajectory_checkpoint_every=2`，仅重算每第二个轨迹联合块 |
| 计算 / 通信 | 主模型compile、BF16梯度通信、gradient bucket view、auto SDPA |
| 数据 | 图文worker tokenize与文本合批；ABC轨迹batched，RoboTwin入口仍为parallel读取 |
| 初始化 | 32 preparation ranks×16 I/O；训练媒体按需从bucket读取 |
| 常规loader | 每GPU每域workers4/prefetch4；小来源按有效容量另配 |
| 正式监控 | 每1,000步固定验证，每5,000步保存；保留所有checkpoint |

轨迹重计算从旧JUICE-Code已验证实现迁移，模型参数、loss、QA编码、动作归一化不变；
图文分支、验证/no-grad不重算。BF16仅压缩通信缓冲，有舍入误差，不改变优化器状态精度。
不默认开启延后指标归约、额外copy stream、EMA缓存、GC freeze或更大worker数。

## 最新实测：2026-11-15

GPU2/3，micro8/accum8/global128，EEF8/no_state，workers2/prefetch4。
使用完整OK-VQA、单片523图BLIP3o Short、Challenge finetune 100条轨迹；
**这是显存与训练链路短测，不是全24图文+19轨迹验收。**

| 指标 | 实测 |
|---|---:|
| 完成步数 / OOM | 200 / 无 |
| 第21–200步平均 / 中位数 | 2.2357 / 1.6753 秒 |
| 峰值allocated / reserved | 28.9110 / 29.0859 GiB |
| 固定验证loss：100 → 200 | 2.37680 → 2.25984 |
| checkpoint / TensorBoard | 100、200均保存；58个scalar tag |

完整结果路径在 [图文进度](../../../data/vqa/progress.yaml) 的 `micro8_checkpoint_test`。
初始化、首轮compile、验证和保存不能混入稳态步时；未测集群网页显示或全量速度。

## 历史依据

以下均为旧图文协议、全V0十源+ABC，不能作为当前扩展配方的精确速度对照。
四卡micro2/accum8/global64，取101–500步跨rank最大步时：

| 设置 | 平均秒/步 | 结论 |
|---|---:|---|
| 同批baseline | 1.4474 | 对照 |
| 轨迹批量读取 | 1.3990 | 保留，单次下降3.35% |
| 延后指标归约 | 1.3942 | 组合无额外收益，关闭 |
| prefetch8 / workers8+prefetch8 | 1.4476 / 1.4512 | 未见收益 |
| pin+copy stream / 视觉合批 | 1.4499 / 1.4382 | 未选 |

旧组合micro2/accum8为1.4258秒；micro4/accum4为0.8479秒。
后者同时增大micro、减少accum，不可把收益归因于开关相加；节点及缓存也未严格隔离。
历史数值/回执仍在原`.output/training_reports/`、`.output/cluster_submit/`，快照和权重不改。

## 当前验收边界

- 全24图文的原生监督去重索引、ALLaVA完整LMDB及19来源生产XYZ表仍未全部就绪。
- 固定验证排除共享图片的全部监督与完整验证episode，不用验证帧拟合XYZ。
- GC和bucket图片读取会出现长尾；不凭一次短测外推40k频率，不启用未经resume验收的freeze。
- 流式worker游标不保证精确续训；短测loss下降不等于VQA准确率或机器人成功率。
- 下一次全量测试使用 [run_full_pretrain_smoke.sh](../run_full_pretrain_smoke.sh)；
  不缩小来源清单，不用测试上下界替代生产统计。
