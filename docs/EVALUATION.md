# 评测入口

评测代码和使用说明统一维护在 [`evaluation/`](../evaluation/README.md)，不在此重复 benchmark 表、机器路径或临时诊断过程。

| 路线 | 入口与说明 | 当前边界 |
|---|---|---|
| 通用 VQA | [`evaluation/vqa/README.md`](../evaluation/vqa/README.md) | 11 项真实单图评测集；VQAv2 仅固定 n1000，数据默认读自己的 bucket |
| RoboTwin 仿真 | [`evaluation/README.md`](../evaluation/README.md) | 模型服务、环境桥接和成功率汇总已适配，尚无真实闭环成绩 |

```bash
python -m evaluation.vqa.run --bench all \
  --checkpoint /models/uflow/checkpoint.pt \
  --result-root /platform/export/output/vqa --dry-run
```

去掉 `--dry-run` 才执行评测。原生 checkpoint 与官方 JUICE 导出权重使用不同推理协议，不得混用。

## 结果与验收

- 结果放 Git 忽略的 `evaluation/.result/`，或显式指定集群可导出的可写目录；bucket 只读。
- 真实成绩必须附模型、数据版本、推理参数、完整逐条收据和完成标记。
- CPU 回归、容器短测、训练 loss 下降都不能替代任务成绩；数据隔离见 [训练数据台账](../data/TRAINING_DATASETS.md)。
- 自训与官方 VQAv2 实测及官方全套进度说明统一见 VQA 手册，不重复维护多份结果表。
- `scripts/eval/` 中的旧导出、图像生成与规划工具仅保留兼容，不属于当前原生评测主线；本轮不新增 CLIPScore。

训练性能见 [性能报告](../TRAINING_PERFORMANCE.md)，第三方许可见 [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md)。
