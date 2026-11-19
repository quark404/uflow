# uflow 评测总览（Evaluation）

评测系统严格独立于训练引擎与 `tests/` 单元测试：**VQA 报告答案得分，仿真报告任务成功率，两者独立运行、独立计分、互不混合**。

> **治理红线：**
> - 严禁将回归测试或跨来源连通性 Smoke 测试当作正式 Benchmark 成绩汇报。
> - 历史实验账本、消融分析与可视化图表统一归档至 `docs/.report/<date>/<run-id>/`，不在 `evaluation/` 下堆积报告或源码外产物。

---

## 1. 目录架构

评测模块采用插件化分层设计，各子域的详细实现与扩展规范分别维护在 [VQA 手册](vqa/README.md) 与 [仿真手册](simulation/README.md)：

```text
evaluation/
├── __init__.py
├── outputs.py              # 可写输出路径解析与安全隔离约束
├── vqa/                    # 图像问答与多模态理解评测（见 vqa/README.md）
│   ├── core/               # 通用评测基类、注册中心、推理引擎与基础指标
│   ├── benchmarks/         # 独立 VQA 基准插件（一基准一模块）
│   ├── configs/            # 默认推理与数据源配置
│   ├── analysis/           # 离线多 checkpoint 趋势与诊断工具
│   └── run.py              # VQA 统一 CLI 主入口
├── simulation/             # 机器人仿真环境与策略闭环评测（见 simulation/README.md）
│   ├── core/               # 环境无关的通信基类、成功率汇总与报告生成
│   ├── benchmarks/         # 独立仿真环境插件（robotwin2 / robodojo / libero 等）
│   ├── analysis/           # 离线轨迹与动作分布诊断工具
│   └── README.md
└── .result/                # 运行输出产物（Git 忽略；本地软链至 JFS）
```

- **外部关联模块（不在此目录重复实现）：**
  - **模型推理服务：** `deployment/model_server/`（仿真与模型进程解耦，训练环境不混装仿真器依赖）。
  - **集群分布式调度：** `deployment/5090/robotwin2_cluster_test/`（同时支持 5090 与 H20 队列，见 `.agent/instructions/evaluation.md`）。
  - **单元测试与回归：** 统一存放于仓库顶层 `tests/evaluation/{vqa,simulation}/`（不在 `evaluation/` 内另设 `tests/` 目录）。

---

## 2. 两大评测赛道入口

### A. VQA 多模态理解评测
直接读取 `/horizon-bucket/` 已发布标准化数据（不依赖训练 LMDB 或 JFS 挂载），必须显式指定 `--checkpoint`：

```bash
python -m evaluation.vqa.run \
  --checkpoint /path/to/checkpoint.pt \
  --bench all --weights ema_fast --dry-run
```

- 去掉 `--dry-run` 后执行实际推理与计分；详细 benchmark 清单、采样协议与接入规范见 [VQA 手册](vqa/README.md)。

### B. 机器人仿真闭环评测
采用 **Model Server + 独立仿真环境** 架构，动作表示（`joint` / `EEF7` / `EEF8`）、归一化参数与 `state` 维度必须严格匹配 checkpoint 契约（采样器使用 uflow Euler flow，不因历史字段名改用 DDIM）：

```bash
# 1. 启动独立模型推理服务
python -m deployment.model_server.serve \
  --checkpoint /path/to/checkpoint.pt --unnorm-key robotwin2_0 \
  --weights ema --device cuda --steps 20 --host 127.0.0.1 --port 5694

# 2. 启动对应仿真基准评估（以 RoboTwin 2.0 为例）
python -m evaluation.simulation.benchmarks.robotwin2.run \
  --sim-gpu <仿真卡> --prepared-seeds evaluation/simulation/benchmarks/robotwin2/historical_1000.json \
  --result-root evaluation/.result/robotwin/<新运行名> \
  --tasks adjust_bottle --modes demo_clean --episodes 1
```

- 集群批量评估、固定 seed 续跑与各环境详细协议见 [仿真手册](simulation/README.md) 与 [集群评测说明](../deployment/5090/robotwin2_cluster_test/README.md)。

---

## 3. 输出、计分与扩展原则

- **输出路径与只读红线：** 结果根目录优先级为 `--result-root` > `UFLOW_EVAL_RESULT_ROOT` > `evaluation/.result/`。集群评估须指定可导出的可写盘，**严禁写回 `/horizon-bucket/` 或覆盖历史运行收据**。
- **计分完整性：** 每次运行必须完整记录 checkpoint 路径、数据版本、推理参数、逐条收据与完成标记（`COMPLETED.json`）；系统执行异常（Execution error）与策略任务失败（Task failure）分开统计，未完成或重复/缺失样本的组禁止强行汇总成功率。
- **单一干净架构（拒绝历史双轨）：** 新增或重构评测基准时，严格遵循 `benchmarks/<name>/` 插件规范，**彻底清理旧版兼容转发层（如 `vqa/benchmark/`、`simulation/scripts/`）及内部冗余防御性校验**，同步更新调用方与顶层 `tests/evaluation/` 测试。