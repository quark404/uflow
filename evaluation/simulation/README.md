# 仿真评测框架与扩展规范

模型推理服务（`deployment/model_server/`）与仿真环境进程严格分离；仿真环境负责环境推进与官方成功判定，动作与 `state` 必须严格绑定训练来源及固定归一化统计。评测结果默认写入 Git 忽略的 `evaluation/.result/<env>/<run-name>/`（严禁写入只读 bucket）。

> **架构纪律：** 每个仿真基准仅维护**唯一标准执行链路**，禁止在同一目录保留新旧两套并行驱动或向后兼容转发层（Compatibility wrappers）。

---

## 1. 目标目录布局（模块化架构）

对齐 `evaluation/vqa/` 的插件化设计，按“通用抽象引擎”与“独立环境插件”分层；环境专有脚本、配置与驱动全部内聚在各自 `benchmarks/<env>/` 目录下：

```text
evaluation/simulation/
├── core/                           # 环境无关的通用契约与汇总引擎
│   ├── base.py                     # BaseSimEnv / PolicyClient 抽象基类与通信契约
│   ├── metrics.py                  # 统一逐回合成功率与分场景汇总统计
│   └── report.py                   # 标准 JSON / Markdown 评测报告生成器
├── benchmarks/                     # 独立仿真基准（一个环境一个内聚目录）
│   ├── robotwin2/                  # RoboTwin 2.0 完整实现
│   │   ├── run.py                  # 唯一标准运行与多进程调度入口
│   │   ├── adapter.py              # 模型服务通信、观测编码与动作反归一化适配
│   │   ├── kinematics.py           # EEF7 / EEF8 与关节 IK 转换（原 eef7.py）
│   │   ├── seeds.py                # 固定 seed 清单生成、分片与回合控制
│   │   ├── launcher.py、driver.py  # 本地容器与内部运行时桥接
│   │   ├── prepare.py、expert.py、policy.py  # 筛选与固定 seed 策略回合
│   │   ├── embodiment.py、collision.py       # 机器人资源与碰撞处理
│   │   ├── config.yaml、historical_1000.json  # 配置与历史固定清单
│   │   └── README.md               # RoboTwin 2.0 依赖、协议与启动说明
│   ├── robodojo/                   # RoboDojo 仿真实现
│   │   ├── run.py                  # 标准桥接运行入口
│   │   ├── adapter.py              # XPolicyLab 策略通信与动作映射
│   │   └── README.md               # RoboDojo 依赖与协议说明
│   └── libero/                     # LIBERO 仿真实现
│       ├── run.py                  # 标准评测入口
│       ├── adapter.py              # 单相机与 7D delta 动作适配
│       └── README.md               # LIBERO 依赖与协议说明
├── analysis/                       # 离线轨迹与动作分布诊断工具（非运行必需）
└── README.md                       # 本架构与重构规范
```

- **外部关联模块（不在此目录重复维护）：**
  - 模型推理服务：`deployment/model_server/`
  - RoboTwin 集群分布式调度：`deployment/5090/robotwin2_cluster_test/`（同时服务 5090 与 H20，见 `.agent/instructions/evaluation.md`）
  - 仿真回归测试：统一存放于 `tests/evaluation/simulation/`（不在 `evaluation/` 内另设 `tests/` 目录）。

---

## 2. 已接入的仿真基准

| Benchmark | 目录入口 | 动作与观测契约 | 当前状态 |
| :--- | :--- | :--- | :--- |
| **RoboTwin 2.0** | `benchmarks/robotwin2/` | 双臂 `joint` / `EEF7` / `EEF8` + 固定 seed 列表 | 已上线，支持本地单机与集群分布式评估 |
| **RoboDojo** | `benchmarks/robodojo/` | XPolicyLab 策略桥接协议 | 仿真闭环已打通，待接入验收模型 |
| **LIBERO** | `benchmarks/libero/` | 单相机观测 + 7D delta 动作 | 适配与运行入口已实现，真实环境待验收 |

---

## 3. 运行入口与输出契约

### 标准启动方式
每个环境均通过统一的模块入口启动（具体环境依赖与参数见各子目录 `README.md`）。RoboTwin 本地运行前需先启动独立模型服务；集群一键入口见 [集群说明](../../deployment/5090/robotwin2_cluster_test/README.md)：

```bash
# 示例：启动 RoboTwin 2.0 本地评测
python -m evaluation.simulation.benchmarks.robotwin2.run \
  --sim-gpu <仿真卡> --prepared-seeds evaluation/simulation/benchmarks/robotwin2/historical_1000.json \
  --result-root evaluation/.result/robotwin/<新运行名> \
  --tasks adjust_bottle --modes demo_clean --episodes 1
```

### 输出与协议纪律
- **契约一致性：** 推理时的表示转换（`joint`/`EEF7`/`EEF8`）、归一化参数与 `state` 维度必须严格读取 checkpoint 绑定的契约，禁止在评测脚本中硬编码覆盖。
- **结果落盘：** 默认写入 `evaluation/.result/<benchmark>/<run-name>/`。RoboTwin 集群控制器生成 `summary.json`、`summary.md`、`tasks.csv`；本地逐回合输出见各环境说明，视频不保证可用；严禁将运行日志或临时产物写入源码树。

---

## 4. 扩展与重构规范（给开发与 Agent 的标准）

1. **彻底清理双轨与废弃代码：**
   - 重构时直接删除历史兼容脚本（如旧版 `robotwin2_cached_driver.py`、冗余的 `smoke_driver` 重复实现及散落的 `scripts/` 转发入口），确保每个环境只有**一套干净、唯一的执行主干**。
   - 同步更新集群调度器（`deployment/5090/robotwin2_cluster_test/`）与本地调用方的 import 路径，不留兼容转发垫片。
2. **新增仿真环境 SOP：**
   - 在 `evaluation/simulation/benchmarks/<new_env>/` 下创建独立目录，包含 `run.py`、`adapter.py`、默认配置及 `README.md`。
   - 遵守 `core/base.py` 的结构化接口，复用 `core/metrics.py` 进行成功率和异常统计（严格区分系统运行崩溃与策略任务失败）。
3. **测试与防御性代码约束（参考 `.agent/instructions/engineering.md` & `testing.md`）：**
   - 剥离内部函数冗余的 `raise ValueError` 与自定义路径哈希校验，仅在外部配置/通信边界做一次性校验。
   - 纯 Python 适配逻辑（动作反归一化、坐标转换、指标汇总）的单元测试统一归档在 `tests/evaluation/simulation/`，与重型仿真器运行时解耦。