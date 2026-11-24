# 回归测试与治理规范

测试按被测模块分层归档，**严禁**在 `tests/` 下存放训练脚本、临时调试文件、真实 benchmark 运行结果或大规模数据副本。完整执行规范见 [.agent 测试规范](../.agent/instructions/testing.md) 与 [工程标准](../.agent/instructions/engineering.md)。

## 1. 目录结构与覆盖范围

| 目录 | 覆盖范围 |
| :--- | :--- |
| `model/` | MM-RiT 骨干、动作布局与 padding、采样器及输出 head |
| `dataloader/common/` | LMDB 基础读写、离线索引加载与分布式准备 |
| `dataloader/vqa/` | VQA / Caption adapter、画布过滤与流式读取 |
| `dataloader/trajectory/` | ABC / HWM / RoboTwin 读取、任务窗口、时间对齐、归一化与 state 契约 |
| `training/` | Flow Matching loss、多域混训归约、固定验证隔离、AdamW / EMA 与 checkpoint |
| `deployment/{h20,gpu5090}/` | 离线平台提交封装、只读挂载路径与硬件配置约束 |
| `evaluation/{vqa,simulation}/` | 评测指标计分协议、动作反转换与仿真执行边界 |
| `tools/data/` | 数据转换、去重索引构建与发布准入检查 |
| `helpers/`、`fixtures/` | 共享轻量级合成假数据与保留的 FK 数值对照基准 |

## 2. 运行命令

在仓库根目录执行。两档默认均为 CPU 离线运行，不提交集群任务。真实资产回归需显式开启：

```bash
# 本地迭代：不运行多 rank Gloo、torchrun 及重型子进程集成
make test-fast

# 验收：完整离线回归，含本机多进程集成
make test
make test-data
make test-training
make test-evaluation

# 单模块 CPU 离线调试示例
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -m unittest tests.training.test_training_validation -q
```

- **Discovery 规范：** 全量测试基于 `unittest discover -s tests -t .`，所有测试子目录**必须保留 `__init__.py`**，防止重构后漏跑子目录用例。
- **快测分层：** `test-fast` 从同一发现结果中排除 `tests/helpers/fast_suite.py` 列出的进程集成。排除数单独打印，不计为 `skipped`；轻量 CLI 子进程仍运行。新增多 rank 或重型子进程测试时同步更新清单。
- **URDF 资产测试：** `UFLOW_RUN_PINNED_URDF_TESTS=1` 启用 HWM 固定版本 URDF 回归；须准备好源码绑定的只读资产。`UFLOW_ROBOTWIN_EEF_URDF=/path/to/training.urdf` 启用真实 RoboTwin FK/IK 回归，模拟器链路对照另需安装 RoboTwin 资产。默认不探测这两组生产路径，纯数学、输入验证和序列化用例照常运行。
- **Mock 优先：** 单元测试使用内存假数据或 `helpers/` 轻量 fixture；需要 CUDA、真实 tokenizer 或平台 SDK 的检查必须显式隔离（注意：`skip` 不等于测试通过）。

## 3. 编写纪律：禁止防御性样板与碎片文件

Agent 新增或修改测试时，必须遵守以下反膨胀红线：

- **禁止为“过度防御”写测试：** 内部模块默认信任已通过入口校验的数据契约。**严禁**为内部私有函数批量编写测试 `assertRaises(ValueError / TypeError)`、`None` 判空或冗余张量形状守卫的用例，**严禁**编写自定义文件内容哈希/指纹校验测试。
- **拒绝碎片化补丁文件：** 修复 Bug 或新增功能时，直接将回归用例补充进对应模块的**现有主测试文件**（如 `test_<module>.py`）；**严禁**新建 `test_xxx_fix.py`、`test_xxx_edge.py`、`test_xxx_v2.py` 等一次性碎片文件。
- **时间戳标记：** 每个新建或修改的 `test_*.py` 必须在顶部模块 docstring 中记录 `Last modified: YYYY-MM-DD`（仅代表修改日期，不代表最后运行日期；未标记的旧文件通过 `git log --follow -- <文件>` 追溯）。

## 4. 定期清理与瘦身规范（Periodic Cleanup）

定期对 `tests/` 执行瘦身审计，保持测试套件快速、聚焦且无冗余：

1. **直接删除（Delete）：**
   - 针对已废弃/删除接口的测试，或专门验证已清理的内部防御性报错/自定义哈希逻辑的无效测试。
   - 临时 debug 遗留文件（如 `test_tmp_*.py`）或未被任何入口调用且无核心契约价值的孤儿脚本。
   - 与核心主测试文件完全重复覆盖的冗余用例。
2. **合并归档（Merge）：**
   - 将同一被测模块下分散在多个补丁文件中的有效用例合并至单一主测试文件中，删除空壳文件。
3. **严格保留（Keep）：**
   - 核心算法与物理契约测试（动作表示与 FK 数值对照、固定归一化边界、时间因果对齐、`train/val` 严格隔离、混训 loss 归约及 checkpoint 加载兼容性）**无论修改日期多早均须保留**，严禁通过删除失败测试来掩盖代码缺陷。
