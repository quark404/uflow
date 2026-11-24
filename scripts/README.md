# CLI 入口脚本规范（`scripts/`）

`scripts/` 存放整个项目可复用的命令行（CLI）入口脚本，作为外部调度与内部核心库 `juice/` 之间的**薄封装层（Thin Wrapper）**。

## 1. 生产入口

| 路径 | 用途 |
| :--- | :--- |
| `train/train.py` | 本地和集群共用训练入口：`python -m scripts.train.train` → `juice.training.engine.train`。 |
| `train/prepare_trajectory_cache.py` | CPU 预构建轨迹任务缓存。 |
| `data/trajectory/` | `bundle.py` 构建及验收源与集合，`publish.py` 发布轨迹元数据。Clean2500 的 `convert_robotwin_clean.py` / `publish_robotwin_clean.py` 走可发布的 LMDB 路径；`bundle.py index-raw` 调 `index_robotwin_clean_raw.py` 直接索引原始视频。两条路径并存。 |
| `data/vqa/` | 原生图文数据转换、LMDB 去重、验收及不可变发布；下载及材料化工具见 `pretrain/`、`video/`。 |
| `inference/` | 单样本问答、文生图、规划及规划导出；正式 Benchmark 使用 [`evaluation/vqa/`](../evaluation/vqa/README.md) 或 [`evaluation/simulation/`](../evaluation/simulation/README.md)。 |

## 2. 轨迹与 VQA 质检诊断

- 轨迹：`data/trajectory/status.py` 查目录和 Catalog 就绪情况，`check_sources.py` 验收源，`check_joints.py` 质检关节，`inspect.py` 查 episode，`data/trajectory_tasks/inspect.py` 看任务窗口和预览。`eval/trajectory_mae.py` 是留出窗口的离线动作误差诊断，不替代闭环仿真。
- VQA：`data/vqa/check_dataset.py` 检查已注册媒体，`check_loading.py` 验证训练读取，`audit.py` 抽样查 LMDB，`collection_inventory.py` 汇总集合清单。

## 3. 上游研究复现（Legacy）

- `eval/build_vqa_probes.py`、`eval/run_vqa.py`、`eval/score_vqa.py` 已由 `evaluation/vqa/` 取代，仅保留历史建题、分片 RNG 和收据协议。新结果不要混用两套收据。
- `eval/vqav2_testdev_submission.py` 是**独立的 EvalAI 导出工具**：把 VQAv2 test-dev 答案转换为提交格式，不用真值，不是已弃用评分器。
- `eval/{run_jmaze,run_vsp,generate_t2i_bench}.py`、`train/train_task_head.py` 用于上游研究复现，不是现代 VQA 或机器人仿真提交入口。
- 既有 WebDataset 流程保留 `data/make_manifests.py` 和 `data/vqa/packing/` 下的 Cambrian、提示词 Caption 打包及标注适配工具；新数据走 LMDB 转换链。

## 4. 开发与边界纪律（参考 `.agent/instructions/engineering.md`）

- **薄脚本原则（Thin CLI）：** 脚本只负责命令行参数解析、配置加载与边界一次性校验；所有核心算法、数据解析、模型前向与训练循环必须沉淀在 `juice/` 对应子包中，严禁把核心业务逻辑写死在脚本里。
- **硬件解耦：** `scripts/` 保持平台无关，**严禁**在此硬编码特定集群（H20 / 5090）的 GPU 拓扑、挂载路径或镜像配置（硬件与提交逻辑统一归入 `deployment/`）。
- **禁止堆放临时脚本：** 调试或一次性实验脚本严禁留在 `scripts/` 或仓库根目录。
