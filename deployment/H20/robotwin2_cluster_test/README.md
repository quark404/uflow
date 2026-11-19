# H20 RoboTwin 仿真测试

此目录仅保留历史 H20 流程和回执处理代码；其中依赖旧 HWM 原始 seed 驱动的运行/提交脚本不再兼容当前唯一的预筛选评测链，不能用于新作业。新的多任务自动评测使用
[通用 RoboTwin 评测](../../5090/robotwin2_cluster_test/README.md)。不要修改在途作业、
冻结源码或历史结果。

| 入口 | 用途 |
|---|---|
| `submit_probe.py`、`probe.py` | 检查 CUDA、离屏渲染、依赖和存储，不等于评测 |
| `stage_checkpoint.py`、`submit_smoke.py`、`monitor_smoke.py` | 授权发布 checkpoint 后提交并查看单回合闭环 |
| `submit_parallel5.py`、`run_parallel5.py`、`monitor_parallel5.py` | 单卡五路并发实验 |
| `submit_cluster_full.py`、`run_cluster_full.py` | 历史两卡、多任务评测入口 |
| `capture_cluster_full.py`、`summarize_cluster_full.py` | 采集和汇总历史全量作业收据 |
| `submit_after_copy.py`、`submit_parallel_after_smoke.py`、`watch_parallel5_result.py` | 历史串行提交与结果收集工具 |

提交前确认用户授权、队列及在途任务，避免重复提交；checkpoint 只允许在获准后发布到
个人 bucket 的全新路径，已有对象不修改。模型和 SAPIEN 渲染器须验证位于获分配的 GPU。
回合执行错误与任务失败分开统计；单回合或提交成功不代表完整 benchmark 通过。
提交回执放私有目录，不打印可能包含凭据的启动日志。`/job_data` 的长期保留需另行确认。

2026-11-16 的历史全量作业在启动仿真前因 GPU UUID 校验失败；该问题的修复尚未由
同一历史流程完成集群验收，不将其计为成功率结果。
