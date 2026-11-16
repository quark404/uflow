# 5090 AIDC RoboTwin 评测

本目录只维护 5090 集群评测、收据采集和汇总。通用任务定义、场景含义和评测限制见
[仿真评测说明](../../../evaluation/simulation/README.md)。不要修改正在运行任务的冻结源码、
历史输出或已有 bucket 对象；提交、停止或重启集群任务均需用户明确授权。

## 本次评测配置

- 队列：`project-5090-horizon-labs-aidc`（`hcloud`）；镜像：
  `docker.hobot.cc/imagesys/starvla-robotwin:20260806`，提交时核对镜像摘要。
- 8 个单卡作业，每卡 4 个仿真 worker；每卡共享一个模型，推理串行处理、各 worker
  使用独立随机数流。启动时核对 CUDA GPU 和 SAPIEN Vulkan 渲染设备的一致性。
- 50 个任务 × `demo_clean` / `demo_randomized` × 每组 10 个固定 seed，计划共
  **1000 回合**。这不是通用入口默认的每任务每场景 100 回合全量协议。
  每个 `(场景, 任务, seed)` 只安排一次；不同任务或场景允许使用相同的数字 seed。
- 使用同一个个人 bucket checkpoint：
  `/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-training/robotwin2-cosine15k-20261116-1938/checkpoint_015000.pt`，
  SHA-256 为 `4601f22da5bc074809cda7624584c199f18ea933dbbf5245c7b805d807b24c90`。
  权重 `model`、推理 20 steps、归一化键 `robotwin2_0`、执行 horizon 16、指令 `auto`；
  不保存视频和 action trace。
- 启用历史实验性 short-path fallback；checkpoint 的训练域未知，因此不能直接称作
  clean2clean / clean2random，也不是完全未修改的官方协议。四路仍有 OOM 风险。

当前四路续跑从旧五路批次的 **45 个已完成回合**接续，排除这些完成项，剩余 955 项
按原计划重新分片。中断和执行错误须核对回执后才能补测，不能简单地换 seed 或重复
已完成项。四路运行时不自动重试执行错误或替换 seed。

## 查看当前批次

以下路径是 2026-11-16 四路续跑的提交目录和已有采集目录；在仓库根目录执行：

```bash
P=/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/cluster-submissions/robotwin2-5090-aidc-resume4-20261116-220130
PY=/home/users/yaoting.huang-labs/miniconda3/envs/juice/bin/python

# 查看集群作业和 worker 状态；运行中不等于回合已完成
"$PY" -B deployment/5090/robotwin2_cluster_test/monitor_cluster_full.py --directory "$P"

# 读取现有采集目录，合并旧批次已完成回合和四路续跑收据
"$PY" -B deployment/5090/robotwin2_cluster_test/summarize_cluster_full.py \
  --submission "$P" --capture "$P-captured"
```

采集器约每 120 秒刷新一次，汇总可能落后于集群实时状态。输出中 `completed` 是有
成功/失败判定的回合数，`successes` 是成功数；`execution_errors` 和 `missing` 不作为
任务失败。进度参考可计算 `successes / completed`，但应标注为**阶段性成功率**和样本数；
任一计划回合缺失或执行出错时，正式 `success_rate` / `overall_success_rate` 为 `null`，
不能当作完整 benchmark 成绩。

若需为另一批次启动采集，`capture_cluster_full.py --submission <提交目录> --capture
<新的私有JFS目录>` 要求采集目录不存在；不要对当前已有采集目录重复启动。`/job_data`
长期保留策略尚未验证。只查看应用生成的状态、收据和必要日志，不要读取或复制可能
包含凭据的平台自动 shell 启动日志。

## 五路到四路续跑

`submit_cluster_full.py` 是针对旧五路批次的续跑入口，必须先取得用户授权，且旧作业
全部停止、已取得停止前后的完整收据和中断回合证据。先使用 `--preflight-only` 检查：

```bash
"$PY" -B deployment/5090/robotwin2_cluster_test/submit_cluster_full.py \
  --directory <新的私有JFS提交目录> --resume-submission <旧五路提交目录> \
  --switch-capture <停止前后收据目录> --preflight-only
```

预检核对旧快照、固定 seed 清单、checkpoint、旧作业状态和执行错误日志，并拒绝有未入账
完成标记的中断回合。经授权后去掉 `--preflight-only` 才会提交；源码复制到新冻结快照，
不覆盖原批次。当前入口依赖旧五路批次，不是任意四路任务的通用续跑工具；提交失败或状态
不明确时先检查活动作业和回执，不要盲目重复提交。
