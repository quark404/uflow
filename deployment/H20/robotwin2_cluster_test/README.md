# H20 RoboTwin 环境预检和单条闭环

此目录仅用于集群测试，不改模型、动作契约或仿真实现。提交入口均使用 AIDI SDK，
在廊坊 `project-h20-robot-lab-acloud-langfang` 的私有目录冻结源码；预检和单条闭环
申请单节点两卡，五路并发测试申请单卡。
镜像是 `docker.hobot.cc/imagesys/starvla-robotwin:20260806`：提交前向镜像仓库核对其
manifest digest；平台不接受本镜像的 `@sha256:` 写法。标签仍有提交后变化的风险。
不要打印或复制平台自动生成的 shell 启动日志：其中可能包含凭据。

- `submit_probe.py`：两卡 CUDA、SAPIEN 离屏渲染、依赖、模型输入、checkpoint 路径和
  `/job_data` 可写性检查；不是评测。`CUDA_VISIBLE_DEVICES` 不证明 Vulkan 使用哪张卡。
- `stage_checkpoint.py`：仅在明确获准后，将历史 checkpoint 复制到 `robot_lab/users/yaoting.huang-labs/`
  下**全新目录**；边复制计算源 SHA-256，完整回读目标后比对 SHA-256 和大小。复制/校验
  未完成或报错时该目标不可使用；保留原始文件，不覆盖已有对象。私有收据放 bucket 外。
- `submit_smoke.py`：要求有验证通过的复制收据，提交单条闭环。作业内再次校验 checkpoint
  SHA-256，GPU 0 跑模型服务，仿真进程设置 `CUDA_VISIBLE_DEVICES=1`；Vulkan 映射仍待核实。
  使用 `adjust_bottle/demo_clean`、seed 100001、model 权重、20 步、horizon 16、历史固定
  英文指令和实验性 short-path fallback；单条成功或失败均不能作为完整 benchmark 成绩。
  新版 simulation 代码相对历史源码有变化，因此不是逐版本完全相同的复现。
- `submit_after_copy.py`：可等待当前复制进程完成并验证收据，然后最多提交一次单条作业；
  它只在守护进程仍存活时有效。检查其状态与已有任务后才能手动重试，禁止重复提交。
- `monitor_smoke.py`：只读取平台作业状态及明确列出的 JSON 收据，不读取 shell 日志。
  `/job_data` 在该次预检中可通过平台输出目录读回，但长期保留策略仍未验证。

示例（提交命令会实际占用两卡；先确认用户授权和目标队列无重复任务）：

```bash
# 复制前确认目标目录全新，且明确获准向个人 bucket 发布
python -B deployment/H20/robotwin2_cluster_test/stage_checkpoint.py \
  --new-directory /horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-training/<new-name> \
  --receipt /path/to/private/new-copy-receipt.json
# 此命令仅在复制和双端校验成功、没有重复活动作业时使用
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  python -B deployment/H20/robotwin2_cluster_test/submit_smoke.py \
  --directory /path/to/private/new-submission --checkpoint-receipt /path/to/private/new-copy-receipt.json
# 使用提交回执查询状态；作业成功也必须检查单条指标和错误收据
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  python -B deployment/H20/robotwin2_cluster_test/monitor_smoke.py \
  --receipt /path/to/private/new-submission/accepted_job.json
```

全量 50 任务 × 100 seed × 两场景为 10,000 回合；此处**未提交全量任务**。
需先验证真实闭环、两卡渲染分配、各任务超时、逐 seed 故障隔离、断点恢复及结果持久化。
训练域需依据 checkpoint 数据记录判定，不能仅凭目录名或评测场景标记 clean2clean。

## 单卡五路并发验证

- `submit_parallel_after_smoke.py` 等待单条闭环完成，检查 checkpoint 的 SHA-256、策略的
  `model/20 steps/robotwin2_0` 元数据、`adjust_bottle/demo_clean` 固定 seed 100001 和
  `status/metrics`，不要求 episode 成功；仅条件满足才调用一次 `submit_parallel5.py`。
  单条失败、超时或作业提交结果含糊不会重复提交。运行中的等待进程不是作业调度器，
  机器重启后需要人工检查状态、活动任务及提交目录，不得盲目重复提交。
- `submit_parallel5.py` 从单条测试的私有冻结源码再复制新快照，申请 **1 GPU**，使用同一
  checkpoint，启动 `run_parallel5.py`：5 个独立模型服务及 5 个仿真实例，独立端口、目录、
  日志和 seed 100001/100002/100005/100006/100008；不重试、不替换 seed。全服务就绪后
  同时开始，记录真实客户端时间重叠、逐次成功/执行错误、显存采样。5 条都执行完成且
  实际有 5 个客户端重叠才算并发能力通过，单个任务失败不等同于执行错误。
- 启动前还需将默认 SAPIEN 渲染器和已分配 CUDA 卡的 PCI 地址与 GPU UUID 对齐；如不能
  证明在同一张卡上，直接停止，避免误用别人的设备。5 份模型可能显存不足；这个测试
  不自动降并发或改成共享模型服务。显存采样并非精确瞬时峰值。
- `monitor_parallel5.py --receipt <accepted_job.json>` 只查询作业状态、计划和安全 JSON
  结果，不读取 shell 日志。输出长期持久性尚未验证。**未自动提交全量 50×100×2**；
  需先确认真实五路并发、结果持久化、失败隔离和全任务配置，再考虑两卡各五路。
- `watch_parallel5_result.py` 仅抓取并核对最终 `parallel5_summary.json`，复制到新的私有
  JFS 结果收据以减小 `/job_data` 生命周期不明的风险；它不复制视频、完整日志或逐 seed
  轨迹，不能代替完整评测输出的持久化方案。收据缺失和监控超时均不代表测试通过。

## 两卡、每卡五路全量作业（2026-11-16）

`submit_cluster_full.py` 将完整 50 任务 × 100 个固定 seed × 两个评测场景分为两个
各申请 1 GPU 的作业，每个作业 5 个独立模型服务和客户端 worker；每 worker 计划 1,000
回合。seed offset 对 10 取模来分片，不重复、不重试、不替换 seed。使用历史 checkpoint、
`model/20 steps/robotwin2_0/horizon 16` 以及历史实验性 short-path fallback；多任务不能复用
adjust_bottle 的固定英文指令，所以使用当前 suite 的 auto 指令（clean seen，randomized
unseen）。不开视频和动作 trace，避免全量结果规模过大。训练域未知，不能标榜为
clean2clean 或 clean2random，也不能称作未修改的官方协议。

两个作业提交后先等待个人 bucket 下新的校验收据，逐作业重新对 checkpoint 求 SHA-256；
随后核对 SAPIEN 默认渲染 PCI 与分配的唯一 CUDA 卡相同，启动 5 个服务。仅当平台调度并
实际启动了两个作业及 10 个 worker 时才是真正的两卡 10 路。任务失败和执行错误分开
记录；作业最大 10080 分钟，不保证能完成全量。结果写 `/job_data/uflow/<job>/`，平台
长期保留策略仍未验证。`capture_cluster_full.py` 通过平台输出接口将各 worker 的完整
JSONL episode 收据增量保存到新的私有 JFS 目录；`summarize_cluster_full.py` 对这些收据
按任务/场景汇总，仅当计划的 seed 全部执行完成且无执行错误时才输出对应成功率。
后台采集进程或输出接口可能中断，收据采集不等同于视频和全部日志持久化。

状态查询（只读取安全 JSON，不读可能含凭据的平台 shell 日志）：

```bash
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  /home/users/yaoting.huang-labs/miniconda3/envs/juice/bin/python -B \
  deployment/H20/robotwin2_cluster_test/monitor_cluster_full.py \
  --directory /jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/cluster-submissions/robotwin2-h20-full10-20261116-2000
```

2026-11-16：上述两次全量作业在启动服务和仿真前失败，未完成任何回合。
PyTorch 返回不带 `GPU-` 前缀的 UUID，原设备检查直接将它传给 `nvidia-smi` 导致退出码 6；
现在 GPU PCI 校验和显存采样均使用带前缀的 UUID，仍要求渲染、CUDA 和分配 GPU 的
PCI 地址相符才启动 worker。修复已通过本地及目标镜像单元测试，尚未经过集群实际验证；
旧作业与其冻结快照不变，新的尝试须重新冻结源码并检查活动作业。
