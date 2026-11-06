# 5090 训练

## 当前配方

以 [V0 配置](configs/v0_local_4gpu_smoke.yaml) 为基线：**十来源全量 VQA+caption 候选池、ABC-130K train、图文流式读取、离线轨迹任务索引**。继承 compile、worker tokenize、T5 文本合批；32 个准备 rank ×16 I/O，随后 4 卡训练，micro=2、accum=8、global batch=64，每 GPU 每数据域 workers=4、prefetch=4。学习率从 `1e-6` warmup 5000 步至 `4e-4`。

- 数据、语言标注、catalog、轨迹任务索引和编码器均从 `/horizon-bucket/robot_lab{,2}/` 读取，不需要 JFS，不复制输入到本地。
- 图文只保留分片描述和小缓冲，按需读取；catalog/任务索引直接从 bucket 顺序读入进程内存，再查询和分发。索引缺失或不匹配直接报错，训练时不重建、不写 bucket。
- V0 基础配置默认每 500 步 validation、每 5000 步保存 checkpoint，5k 至 40k 的里程碑保留。**下面的 500 步验收显式改为每 250 步验证和保存，测试两次周期操作。**
- 模型、优化器和 checkpoint 写入平台 `/job_data/juice_train/<run_name>/`，TensorBoard 写入 `/job_tboard/<run_name>/`；编译缓存使用节点 `/tmp`。输出不写入不支持重命名的 bucket。

## 训练与验证隔离

固定 seed 4242，在准备阶段从十个图文来源各留出 100 张图片，共 1000 张；训练排除对应 `(LMDB directory, image index)` 的**全部 QA/caption**。轨迹留出 100 个 episode，训练排除这些 episode 的**全部任务窗口**，验证每个可用任务取一个窗口，当前共 400 个。

每次启动从相同输入重建同一划分，写入 `validation_split.json`，指纹进入 checkpoint；恢复时划分不同会拒绝加载。不是每轮验证重新抽样，也不是外部官方测试集。跨来源或不同索引复制的同一原图未做内容去重；验证指标是 flow loss，不是官方准确率或机器人成功率。流式 worker 游标和缓冲尚未保存，不能保证精确续训。

## 四卡 500 步验收

[统一入口](v0_cluster_smoke.py) 默认提交到 `project-5090-robot-lab-debug-bcloud-bj`，开启 TensorBoard、固定留出、250/500 步验证和 checkpoint，保留两份 milestone，并每秒记录 GPU 利用率。`--validation-2gpu` 仅保留作本地问题复现对应的 200 步模式，验证间隔 10、保存间隔 100。

当前镜像 Python 3.10 的 SQLite 没有 `deserialize`，必须提供已本地验证的 APSW 3.46.1.0 wheel。提交入口将 wheel 放入冻结代码包，启动时用 `--no-index --no-deps --target "$HOME/runtime"` 离线安装，仅影响本任务；**不下载、不改镜像或全局环境**。依赖和路径检查在 32-rank 准备前完成。检查冻结 collection 的成员路径，不逐个扫描所有样本；分片第一次使用时再核对 marker、文件大小及 bucket 路径边界。

从仓库根目录执行，提交前必须在同一个 shell 清除代理：

```bash
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
/home/users/yaoting.huang-labs/miniconda3/envs/juice/bin/python \
  training_submit/5090/v0_cluster_smoke.py submit \
  --apsw-wheel <已验证的apsw-3.46.1.0-cp310-wheel路径> \
  --directory <新的独立提交目录>
```

提交回执为 `<提交目录>/accepted_job.json`，包含任务 ID、GPU/step/验证保存设置及 wheel SHA256；源码快照在同目录 `source/`。排队、运行和验收通过是不同状态，不能用提交成功代替运行结果。

## 40k 步训练

复用同一入口与 V0 数据/训练实现，`--full-nodes 4` 固定提交到 `project-5090-robot-lab-bcloud-bj`（4 节点 × 8 卡），`--full-nodes 1` 固定提交到 `project-5090-robot-lab-acloud-langfang`（单节点 8 卡）。两版均从头训练 40,000 步、micro=2、accum=8、workers4/prefetch4、warmup5000 至 `4e-4`，对应 global batch 分别为 **512 / 128**，不自动缩放学习率。

每 5000 步对同一固定留出集验证并保存；5000、10000、…、40000 的 **8 份 checkpoint 全部保留**，不互相覆盖或删除。权重输出仍在 `/job_data/juice_train/<run_name>/checkpoints/`，预计共约 160 GB，启动要求输出盘至少 200 GiB 空闲；TensorBoard 仍在 `/job_tboard/<run_name>/`。平台 wall time 设为 7 天，自动重试关闭。

```bash
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
/home/users/yaoting.huang-labs/miniconda3/envs/juice/bin/python \
  training_submit/5090/v0_cluster_smoke.py submit --full-nodes 4 \
  --apsw-wheel <已验证的apsw-wheel路径> --directory <新的独立提交目录>
```

八卡版将 `--full-nodes 4` 改为 `--full-nodes 1`，使用另一个提交目录。四节点版每节点启动 8 rank，共 32 rank 准备后全部参与训练；八卡版先启动 32 个 CPU 准备 rank，再由前 8 rank 训练。四节点不使用单机 loopback 网络限制，沿用 SDK 的主节点地址和节点编号，训练通信交给 NCCL 自动选择。多节点 GPU 采样分别写 `gpu_node0.csv` 至 `gpu_node3.csv`。

2026-11-06 14:17 UTC 已提交，检查时均为 `Queuing`：

| 队列 | 规模 / global batch | 任务 ID |
|---|---|---|
| `project-5090-robot-lab-bcloud-bj` | 4×8 卡 / 512 | `bcloud-bj-zone1-3fc64d4fe6d8` |
| `project-5090-robot-lab-acloud-langfang` | 1×8 卡 / 128 | `acloud-langfang-5ca82b25a2dc` |

回执、最终训练配置及冻结源码分别位于 `.output/cluster_submit/v0_4x8_40k_bcloud_20261106T1417Z/` 和 `.output/cluster_submit/v0_1x8_40k_langfang_20261106T1417Z/`；配置/启动/保留策略相关 20 项测试通过，训练实现与四卡 500 步验收源码一致。

目前的 500 步验收不覆盖 32 卡通信或 warmup 后长期稳定性；不同 world size 的样本曝光量和验证噪声分配不同，不应把两版当作相同数据曝光的严格效果对照。恢复仍不保证 worker 游标级精确续训。

## 已有证据与限制

- 最新四卡 500 步通过，包含两轮验证和两份 checkpoint：稳态 1.355 s/step、GPU 利用率约 62.6%，具体口径见[验收报告](optimization/v0_final_500step_20261106.md)。
- 旧读取版四卡 500 步完成，101–500 步平均 1.465 s/step；当时关闭验证/保存，不能当作数据隔离验收。
- 新读取版本地两卡完成 41 步、4 轮完整验证、最终 checkpoint 加载及 TensorBoard 标量读取，无 OOM；不是跑满 200 步，也未验证周期 checkpoint 保留或真实恢复训练。
- 本地全索引 32-rank 测试：约 1.02 GB 文件读取 5.11 秒，含解析与分发最大 59.87 秒。已修复启动期间 SQLite 小页随机读导致的长等待，不能保证 bucket 图片 I/O 永不抖动；四卡集群结果需单独测量。

详细结论见[优化总结](optimization/README.md)，曲线含义见 [TensorBoard 指标](TENSORBOARD_METRICS.md)，离线任务索引流程见[轨迹数据说明](../../data/trajectory_datasets/README.md)。旧五源配方、单卡脚本不是当前 V0 入口；历史结果及冻结提交快照保留在 `.output/` 原路径，不重写。
