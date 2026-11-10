# 5090 V0 训练

## 当前配方

统一入口：[v0_cluster_smoke.py](v0_cluster_smoke.py)，正式版加 `--optimized`。

| 项目 | 设置 |
|---|---|
| 数据 | 十源全量VQA+caption候选池 + ABC-130K train；图文来源等权、图文/轨迹交替 |
| 图文协议 | `language_protocol=pre`；联合QA、干净问题前缀、12槽答案窗、PAD-tail权重0.1 |
| 轨迹任务 | action_policy、goal_prediction、world_model、joint_va、world_model_no_language；任务权重均为1 |
| 读取 | 图文流式LMDB，轨迹离线任务索引；输入只读 `/horizon-bucket/robot_lab{,2}/` |
| 准备与loader | 32准备rank ×16 I/O；每GPU每域workers4、prefetch4 |
| 模型优化 | compile、worker tokenize、文本合批；仅轨迹批量读取，关闭延后指标归约 |
| 梯度通信 | `ddp_bf16_compress=true`，作为后续5090 V0 baseline；不改变图文协议、loss或优化器状态精度 |
| 显存分配 | 共享启动脚本默认 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，不改模型精度或 token |
| batch | 旧40k默认micro4 / accum8；当前32卡60k使用micro4 / accum32 / batch4096，不自动缩放LR |
| 学习率 | 约`1e-6`线性warmup5000步至`4e-4`，随后恒定 |
| 训练与验证 | 40k步，每1k验证、每5k保存；5k～40k全部8份checkpoint保留 |
| 输出 | 权重 `/job_data/juice_train/<run>/`；TensorBoard `/job_tboard/<run>/` |

TensorBoard 启动空白与恢复曲线修复、真实事件核验及平台页面的验收边界见
[TensorBoard 指标与排查](TENSORBOARD_METRICS.md#显示故障检查2026-11-09)。

catalog和任务索引从bucket顺序读入内存查询，不复制输入到本地/JFS；
训练时不生成、不修改bucket索引，缺失/不匹配直接报错。
当前镜像SQLite缺少deserialize，提交包附带已校验的APSW 3.46.1.0 wheel，
任务内离线安装，不改镜像。编译缓存放节点`/tmp`，权重不写bucket。
绕过共享脚本直接启动训练时，也需显式导出上述显存分配设置；micro4 复验见[对齐说明](optimization/LANGUAGE_ALIGNMENT.md)。

## batch4096 / 60k

复用同一入口，显式加 `--optimized --full-nodes 1/4 --global-batch-size 4096 --num-steps 60000`。
不加新参数时，现有短测和40k配方保持不变。2026-11-10已向
`project-5090-robot-lab-bcloud-bj` 提交32卡版本，任务 `bcloud-bj-zone1-6543fa83c3d6`；
回执与冻结源码保留在 `.output/cluster_submit/v0_4x8_batch4096_60k_20261110T022819Z/`。
提交不等于已完成大batch长期验收，不重启既有任务。

`global batch = GPU数 × micro × accum`；保持已通过的micro4，按卡数计算accum：

| GPU数 | micro | accum | 总batch |
|---:|---:|---:|---:|
| 4 | 4 | 256 | 4096 |
| 8 | 4 | 128 | 4096 |
| 16 | 4 | 64 | 4096 |
| 32 | 4 | 32 | 4096 |
| 64 | 4 | 16 | 4096 |

现有集群入口只适配8/32训练rank，独立准备rank仍为32；
其余行仅为批量换算，不代表提交拓扑已支持。优先短测32卡/accum32，
资源有限可用8卡/accum128；两者都不是已经验证的大batch性能结论。
micro8全量两卡复验在第2步OOM，不作为扩批方案。

- 60k指optimizer更新次数；LR/warmup、梯度裁剪及两份EMA仍按optimizer step执行，
  不按microstep执行、不自动随batch缩放LR；DDP梯度仅在累积末次backward同步。
- 保持LR `4e-4`、warmup5000步、compile、BF16梯度通信、workers4/prefetch4及原有loss。
  每1000步固定留出验证、每5000步保存，5k～60k共12份里程碑全部保留。
- 当前图文/轨迹1:1，因此4096是**混合总batch**：每步图文2048、轨迹2048。
  总预算245,760,000次样本抽取，图文约122,880,000次；不是JUICE-pre纯图文4096的等量曝光，
  也不是去重样本数。模型规模及数据混合不因调整batch而改变。
- 大accum当前会在CPU准备完整累积窗口；需要短测主机内存、吞吐、验证和保存，
  不能用accum8的秒/步直接外推。现有提交时限仍为7天，正式启动前需据短测确认预算。
  60k配方要求输出盘至少300GiB；这不是精确磁盘占用预测。

无需读数据/GPU的配置检查，可复用通用入口：

```bash
python -m scripts.train.train --config training_submit/5090/configs/v0_local_4gpu_smoke.yaml \
  --dry-run --world-size 32 --set micro_batch_size=4 grad_accum_steps=32 batch_size=4096 num_steps=60000
```

此命令只检查批量、模型状态估算及训练预算，不启动训练，也不证明显存足够。
2026-11-09：8/32卡目标配置dry-run通过；原训练镜像CPU回归74项，73通过、1项缺提交SDK跳过。
覆盖QA模板、语言对齐、两rank累积梯度、训练/验证及12份checkpoint保留；不等于4096大batch实训验收。

## 本地全量验收

在独立只读源码快照的容器中挂载两块空闲GPU、`/job_data`及两个只读bucket，
不挂载JFS；先unset代理，再执行 `bash training_submit/5090/run_local_validation.sh`。
容器须提供独立 `JUICE_RUN_NAME`、已验证的APSW离线依赖和原训练镜像。
该入口使用 **micro4/accum8/batch64、500步、250/500步验证并保存**，
32准备rank、workers4/prefetch4、compile及两份EMA保持开启。
十源图文不设样本上限，ABC使用全量配置及既有bucket任务索引，不再用前8条episode冒充全量验收。
GPU占用和进程监控、训练日志、留出清单、checkpoint、TensorBoard均保存在独立输出目录。
500步是全量候选池上的短训，不等于遍历全部数据，也不代替40k或多节点验收。

## 可选 RoboTwin 联合链路

```bash
python -m training_submit.5090.train_robotwin2 --dataset robotwin2 --stage posttrain \
  --action eef8 --state joint --gpus 2 --run-name robotwin_eef8 \
  --set num_steps=40000 micro_batch_size=4 grad_accum_steps=8
```

`--action joint/eef7/eef8`；state 独立选择，省略即关闭。默认 `pretrain` 只选当前已发布完整目录的候选源；
`posttrain` 为RoboTwin2五源，均联合原十源全量V0图文池。原ABC入口及正在运行的快照不切换。
同入口 `--dataset abc130k` 保留原action/五任务/图文；新源码默认内存重建任务索引，
不套用或覆盖旧fingerprint缓存。RoboTwin沿用HWM原生读图，不继承ABC专用批量读图开关。
省略episode限制选择全部目录；短测加 `--episodes-per-source 4`，不是全量媒体验收。
两卡短测脚本：`run_robotwin2_smoke.sh`；输入bucket只读、无JFS、compile开启，每5步验证、第10步保存。
运行环境需已有 `juice[piper-eef]` 的FK依赖及固定bucket URDF；旧ABC镜像不自动升级。
2026-11-07：三种 action 各完成两卡 10 步联合实训，无 OOM；第 5/10 步验证、第 10 步保存及权重回读通过，TensorBoard 标量已核验。state 为 joint，五源各 4 episode；完整目录/长训与速度暂不作验收结论。
结果：`.output/robotwin2_mixed_2gpu_fixed_20261107T083633Z/acceptance.json`。集群需要 UI 目录时显式 `--set tensorboard_dir=/job_tboard`，否则新入口使用输出盘下的 `tensorboard/`。

全量两卡 500 步复用同一脚本，在有独立输出挂载和 bucket 只读挂载的容器内执行：

```bash
ROBOT_STAGE=pretrain ROBOT_ACTION=joint ROBOT_EPISODES=full ROBOT_TIMEOUT_SECONDS=21600 \
  bash training_submit/5090/run_robotwin2_smoke.sh \
  num_steps=500 data_preparation_ranks=32 data_preparation_threads=16 num_workers=4 prefetch=4 \
  validation_every=250 validation_vqa_samples=1000 validation_trajectory_episodes=100 \
  ckpt_every=250 save_keep=2 'ckpt_milestones=[250,500]'
```

沿用两卡 micro1/accum8、joint state、compile；不限制 episode，五任务加十源全量图文池，保留 GPU 监控及两次验证/保存。逐源准备状态及数量以 `data/trajectory_datasets/ROBOTWIN2.md` 为准，未发布来源不冒充已包含。

## 固定留出

seed4242，每图文来源留出100张图（共1000），训练排除对应
`(LMDB directory, image index)`的全部QA/caption；轨迹留出100个episode，
训练排除其全部任务窗口，验证按五种任务各取可用窗口，数量以`validation_split.json`为准。
同输入每次启动重建相同划分，`validation_split.json`记录指纹，checkpoint恢复时检查。
不是每轮重抽，也不是官方测试集；没有跨来源原图内容去重保证。

`world_model_no_language`即`VA→V`：当前视觉和16步动作预测未来视觉，不输入语言；
`world_model`使用相同动作条件，但额外输入语言。动作表示仍为原有归一化、补齐32维方案。
五任务启用后须离线生成新的bucket任务索引，不能复用四任务索引；正式训练从零开始。

## 提交

从仓库根目录执行，**同一shell先unset代理**：

```bash
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
/home/users/yaoting.huang-labs/miniconda3/envs/juice/bin/python \
  training_submit/5090/v0_cluster_smoke.py submit --optimized --full-nodes 4 \
  --apsw-wheel <已验证的apsw-wheel路径> --directory <新的独立提交目录>
```

- `--full-nodes 4`：默认 `project-5090-robot-lab-bcloud-bj`，4节点×8卡。
- `--full-nodes 1`：默认 `project-5090-robot-lab-acloud-langfang`，1节点×8卡；
  加 `--full-queue project-5090-horizon-labs-aidc`切换AIDC。
- 省略`--full-nodes`：debug队列四卡500步，每250步验证/保存；
  `--optimized`短测为micro4/accum4/batch64，与正式accum8不同。
- 省略`--optimized`使用micro2/accum8；同样仅轨迹批量读取，不开启延后指标归约。
- 回执`accepted_job.json`、配置和冻结源码保存在提交目录；排队不是训练验收。
  正式启动要求输出盘至少200GiB，wall time7天，自动重试关闭。

## 历史正式任务

以下为2026-11-07修复前协议的历史提交，不代表新图文协议已启动40k训练。

| 队列 | 规模 / batch | 五任务版本ID |
|---|---|---|
| robot-lab-bcloud-bj | 4×8 / 1024 | `bcloud-bj-zone1-fdce4ecf8f30` |
| robot-lab-acloud-langfang | 1×8 / 256 | `acloud-langfang-444fae8c49c8` |
| horizon-labs-aidc | 1×8 / 256 | `aidc01-533c2bf5a824` |

本地旧运行：`v0_five_local4_40k_20261107T015540Z`，4卡batch128，已完成40k。
本次流程状态：`.output/v0_five_tasks_20261107/workflow_status.json`；
索引发布回执及三个队列的新提交均保存于该目录，准备或校验失败不继续提交。
旧任务输出和冻结提交保留原路径：
`.output/cluster_submit/v0_optimized_full_20261106T164930Z/`、
`.output/cluster_submit/v0_batched_only_20261107/`。

## 结果与边界

旧协议四卡micro2的历史500步为1.355秒/步、GPU约62.6%；不是新协议性能结果。
新协议micro4/accum8已完成两卡20步、两轮验证及保存；ABC仅8条episode，
因此仍需上述全量验收。micro8历史测试OOM，不作为可用配置。
流式worker游标未保存，不保证精确续训；验证flow loss不等于任务准确率或成功率。

仅保留[优化结论](optimization/README.md)、[TensorBoard指标](TENSORBOARD_METRICS.md)和
[数据/索引流程](../../data/trajectory_datasets/HWM_DATASETS.md)作为相关说明入口。
旧五源/H20兼容入口及其有效回归暂不删；实验日志和冻结提交保留原路径，
本地重复测试权重清理清单见`.output/cleanup_20261106.json`。
