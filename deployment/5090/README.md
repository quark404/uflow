# 5090训练

入口为 [v0_cluster_smoke.py](v0_cluster_smoke.py)，基础配方
`configs/v0_local_4gpu_smoke.yaml`；H20设置独立维护，不互相覆盖。

## 目录

| 位置 | 用途 |
|---|---|
| `v0_cluster_smoke.py`、`train_robotwin2.py` | 当前混训及 RoboTwin 配方入口 |
| `submit_job.py`、`submit_robotwin_cluster.py` | AIDI 提交及 RoboTwin 训练提交 |
| `cluster_train.py`、`robotwin_cluster.py` | 集群内训练启动 |
| `cluster_storage.sh` | 集群运行时环境与存储设置 |
| `configs/`、`trajectory_tasks/` | 训练、提交及轨迹任务配置 |
| `scripts/`、`tools/` | 本地启动脚本、预检及性能分析 |
| `robotwin2_cluster_test/` | RoboTwin 自动评测与续跑 |
| `language_reference/`、`optimization/` | 语言参考实验与性能结论 |
| `TENSORBOARD_METRICS.md` | 指标与面板说明 |

## 选定设置

| 项目 | 5090 V0配置 |
|---|---|
| 数据 | 当前20个图文训练LMDB入口，Karpathy另存validation；默认ABC-130K，独立RoboTwin pretrain入口 |
| 图文协议 | 所有来源统一`pre`、128槽/12答案窗、干净问题前缀；PAD-tail权重0.1 |
| 轨迹任务 | policy、goal、world model、joint VA、无语言world model，权重均1 |
| 读取 | bucket只读；图文读取LMDB，不启用跨源去重索引；轨迹读取离线任务索引 |
| 准备 / loader | 32准备rank×16I/O；每GPU每个DataLoader workers16、prefetch32 |
| 优化 | compile、worker tokenize、文本合批、轨迹批量图片读取；轨迹重计算`trajectory_checkpoint_every=2` |
| 通信 / 分配 | BF16梯度压缩；`expandable_segments:True` |
| 默认micro | 8；修改当前入口，不改历史配置、输出或正在运行的快照 |
| 40k | micro8/accum8；每1k验证、每5k保存，保留8个里程碑 |
| 32卡60k | micro8/accum16/batch4096；保留12个5k里程碑 |
| 学习率 | warmup5000至4e-4，随后恒定，不按batch自动缩放 |
| 输出 | `/job_data/juice_train/<run>/`；TensorBoard `/job_tboard/<run>/` |

有效消融结论见 [optimization](optimization/README.md)，可视化见
[TensorBoard指标](TENSORBOARD_METRICS.md)。图文数据版本在 [数据手册](../../data/vqa/README.md)，
不要将历史小范围测试秒/步当作当前全量性能。
集群训练报告使用 `.codex/skills/results-analysis/` 中的通用采集与分析流程。
catalog和任务索引只读入内存查询，不生成或修改bucket索引；缺失或不匹配在入口报错。
micro8沿用JUICE-Code于2026-11-11跑通的轨迹重计算：每两块重算一块，不改图文前向、验证、参数结构或loss。
重构时该实现遗漏导致micro8第二步OOM；现已迁移，5090混合配方固定启用，通用/H20默认0保持不变。
当前图文入口均走已登记的bucket LMDB；VisualWebInstruct已移出训练。
当前配方沿用无跨源去重索引的读取方式，不保证跨来源图片去重或验证隔离。
超限QA按JUICE-Code-pre规则过滤，不扩窗或逐源改resize；有效来源规模以过滤后结果为准。
当前镜像缺SQLite deserialize，提交附件包含已校验APSW3.46.1.0 wheel，任务内离线安装。
编译缓存写节点`/tmp`，模型/媒体仍读bucket，源码提交直接带完整`data/`元信息。

## 提交

在仓库根目录，同一shell清除代理后执行：

```bash
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
python deployment/5090/v0_cluster_smoke.py submit --optimized --full-nodes 4 \
  --global-batch-size 4096 --num-steps 60000 \
  --apsw-wheel <已验证wheel> --directory <新的提交目录>
```

- `--full-nodes 4`默认bcloud-bj的32卡；`--full-nodes 1`默认acloud-langfang的8卡。
  AIDC通过`--full-queue`显式选择，现有入口仅适配8/32训练rank。
- `batch=GPU×micro×accum`；micro8下32卡4096需accum16，8卡需accum64。
  准备rank与GPU数不同；大accum先核主机内存/吞吐，不用accum8耗时外推。
- 图文/轨迹1:1，4096是混合总batch，不是JUICE-pre的纯图文4096；
  60k总曝光245,760,000次，含重复抽样，不是唯一样本数。
- 省略全节点参数为debug四卡500步、250/500验证保存；所有入口默认micro8。
  `--optimized`短测保持accum4（batch128）；普通四卡accum8（batch256），不静默减accum控batch。
- 排队/提交不等于运行验收。提交目录保留实际配置、`accepted_job.json`和冻结源码；
  自动重试关闭，40k/60k输出盘预算分别至少200/300GiB，全部checkpoint保留。

配置预检不读数据、不使用GPU：

```bash
python -m scripts.train.train --config deployment/5090/configs/v0_local_4gpu_smoke.yaml \
  --dry-run --world-size 32 --set micro_batch_size=8 grad_accum_steps=16 batch_size=4096 num_steps=60000
```

## 本地与轨迹接口

`bash deployment/5090/scripts/run_local_validation.sh`使用独立快照、两块空闲GPU、
只读bucket和可写`/job_data`，不挂JFS；设置唯一run名并备好离线依赖。
默认micro8/accum8/batch128、500步、250/500验证保存，不限制来源候选或ABC episode。
该测试不等于遍历全库，也不替代32卡或大batch验收。

`train_robotwin2.py --dataset robotwin2 --stage pretrain|posttrain --action joint|eef7|eef8`
保留RoboTwin+扩展图文联合接口；state可独立指定，默认`--state none`关闭。
Pretrain EEF8需`--eef8-xyz-stats`提供每源/每臂/每轴的固定训练集min-max，支持JSON及逐源YAML表。
默认全所选catalog，`--episodes-per-source`只用于小测；需要固定HWM/URDF与FK依赖。
`--dataset abc130k`保留原ABC配方，不套新任务缓存；H20纯轨迹入口是另一条明确配方，
两者共同复用训练器。来源、表示与归一化见 [RoboTwin](../../data/trajectory/robotwin.md)。
5090 AIDC 仿真评测、收据和续跑规则见 [RoboTwin 评测](robotwin2_cluster_test/README.md)。
`scripts/prepare_image_text.sh <JFS输出目录> <持久化JFS数据集索引目录> [--datasets 来源名...]` 构造所选来源的去重索引，复用已准备的数据集；不自动发布。128/12筛选只在reader做。
`scripts/run_full_pretrain_smoke.sh <唯一run名> <bucket任务索引目录>`为全图文+19源pretrain EEF8/no_state，两卡micro8/accum16/batch256，
500步、250/500验证保存，workers16/prefetch32，使用bucket合并catalog；
依赖完整LMDB、全集索引及pretrain XYZ表，不自动换小数据或旧表，当前尚未完成GPU验收。

## 验证与保留

固定留出1,000图文样本、100完整轨迹；先隔离再构造窗口，不每次验证换集。
图文验证按LMDB内物理图片留出，训练排除同一物理图片的全部QA/caption；跨来源的相同图片可能重叠。
流式worker游标不保存，不保证逐样本精确续训；loss不是VQA准确率或仿真成功率。
历史提交、事件、checkpoint和输出保持原路径，文档只保留使用规则与选定设置，
不再复制每轮失败过程。当前资源、排队与完成状态以平台回执和运行日志为准。
