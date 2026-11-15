# 5090训练

入口为 [v0_cluster_smoke.py](v0_cluster_smoke.py)，基础配方
`configs/v0_local_4gpu_smoke.yaml`；H20设置独立维护，不互相覆盖。

## 选定设置

| 项目 | 5090 V0配置 |
|---|---|
| 数据 | 十来源全量VQA+caption + ABC-130K；来源等权，图文/轨迹交替 |
| 图文协议 | `pre`、干净问题前缀、12槽答案窗、PAD-tail权重0.1 |
| 轨迹任务 | policy、goal、world model、joint VA、无语言world model，权重均1 |
| 读取 | bucket只读，图文流式LMDB，ABC离线任务索引 |
| 准备 / loader | 32准备rank×16I/O；每GPU每域workers4、prefetch4 |
| 优化 | compile、worker tokenize、文本合批、轨迹批量图片读取 |
| 通信 / 分配 | BF16梯度压缩；`expandable_segments:True` |
| 旧40k | micro4/accum8；每1k验证、每5k保存，保留8个里程碑 |
| 32卡60k | micro4/accum32/batch4096；保留12个5k里程碑 |
| 学习率 | warmup5000至4e-4，随后恒定，不按batch自动缩放 |
| 输出 | `/job_data/juice_train/<run>/`；TensorBoard `/job_tboard/<run>/` |

有效消融结论见 [optimization](optimization/README.md)，可视化见
[TensorBoard指标](TENSORBOARD_METRICS.md)。图文数据版本在 [数据手册](../../data/vqa/README.md)，
不要将历史小范围测试秒/步当作当前全量性能。
catalog和任务索引只读入内存查询，不生成或修改bucket索引；缺失或不匹配在入口报错。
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
- `batch=GPU×micro×accum`；32卡4096需accum32，8卡需accum128。
  准备rank与GPU数不同；大accum先核主机内存/吞吐，不用accum8耗时外推。
- 图文/轨迹1:1，4096是混合总batch，不是JUICE-pre的纯图文4096；
  60k总曝光245,760,000次，含重复抽样，不是唯一样本数。
- 省略全节点参数为debug四卡500步、250/500验证保存；省略`--optimized`保留原micro2配方。
- 排队/提交不等于运行验收。提交目录保留实际配置、`accepted_job.json`和冻结源码；
  自动重试关闭，40k/60k输出盘预算分别至少200/300GiB，全部checkpoint保留。

配置预检不读数据、不使用GPU：

```bash
python -m scripts.train.train --config deployment/5090/configs/v0_local_4gpu_smoke.yaml \
  --dry-run --world-size 32 --set micro_batch_size=4 grad_accum_steps=32 batch_size=4096 num_steps=60000
```

## 本地与轨迹接口

`bash deployment/5090/run_local_validation.sh`使用独立快照、两块空闲GPU、
只读bucket和可写`/job_data`，不挂JFS；设置唯一run名并备好离线依赖。
默认micro4/accum8/batch64、500步、250/500验证保存，不限制十源候选或ABC episode。
该测试不等于遍历全库，也不替代32卡或大batch验收。

`train_robotwin2.py --dataset robotwin2 --stage pretrain|posttrain --action joint|eef7|eef8`
保留RoboTwin+十源图文联合接口；state可独立指定，省略关闭。
默认全所选catalog，`--episodes-per-source`只用于小测；需要固定HWM/URDF与FK依赖。
`--dataset abc130k`保留原ABC配方，不套新任务缓存；H20纯轨迹入口是另一条明确配方，
两者共同复用训练器。来源、表示与归一化见 [RoboTwin](../../data/trajectory/robotwin.md)。

## 验证与保留

固定留出1,000图文样本、100完整轨迹；先隔离再构造窗口，不每次验证换集。
图文按物理图像身份排除同图QA/caption，跨库全局内容去重仍待完成。
流式worker游标不保存，不保证逐样本精确续训；loss不是VQA准确率或仿真成功率。
历史提交、事件、checkpoint和输出保持原路径，文档只保留使用规则与选定设置，
不再复制每轮失败过程。当前资源、排队与完成状态以平台回执和运行日志为准。
