# 5090 V0 训练

## 当前配方

统一入口：[v0_cluster_smoke.py](v0_cluster_smoke.py)，正式版加 `--optimized`。

| 项目 | 设置 |
|---|---|
| 数据 | 十源全量VQA+caption候选池 + ABC-130K train；图文来源等权、图文/轨迹交替 |
| 读取 | 图文流式LMDB，轨迹离线任务索引；输入只读 `/horizon-bucket/robot_lab{,2}/` |
| 准备与loader | 32准备rank ×16 I/O；每GPU每域workers4、prefetch4 |
| 模型优化 | compile、worker tokenize、文本合批、延后指标归约、轨迹批量读取 |
| 正式batch | micro4 / accum8；8卡batch256、32卡batch1024，不自动缩放LR |
| 学习率 | 约`1e-6`线性warmup5000步至`4e-4`，随后恒定 |
| 训练与验证 | 40k步，每5k验证并保存；5k～40k全部8份checkpoint保留 |
| 输出 | 权重 `/job_data/juice_train/<run>/`；TensorBoard `/job_tboard/<run>/` |

catalog和任务索引从bucket顺序读入内存查询，不复制输入到本地/JFS；
训练时不生成、不修改bucket索引，缺失/不匹配直接报错。
当前镜像SQLite缺少deserialize，提交包附带已校验的APSW 3.46.1.0 wheel，
任务内离线安装，不改镜像。编译缓存放节点`/tmp`，权重不写bucket。

## 固定留出

seed4242，每图文来源留出100张图（共1000），训练排除对应
`(LMDB directory, image index)`的全部QA/caption；轨迹留出100个episode，
训练排除其全部任务窗口，验证共400个窗口。
同输入每次启动重建相同划分，`validation_split.json`记录指纹，checkpoint恢复时检查。
不是每轮重抽，也不是官方测试集；没有跨来源原图内容去重保证。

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
- 省略`--optimized`回退micro2/accum8；`--ablation combined`仅测试两项收益开关。
- 回执`accepted_job.json`、配置和冻结源码保存在提交目录；排队不是训练验收。
  正式启动要求输出盘至少200GiB，wall time7天，自动重试关闭。

## 当前正式任务

2026-11-06清理时核对：以下新版均为Queuing，未改动其冻结配置。

| 队列 | 规模 / batch | 任务ID |
|---|---|---|
| robot-lab-bcloud-bj | 4×8 / 1024 | `bcloud-bj-zone1-3b09a1538a14` |
| robot-lab-acloud-langfang | 1×8 / 256 | `acloud-langfang-67395b1b9aad` |
| horizon-labs-aidc | 1×8 / 256 | `aidc01-fd59b42718d0` |

回执：`.output/cluster_submit/v0_optimized_full_20261106T164930Z/`。
旧micro2正式任务`bcloud-bj-zone1-3fc64d4fe6d8`、
`acloud-langfang-5ca82b25a2dc`均已确认Stopped，停止回执在上述目录
`old_jobs_stopped.json`。其他任务没有停止。

## 结果与边界

已完成micro2四卡500步验收：1.355秒/步、稳态GPU约62.6%，两轮验证与保存成功。
推荐两项单项消融分别观察到步时减少3.67%/3.35%，不代表组合收益可相加。
本地micro4/accum4跑至2062步；micro8已OOM；正式micro4/accum8及多节点稳定性仍待验收。
流式worker游标未保存，不保证精确续训；验证flow loss不等于任务准确率或成功率。

仅保留[优化结论](optimization/README.md)、[TensorBoard指标](TENSORBOARD_METRICS.md)和
[数据/索引流程](../../data/trajectory_datasets/README.md)作为相关说明入口。
旧五源/H20兼容入口及其有效回归暂不删；实验日志和冻结提交保留原路径，
本地重复测试权重清理清单见`.output/cleanup_20261106.json`。
