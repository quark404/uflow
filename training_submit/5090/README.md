# 5090 训练

最终训练配方采用 **O05CL：主模型 compile、worker tokenize、T5 文本合批、workers=4、prefetch=4**。性能结论和未解决问题见[优化总结](optimization/README.md)，曲线含义见 [TensorBoard 指标](TENSORBOARD_METRICS.md)。

## 配置

| 配置 | 训练规模 | 数据准备 | 验证和保存 |
|---|---|---|---|
| [4 卡 20k](configs/mixed_1b_4gpu_20k.yaml) | micro=2、accum=8、global batch=64 | 32 ranks × 16 I/O，随后 4 ranks 训练 | 每 5k 步验证、保存并保留 4 个 milestone；开启 TensorBoard |
| [48 卡 40k](configs/mixed_1b_48gpu_40k.yaml) | micro=2、accum=8、global batch=768 | 32 ranks × 16 I/O，48 ranks 训练 | 沿用原设置：每 500 步保存、只保留最新一份；未启用验证和 TensorBoard |

4 卡首先运行 4 GPU 预检，再单独启动 32 个 CPU 准备进程；28 个 helper 完成准备后退出，剩下 4 个 rank 进入训练。`num_workers=4` 是**每 GPU、每数据域** 4 个 worker；VQA 和轨迹各有一个 loader，prefetch=4 也是每个 worker 的预取批次数。准备进程与训练 worker 不是同一组进程。

两份正式配方对齐 JUICE-pre 的预训练学习率：从 `1e-6` 线性 warmup 5000 个 optimizer step 至 `4e-4`，之后保持不变。原版使用 global batch 4096、60k 步；当前 4 卡为 64、48 卡为 768，且包含轨迹任务，因此相同学习率不保证收敛或稳定性相同。100 步验收只覆盖 warmup 初段，不能证明达到峰值学习率后的稳定性。

数据为 VQAv2、GQA、TextVQA、A-OKVQA、Robo2VLM 全量候选池及 ABC 四任务轨迹；VQA/轨迹各半，五个 VQA 来源等权。4 卡验证固定 seed 4242 留出 1000 条 VQA QA 和 100 个轨迹 episode，固定输入下可重建；验证指标是 flow loss，不是官方 VQA 准确率或机器人成功率。数据池不限额不代表一个 epoch。

4 卡新配方与 32→4 启动链路经过 CPU 回归，但**尚未在集群以该完整配置跑过**，不能将两卡实验结果当作 4/48 卡的吞吐、显存或长期稳定性保证；正式长训前需做短程 GPU 验收。48 卡沿用的 checkpoint 和验证策略与 4 卡不同，不要误认为已经配置 5k 留存。

## 集群提交

从仓库根目录执行；准备只冻结配置和源码，不自动提交：

```bash
python training_submit/5090/submit_job.py prepare \
  --tensorboard-4gpu --queue <队列> --directory <独立提交目录> \
  --evidence <镜像验证JSON> --regression <回归日志>
python training_submit/5090/submit_job.py submit --directory <同一提交目录>
python training_submit/5090/submit_job.py status --directory <同一提交目录>
```

队列支持 `project-5090-robot-lab-bcloud-bj`、`project-5090-robot-lab-debug-bcloud-bj` 和 `project-5090-robot-lab-acloud-langfang`。debug 队列时限为 240 分钟，其他两个为 1440 分钟，包含准备，20k 是目标而非完成保证。48 卡用 `--full-48gpu --acceptance-job <成功的4卡验收任务ID>`；验收入口为 `--debug-4gpu`，`--small-data` 仅用于有界数据检查。必须使用含 O05CL、micro2/accum8 和新学习率标记的验收结果，旧配方验收不再放行；该验收使用 4 个准备 rank，不等于验证了 32→4 交接。

集群镜像为 `docker.hobot.cc/imagesys/juice:m-n_1.1`，使用经过校验的镜像 digest 和 `/opt/juice-5090/bin/python`。输入 bucket 只读，缓存使用节点 `/tmp`；训练产物位于 `/job_data/juice_train/<run_name>/`，TensorBoard 位于 `/job_tboard/<run_name>/`。平台映射以任务日志和文件浏览器为准，任务回收前应取回所需 checkpoint 和日志。

历史配置、源码、回执和输出保留在 `.output/cluster_submit/` 的原路径；已结束的专项消融及本地 prefetch 对照入口不再作为活动代码。单卡兼容、本地长训及 smoke 脚本仍在本目录，不等同于上述正式配方。
