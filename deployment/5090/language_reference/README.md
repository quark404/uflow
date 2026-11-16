# JUICE-Base 冻结 L-loss 参考

独立实验，不改 `juice/`、训练入口、`evaluation/`，不复制整仓库，不启动轨迹加载器。

## 口径

- 使用官方 **JUICE-2B-SigLIP2-Base**：60k 预训练的 `ema_fast`。
  不是本地现成的 `JUICE-2B-SigLIP2`（15k SFT），也不是我们自己的随机初始化或 action checkpoint。
  模型约 2.1B，作为预训练参考，不是与我们 1B 模型等架构的消融。
- 40k 指 **40,000 个采样样本**，不是 optimizer step；每 5,000 个样本输出一次窗口及累计均值，共 8 组。
- 新提交micro=8、accum=8；4卡完整前向组为256样本，无backward、optimizer、EMA更新和权重保存。
  5k边界不能整除256，最后一组不足8个micro时直接汇总，每个micro为8样本。
  新提交需micro8验收收据，不能复用历史micro4成功记录。
- 模型与两个编码器均 `eval + requires_grad_(False) + no_grad`。
  前后对三者全部持久化状态做 SHA256，全部 rank 检查一致且没有梯度。
- 两模态原 forward 不变；调用现有 `joint_flow_loss`，只保存 L 指标，不记录 V/A/总 loss。
  固定权重的窗口起伏是采样/噪声差异，**不是训练收敛曲线**。

## 数据

使用 `recipe.yaml` 中的 10 个 V0 来源：VQAv2、GQA、TextVQA、A-OKVQA、
Robo2VLM、Cambrian10M、BLIP3o long/short、JourneyDB、COCO2014 caption。
所有样本均从 bucket 原地读；不复制数据、不读 JFS，不改已有数据或缓存。

来源权重沿用训练的等权；来源内按 image/episode 均匀随机，有放回，
每次从该图片过滤合格的 QA/caption 中随机取一条。不同 rank/worker 用独立 seed。
这不是全库 QA pair 等概率抽样，也不是现有训练 loader 的 shard 内顺序扫描。
复用相同过滤、224 短边缩放+中心裁剪、QA 编码和 question-only 条件。
按现训练的 seed=4242、1000 个留出图片重新确定相同排除集合；只采训练部分。
`validation_every=1` 仅让复用的 stream 计算排除集合，本实验不运行训练 validation。

## L 的含义

- `L`：现有训练口径的 micro 内有效 token 均值，再对所有 micro 求均值；
  含 content+EOS velocity MSE 和 `0.1 × QA window PAD-tail MSE`。
- `L_flow`、`L_qa_tail`：上述两项的未加权 micro 均值；`L = L_flow + 0.1 × L_qa_tail`。
- `L_token`：所有样本的有效 token numerator/denominator 分别汇总后计算，
  用于与 token 汇总的 validation 口径对照，不能混作 micro 均值。
- QA 强制 i2t；caption 沿用 `[joint,t2i,i2t]=[.556,.222,.222]` 及原 token-time/noise。
  caption 的 t2i 行没有 L target，不把它当作监督文本生成。
- 所有 L **未乘** `lambda_txt=.25` 或轨迹混合训练的域占比；
  不能直接与带这些系数的 mixed `loss_L` 比大小。

## 运行

在仓库根目录，设置 bucket 上的 `JUICE_T5_DIR`、`JUICE_SIGLIP2_DIR`，并 unset 代理后：

```bash
export PYTHONPATH="$PWD"
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  deployment/5090/language_reference/run.py \
  --model /horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/language_reference/JUICE-2B-SigLIP2-Base_ea2ac702 \
  --output /job_data/juice_train/UNIQUE_NAME/reference \
  --tensorboard /job_tboard/UNIQUE_NAME
```

输出 `config.json`、`windows.jsonl`、`result.json`、`REPORT.md`。
TensorBoard 横轴为累计样本数，仅 `reference/L`、`reference/L_token` 及其累计均值。
小测可用 `--samples 128 --window-samples 64`；每次使用新的输出目录。

通过小测后，`submit.py --acceptance <result.json> --directory <新提交目录> --apsw-wheel <已有离线wheel>`
提交到 `project-5090-robot-lab-debug-bcloud-bj`。提交前同样 unset 全部大小写 proxy 变量。
上传仅包含 `juice/`、本目录及必需的 catalog/启动依赖，不上传 `evaluation/`、历史输出或权重。

## 本次验收与提交（2026-11-09）

- 本地 Docker 单卡：128 样本、micro4/accum8，10 个来源全部覆盖，无 OOM；
  L=0.225803、L_token=0.201371，三者完整状态前后 SHA256 相同，exit=0。
- 5 项 CPU 检查通过（`python -m unittest tests.deployment.gpu5090.test_language_reference`）；TensorBoard 回读确认仅有上述 4 条 L 曲线。
- 4 卡任务：`bcloud-bj-zone1-525c57239fac`，40k 样本、5k 一个窗口，已提交 debug 队列。
  正式 40k 均值以任务输出的 `windows.jsonl` / `REPORT.md` 为准，小测不是正式结论。
- 本地验收：`.output/language_reference_smoke_20261109T095839Z/reference/result.json`；
  TensorBoard 回读：同目录上一级的 `tensorboard_check.json`。
- 提交回执及冻结源码：`.output/cluster_submit/frozen_base_L_40k_20261109T100517Z/`。
