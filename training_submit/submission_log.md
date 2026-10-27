# 集群训练提交记录

训练只在集群运行。本地 `juice` 环境用于提交与查询，不在本地训练；数据和模型直接读取 `/horizon-bucket`，禁止写入或复制原始数据。

## 提交方式

从**仓库根目录**执行，不能直接在 `training_submit` 内执行，否则相对上传路径会不正确：

```bash
conda activate juice
cd /home/users/yaoting.huang-labs/JUICE-Code
RoboOrchardJob-AIDISubmit submit_from_config --config training_submit/submit_cfg_smoke_small_8gpu_5090.json
```

- 可复用模板仍为 `execute=false`：上述命令仅准备本地代码上传包和任务配置，**不会真正提交、不会开始训练**。实际提交使用单独快照，见下方记录。
- 正式提交前先解决下述显存限制、确认输入 bucket 只读和无回写，再将 `env.JUICE_CLUSTER_IO_CONFIRMED` 改为 `"1"`、`execute` 改为 `true`，重跑同一命令。
- 提交返回的 **job ID** 才表示任务已被接受；不代表已经启动或训练成功。每次提交后补充下表。
- 工具会在当前目录生成 `aidi_job_submit.json` 快照，本地 staging 在 `outputs/cluster_submit/base_vl_smoke_small_8gpu_5090`。快照含密码等设置，不要提交到 Git 或贴进本记录。

## 当前方案与检查

| 项目 | 设置 / 状态 |
|---|---|
| 项目 `project_id` | `horizon-labs` |
| 队列 `queue_name` | `project-5090-horizon-labs-aidc`，平台实际返回集群 `hcloud` |
| 资源 | 1 节点 × 8 GPU |
| 任务 | Vision + Language，小 JUICE 主干从零初始化（768 宽、8 层、12 头）；20 步后恢复 2 步 |
| 数据 | ALLaVA LAION Caption，加载时内存采样 10000 条，不复制原数据 |
| 训练配置 | `configs/base/base_vl_smoke_small_8gpu.yaml`，global batch 32，micro-batch 4；正式 base 不变 |
| 输出 | `/job_data/juice_smoke/<唯一 run-name>`；`output_bucket=null`，不声明输出 bucket |
| 提交器已核对 | `juice` 中命令可用；支持 `torchrun`；`wall_time` 单位为分钟，当前 60 分钟 |
| 显存检查 | 原全量 DDP 下限 46.99 GiB 超出 5090 空闲显存；现在显式选小主干，按实际参数重新计算，保留保护 |
| 已确认 | 指定 5090 队列可见、归属 `horizon-labs`；SDK 输入 bucket 只读，无输出 bucket |
| 其他任务 | 原 H20 8 卡已停止；廊坊 H20 4 卡任务在 11:57 UTC 仍为 `Queuing`，保留排队，不重复提交 |
| 当前结论 | 第 11 次（`aidc01-3fd55865d784`）已 `Succeeded`，集群报告 `PASS`：完成 20 步从零训练＋2 步恢复训练，最终 loss=1.349747；仅证明小主干 smoke 跑通，不代表完整 base 已训练完成 |

## 已验证的结果

- 成功任务：`aidc01-3fd55865d784`，2026-10-26 **12:01:06–12:04:43 UTC**，8×RTX 5090。
- 已核对 step 1–22 连续，loss/梯度均有限，joint/t2i/i2t 每步均有样本。step 1 loss=1.715097，step 22 loss=1.349747（图像 1.210345、文本 0.557606）。
- 集群运行目录：`/job_data/juice_smoke/base_vl_smoke_small_8gpu_5090_20261026_11`；入口验证了 `checkpoints/checkpoint_000020.pt`、`checkpoints/checkpoint_000022.pt` 和 `smoke_result.json`。未下载权重，任务结束后的平台文件保留/下载方式仍需另行确认。
- 本地记录：`outputs/cluster_submit/20261026_11/` 下的 `cluster_status.json`、`cluster_log.txt`，以及从日志提取的 `observed_training_log.jsonl`、`observed_smoke_result.json`。没有复制原数据或预训练模型，没有写 bucket。

## 历次记录

| 日期 | 任务 / 配置 | 资源 | job ID | 状态与结论 |
|---|---|---|---|---|
| 2026-10-26 | `juice_base_vl_smoke_8gpu` / `submit_cfg_smoke_8gpu.json` | 1×8 GPU | — | CLI 与安装版本的配置 schema 校验通过，8 项静态保护测试通过；未打包预览、未实际提交、未在本地训练。 |
| 2026-10-26 | `juice_base_vl_smoke_8gpu` / `submit_cfg_smoke_8gpu.json` | 1×8 GPU | — | 按要求将项目改为 `juice-test`，队列改为 `project-h20-horizon-labs-acloud`；仍为 `execute=false`，未提交。 |
| 2026-10-26 07:52 UTC | `juice_base_vl_smoke_8gpu` / 实际快照 `20261026_01` | 1×8 H20，24 CPU，192 GiB 主机内存，上限 60 分钟 | — | 已实际请求提交；HTTP 400 / code 10001013：`juice-test` 无权使用该队列，平台提示加入 `horizon-labs` 项目角色。未获得 job ID，训练未启动；未切换项目重试。 |
| 2026-10-26 07:56 UTC | `juice_base_vl_smoke_8gpu` / 实际快照 `20261026_02`，项目改为 `horizon-labs` | 1×8 GPU，H20 队列，上限 60 分钟 | `acloud-4a5880a53e4f` | 提交成功；查询状态为 `Queuing`，尚无启动时间或训练日志，不能视为 smoke 通过。 |
| 2026-10-26 08:54 UTC | 停止旧 8 卡任务 | 1×8 GPU | `acloud-4a5880a53e4f` | 按用户要求调用停止接口并回查为 `Stopped`；`start_time=null`，训练未启动。随后改为廊坊 H20 的 4 卡方案，不提交 5090。 |
| 2026-10-26 08:58 UTC | `juice_base_vl_smoke_4gpu` / 实际快照 `20261026_03` | 1×4 GPU，廊坊 H20 队列，上限 60 分钟 | `acloud-langfang-c81dd4a76032` | 提交成功；08:59 UTC 回查 `Queuing`，平台确认 GPU 数为 4，尚无启动时间。11 项静态测试及 SDK 只读挂载校验通过，训练结果待验证。 |
| 2026-10-26 11:23 UTC | `juice_base_vl_smoke_8gpu_5090` / 实际快照 `20261026_04` | 1×8 GPU，`project-5090-horizon-labs-aidc`，上限 60 分钟 | `aidc01-ae425f57bc24` | 提交成功；11:24 UTC 为 `Initializing`，平台确认 GPU 数为 8，尚无启动时间或训练日志。12 项静态测试及 SDK 只读挂载校验通过；未修改模型规模，显存不足时入口会退出。 |
| 2026-10-26 11:25 UTC 回查 | 5090 任务运行结果 | 1×8 RTX 5090 | `aidc01-ae425f57bc24` | 平台为 `Failed`；11:24:07 UTC 启动、11:24:30 UTC 结束。实际执行 JUICE smoke 入口；每卡空闲 30.87 GiB，小于模型/梯度/Adam/双 EMA 的 46.99 GiB 下限，预检主动报错，尚未执行训练 step，无训练结果。 |
| 2026-10-26 11:31 UTC | 小主干 768/8/12，快照 `20261026_05` | 1×8 RTX 5090 | `aidc01-0453386e877d` | `Failed`，11:31:40–11:31:51 UTC。集群构建后端缺少 `build_editable` hook，editable 安装失败；尚未启动小模型，更未进入训练。15 项静态测试已通过；下一次改用隔离构建＋普通安装并核验依赖版本。 |
| 2026-10-26 11:33 UTC | 小主干普通安装，快照 `20261026_06` | 1×8 RTX 5090 | `aidc01-f879fc5c3a3f` | `Failed`，11:33:50–11:34:05 UTC。普通构建仍生成 `UNKNOWN-0.0.0`，依赖核验未找到 `juice`，主动失败；尚未进入训练。已核对上传归档中的 `pyproject.toml` 与仓库一致，下一次直接安装声明的运行依赖，不再依赖项目打包。 |
| 2026-10-26 11:39 UTC | 小主干直接安装运行依赖，快照 `20261026_07` | 1×8 RTX 5090 | `aidc01-f9c4fd95315a` | 提交成功，11:39:57 UTC 为 `Initializing`，尚无训练日志。通过 `PYTHONPATH` 使用上传源码，不再打包 JUICE；提交前再次验证两个输入 bucket 均为只读且无输出 bucket。 |
| 2026-10-26 11:40 UTC 回查 | 第 07 次运行结果 | 1×8 RTX 5090 | `aidc01-f9c4fd95315a` | `Failed`，11:40:00–11:40:14 UTC。pip 成功安装 `webdataset=0.2.111`，但当前进程的版本查询报 `PackageNotFoundError`，尚未执行模型/训练。后续将依赖放在任务独立 `.python_user`，提前加入搜索路径，并在安装后刷新 user-site。 |
| 2026-10-26 11:44 UTC | 独立 user-site 并刷新 Python 搜索路径，快照 `20261026_08` | 1×8 RTX 5090 | `aidc01-39b6ecf24eab` | 提交成功，11:44:21 UTC 为 `Running`，当时尚无日志。17 项静态测试通过；只读挂载验证通过，本地未训练或安装依赖。 |
| 2026-10-26 11:46 UTC 回查 | 第 08 次数据进程错误 | 1×8 RTX 5090 | `aidc01-39b6ecf24eab` | 依赖安装及校验通过；小主干 132580736 参数，训练状态下限 2.96 GiB/卡。已加载 encoder/主干，ALLaVA 扫描 468670 条并内存采样 10000 条；数据 worker 的 IPC 报 `AF_UNIX path too long`，未输出训练 loss，不能判为成功。随后申请停止，并改用短路径 `/tmp`，其余缓存和训练输出不变。 |
| 2026-10-26 11:49 UTC 停止回查 | 第 08 次释放卡资源 | 1×8 RTX 5090 | `aidc01-39b6ecf24eab` | 11:49:17 UTC 确认为 `Stopped`，结束时间 11:49:09 UTC；不是训练成功，没有 step/checkpoint 结果。 |
| 2026-10-26 11:50 UTC | IPC 临时路径改为 `/tmp`，快照 `20261026_09` | 1×8 RTX 5090 | `aidc01-bfb536a68db3` | 提交成功，11:50:22 UTC 启动，11:50:24 UTC 为 `Running`；18 项静态检查通过（含超长输出路径下的 Unix socket 回归检查），尚待训练日志。计划输出 `/job_data/juice_smoke/base_vl_smoke_small_8gpu_5090_20261026_09`，未修改正式模型配置。 |
| 2026-10-26 11:51 UTC 回查 | 第 09 次 encoder 接口错误 | 1×8 RTX 5090 | `aidc01-bfb536a68db3` | `Failed`，11:50:22–11:51:10 UTC。已取到真实图像 batch，IPC 修复生效；集群 `transformers=4.57.1` 下直接调用内部 `vision_model` 未返回 hidden_states，首个图像编码报 `NoneType`。后续使用公开 `SiglipVisionModel` 包装接口，仍取最后一层 post-LayerNorm 前特征，不替换为归一化后的输出。 |
| 2026-10-26 11:54 UTC | SigLIP 使用公开 vision 包装接口，快照 `20261026_10` | 1×8 RTX 5090 | `aidc01-c7c7c779e177` | 提交成功，11:54:25 UTC 为 `Initializing`。19 项静态测试通过；冻结 encoder 的原始权重及特征定义不变，正式 base 规模不变。输出计划 `/job_data/juice_smoke/base_vl_smoke_small_8gpu_5090_20261026_10`；需以真实 step 和 PASS 判断训练结果。 |
| 2026-10-26 11:55 UTC 回查 | 第 10 次实际训练 | 1×8 RTX 5090 | `aidc01-c7c7c779e177` | 已看到完整 step 1–20 日志；step 1 loss=1.715097，step 20 loss=1.500291。20 步 loss/图像 loss/文本 loss/梯度均有限，每步 joint/t2i/i2t 均有样本；平台仍为 `Running`，继续核对保存及恢复 2 步。 |
| 2026-10-26 11:58 UTC 回查 | 第 10 次恢复阶段通信错误 | 1×8 RTX 5090 | `aidc01-c7c7c779e177` | `Failed`，11:54:26–11:58:42 UTC。已通过 step-20 checkpoint 存在性检查及加载，第二次 `train` 的 DDP 初始化报 NCCL `Connection refused`；step 21–22 未执行，无 PASS。后续由 smoke 管理一个共享进程组，`train` 仅销毁自己创建的组，避免两阶段之间重复重建通信。 |
| 2026-10-26 12:00 UTC | 两阶段共用 NCCL 进程组，快照 `20261026_11` | 1×8 RTX 5090 | `aidc01-3fd55865d784` | 12:00:56 UTC 创建、12:01:06 UTC 启动，12:01:15 UTC 为 `Running`。21 项静态检查通过（含进程组所有权及异常清理检查）；增加保存/恢复阶段日志，输出计划 `/job_data/juice_smoke/base_vl_smoke_small_8gpu_5090_20261026_11`。 |
| 2026-10-26 12:04 UTC 最终回查 | 第 11 次完整 smoke 成功 | 1×8 RTX 5090 | `aidc01-3fd55865d784` | `Succeeded`，12:04:43 UTC 结束；集群打印 `PASS`。step 1–22 完整，20 步 checkpoint 已保存且成功恢复，最终 step 22 checkpoint 存在；所有 loss/梯度有限，三种图文目标覆盖正常，最终 loss=1.349747。 |

本次快照及原始提交日志在 `outputs/cluster_submit/20261026_01/`，其中 `submit_cfg.json` 为 `execute=true`，不可把重跑它当作预览。提交命令是在该目录内执行 `RoboOrchardJob-AIDISubmit submit_from_config --config submit_cfg.json`。失败 TraceID：`68aeb0f218d3c1bb`。

本次仅上传代码及 `dataset_info.json`，没有复制原始图片、标注或模型；快照配置了容器内安装项目训练依赖，没有修改本地环境，也没有本地训练。输出计划为 `/job_data/juice_smoke/base_vl_smoke_8gpu_20261026_01`，但任务未创建，尚无训练产物。

用户随后确认 `project_id` 使用 `horizon-labs`，第二次提交使用 `outputs/cluster_submit/20261026_02/submit_cfg.json`，不覆盖首次失败的快照和日志。任务名保持 `juice_base_vl_smoke_8gpu`；平台自动追加唯一后缀。

第二次提交于 **07:56:13 UTC** 返回 job ID；集群为 `acloud`，队列为 `project-h20-horizon-labs-acloud`。实际快照和 `submit.log` 均保存在 `outputs/cluster_submit/20261026_02/`；该快照为 `execute=true`，不要重复执行以免创建新任务。计划输出为 `/job_data/juice_smoke/base_vl_smoke_8gpu_20261026_02`，仅在集群运行后产生，最终以 `smoke_result.json` 的 `PASS` 为准。

提交前已用安装的 SDK 验证两个输入 bucket 均为 `READ_ONLY`，无输出 bucket；只上传代码和登记表，未在本地训练或安装依赖。平台详情确认 GPU 数量为 8；其 CPU/内存摘要为 `cpu=64, memory=864`，与快照的 CPU/内存请求不同，不能把请求值当作实际分配值。

第三次提交使用 `outputs/cluster_submit/20261026_03/submit_cfg.json`（`execute=true`），提交日志在同目录 `submit.log`；请勿重复执行。队列为 `project-h20-robot-lab-acloud-langfang`，项目仍为 `horizon-labs`。平台资源摘要为 `gpu=4, cpu=32, memory=428`。保留完整主干、数据源和 20+2 步流程，仅将 global batch 从 32 调为 16（micro-batch 4），入口统一为 `training_submit/smoke.py --world-size 4`。计划输出 `/job_data/juice_smoke/base_vl_smoke_4gpu_20261026_03`；没有本地训练、没有复制原始数据或模型，两个输入 bucket 仍为只读。原 8 卡配置和历史快照保留。

第四次提交快照与日志在 `outputs/cluster_submit/20261026_04/`，`submit_cfg.json` 为 `execute=true`，不可重复执行。平台返回集群 `hcloud`，任务 ID 前缀为 `aidc01`；项目仍为 `horizon-labs`。平台资源摘要为 `gpu=8, cpu=160, memory=920`。使用原 8 卡完整主干配置和 global batch 32；计划输出 `/job_data/juice_smoke/base_vl_smoke_8gpu_5090_20261026_04`。此次只在集群尝试启动，未在本地执行模型或训练；原数据与模型未复制，两个输入 bucket 只读。

实测诊断保存在同目录 `cluster_diagnostics.json`：GPU 为 `NVIDIA GeForce RTX 5090`，PyTorch 为 `2.8.0+cu128`。8 卡 DDP 仍在每卡保留完整训练状态，减小 batch 也无法解决这个静态显存下限；继续使用 5090 需要另行适配分片/卸载，或经确认缩小模型，不能仅取消显存保护。另有独立依赖警告：集群 pip 将项目识别为 `UNKNOWN-0.0.0`，未识别 `[train]` extra，后续运行前需修复构建依赖；本次已运行至显存检查，直接失败原因不是该警告。廊坊 H20 4 卡任务未取消，也未重提。

后续每次追加一行：日期、配置及关键修改、job ID、排队/运行/失败/成功状态、失败原因或结果目录。历史失败记录保留，不覆盖。
