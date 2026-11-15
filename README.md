# uflow

视觉、语言、动作统一 Flow Matching 训练框架，支持图文与轨迹混训、纯轨迹训练，以及独立的 VQA / 仿真评测。
模型包仍名为 `juice`，不因目录整理改变模型参数、动作定义和 checkpoint 格式。

## 项目结构

```text
juice/
  model/                         MM-RiT、冻结编码器、动作表示和采样
  dataloader/
    common/                      LMDB、索引、分布式准备、计时
    vqa/                         VQA 与 caption 的 adapter、catalog、流式读取
    trajectory/
      common/                    Episode 契约、归一化、共享 HWM 转换
      abc130k/                   ABC-130K 读取和英文子任务标注
      robotwin/                  joint / EEF7 / EEF8 动作与 state
      piper/                     Piper FK 和坐标转换
      tasks.py                   来源无关的轨迹任务构造
      loader.py                  轨迹采样、按需读取和批次
    mixed.py                     图文 / 轨迹混采
  training/                      唯一训练引擎、loss、验证、checkpoint
deployment/
  H20/                           H20 镜像、提交、配置和性能诊断
  5090/                          5090 独立平台配置
  model_server/                  checkpoint 推理服务与通信协议
scripts/                         下载、转换、发布、训练和推理命令
data/{vqa,trajectory}/           数据登记、来源配置和说明，不放 Python 工具
configs/                         共享配方示例；正式平台配置放 deployment/
evaluation/{vqa,simulation}/      两类 benchmark；结果写 .result/
tests/                           按 model / dataloader / training 等分类的回归
examples/                        小规模任务样例，不存训练数据
docs/                            安装、技术路线和维护说明
```

模型、condition与各模态去噪见 [架构说明](docs/architecture.md)；
职责分工、HWM 对照与新增代码规则见 [项目布局](docs/layout.md)。

## 训练入口

一套训练器支持两条路线，不按数据集复制训练循环：

| 路线 | 说明 |
|---|---|
| 图文＋轨迹混训 | 图文使用 LMDB；ABC-130K 使用已发布任务索引和按需读取，来源见 [训练数据台账](data/vqa/README.md) |
| 纯轨迹训练 | RoboTwin pretrain / posttrain 支持 joint、EEF7、EEF8，可选同表示、同归一化的 state；见 [RoboTwin 手册](data/trajectory/robotwin.md) |

```bash
conda activate juice
python -m scripts.train.train \
  --config deployment/H20/configs/local_1b_bucket.yaml --dry-run --world-size 2
```

实际启动、batch / accum、验证、TensorBoard 与多机提交分别见
[训练手册](docs/train.md)、[H20](deployment/H20/README.md)、[5090](deployment/5090/README.md)。
验证集在启动时固定留出：轨迹按 episode、图文按图像隔离，训练中不使用留出样本。
验证 loss 不等于 VQA 正确率或机器人任务成功率。

## 数据与评测

| 内容 | 入口 |
|---|---|
| 新数据接入、验收、迁移 | [data/README.md](data/README.md) |
| 图文来源、规模、领域和训练选源 | [训练数据台账](data/vqa/README.md)；路径集中在 `data/vqa/datasets.json` |
| JUICE pretrain 来源与缺口 | [参考数据](data/vqa/pretrain.md) |
| 轨迹来源、任务、动作与 state 契约 | [轨迹数据](data/trajectory/README.md) |
| VQA / 仿真评测 | [evaluation/README.md](evaluation/README.md) |

**已有 bucket 对象只读，不覆盖、改名、删除或搬运。** 下载与转换先写 JFS；经授权发布时仅创建独立新版本。
运行中的训练使用独立源码快照，不修改历史输出、checkpoint 或冻结提交。
评测结果默认存于 Git 忽略的 `evaluation/.result/`。

## 开发

```bash
make test
make test-data
make test-training
```

依赖和分类测试命令见 [测试说明](tests/README.md)。新增代码先确认所属层，不再向仓库根目录、
`data/` 或 `tests/` 根目录堆脚本；平台配置只放对应的 `deployment/<硬件>/`。

安装见 [环境说明](docs/install.md)，技术路线见 [技术路线](docs/roadmap.md)，
训练性能见 [训练性能](docs/performance.md)，加载优化见 [加载优化](docs/loading.md)。
分析skill在 `.codex/skills/`，分为故障诊断、TensorBoard读取和结果统计；
分析报告与图表存于Git忽略的 `docs/.report/`，使用规则见 [分析与产物](docs/layout.md#分析与产物)。
AI 接管先读 [ai-readme.md](ai-readme.md) 和 [.agent](.agent/README.md)；计划见 [timeline.md](timeline.md)。

## 许可

见 [LICENSE](LICENSE)。论文与来源记录在 [参考资料](docs/references/juice/README.md)。
