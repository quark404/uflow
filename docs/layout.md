# 工程布局

只参考 HWM 的职责划分与按来源适配，不复制品牌名称、训练框架或无用层级。
稳定修改规则集中在 [.agent](../.agent/README.md)，本页只说明结构。
模型条件注入、训练加噪与推理去噪见 [架构说明](architecture.md)。

| 层 | 目录 | 职责 |
|---|---|---|
| 模型 | `juice/model/` | 骨干、编码器、动作表示、采样 |
| 数据基础设施 | `juice/dataloader/common/` | LMDB、catalog、分布式准备和计时 |
| VQA / caption | `juice/dataloader/vqa/` | 来源adapter、catalog和流式读取；保留两种监督 |
| 轨迹 | `juice/dataloader/trajectory/<类别>/` | 类别内按来源划分，共享Episode、LMDB、FK与归一化 |
| 任务 | `trajectory/tasks.py`、`loader.py`、`mixed.py` | 来源无关任务构造、采样与混合批次 |
| 训练 | `juice/training/` | 唯一引擎、目标、优化、验证和checkpoint |
| 命令 | `scripts/{data,train,inference,eval}/` | 可复用入口，不放平台资源配置 |
| 部署 | `deployment/{H20,5090,model_server}/` | 各硬件独立配置/提交，通用推理通信 |
| 数据说明 | `data/{vqa,trajectory}/` | 登记、配置与数据状态，不放Python或媒体 |
| 评测 | `evaluation/{vqa,simulation}/` | benchmark、执行与分析分开；结果写忽略的.result |
| 回归 | `tests/{model,dataloader,training,deployment,evaluation,tools}/` | 跟随被测模块分类 |

## 处理链路

```text
scripts/data/ 下载→转换→审核→发布
  → data/ 登记和选源
  → dataloader/ 来源适配与Episode
  → trajectory/tasks.py 任务窗口
  → loader.py / mixed.py 批次
  → training/engine.py / validation.py 训练和固定验证
```

来源adapter处理字段、相机、时间和动作/state语义；任务层处理条件、目标、horizon与stride。
每个类别一个包，类别内各数据集在独立文件声明 `SOURCE`；相同LMDB结构复用共享reader，不建立空继承类。
collection是逻辑选源视图，不是将不同数据集打包成一个物理库；采样仍保留来源身份。
归一化在数据边界确定、随checkpoint保存，评测复用同一契约。

## 新内容放置

- VQA和caption按数据集放 `vqa/<dataset>/source.py`，BLIP3o的三种来源同在 `vqa/blip3o/`；
  `vqa/datasets/`只放注册表和来源契约，`vqa/adapters/`只管通用存储格式。
  数据集身份、原始字段和监督在来源文件维护，按来源说明在 `data/vqa/sources/`，
  路径/分区仍在 `data/vqa/datasets.json`。
  工具放 `scripts/data/vqa/`；
  下载、视频和可选WDS分别在其 `pretrain/`、`video/`、`packing/`。
- 新轨迹放 `trajectory/<类别>/<dataset>.py`，单来源类别可用 `source.py`；
  如 `horizon_manipulation/horizon_beijing.py`、`rh20t/rh20t_ur5.py`。
  `trajectory/sources/`只放注册表和来源契约，登记family、阶段与来源策略；
  原生格式复用 `trajectory/common/hwm.py`，独立存储格式才增加reader。
- joint/EEF训练视图在 `trajectory/common/representation.py`，不再误归RoboTwin专用；
  逐来源表示、归一化与验收状态在 `data/trajectory/adaptation/<同名类别>/README.md`。
- 新任务扩共享任务规则，不复制reader或训练循环；新平台只扩自己的deployment目录。
- 新评测独立于回归测试；依赖真实bucket/HWM的测试明确声明条件。

目录调整同步import、配置相对路径、提交上传和文档。提交直接上传完整`data/`元信息，
不拆成扁平文件再多次mv；模型/媒体仍读bucket，不打入源码包。
无旧目录转发层；`juice`包名、配置键、adapter ID、collection格式和checkpoint契约保留。
旧checkpoint可加载，重新启动旧配置需显式选择新路径；冻结快照不改。

ABC可选缓存的精确布局兼容映射在 `juice/dataloader/trajectory/cache_identity.json`；
仅经审查且选源输出等价的布局/来源策略迁移复用ABC代码身份，后续算法变化正常失效，
不绕过数据/tokenizer校验。RoboTwin不复用ABC任务缓存。
先跑所属目录回归，再 `make test`；离线通过不等于真实多机NCCL或仿真成功率验收。

## 分析与产物

项目分析skill在 `.codex/skills/`，按职责使用，不为同一次分析重复写报告：

| Skill | 用途 |
|---|---|
| [tensorboard](../.codex/skills/tensorboard/SKILL.md) | 事件读取、曲线展示和空dashboard排查 |
| [debug](../.codex/skills/debug/SKILL.md) | 故障证据、候选原因和最小定位 |
| [results-analysis](../.codex/skills/results-analysis/SKILL.md) | 全部已记录指标的趋势、统计与简短结论 |

分析报告、数值表和图表放 `docs/.report/<日期>/<主题>/`，仅目录占位入Git；
仿真视频、动作和逐条收据仍放 `evaluation/.result/`。文档使用小写短名，
`README.md`、`AGENTS.md` 和 `SKILL.md` 保留工具约定；源码快照与历史产物不改名。
