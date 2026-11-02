# 数据接口与接入规范

接入验收与存储规则见 [数据README](../data/README.md)，代码分层见 [技术路线](../TECHNICAL_ROADMAP.md)。本页只说明reader/adapter契约，不维护处理进度或训练版本。

## 读取路径

| 输入 | 当前接口 | 注意事项 |
|---|---|---|
| 单图 VQA LMDB | `train_datasets` → `catalog.py` → `adapters/lmdb_vqa.py` | 完成标记、只读读取、一图多问；混训只接受 single-image train 来源 |
| InfoVQA / SAT 实体分区 | `lmdb_vqa` → 同一个标准LMDB读取器 | 单图、多图分开；所有>=2张的多图统一进入images_02，当前只放行单图混训 |
| Cambrian实体分片 | `lmdb_vqa`＋`storage_layout: sharded_v1` → 同一个标准LMDB读取器 | 每片保留四库；清单校验全部分片及数量，按合并图像索引采样；一个逻辑来源，不给每片独立来源权重 |
| 自下载 Caption LMDB | `train_datasets` → `lmdb_caption` → 共用 LMDB reader | 读取纯描述，不拼接 QA 提示；标记必须为 caption，不自动进入 VQA＋轨迹配方 |
| 原图与标注 | `train_datasets` → 来源 adapter | 统一图文记录，图像按需读取；保留 QA 监督元数据 |
| 已有 WebDataset tar | `train_manifests` → `juice/train/data.py` | 独立图文读取路径；目前不能与 `train_datasets` 同次混合 |

原始轨迹不是将每帧额外导出成图文文件，而是通过 Episode reader 和任务生成器接入。详见 [轨迹数据层](../data/trajectory_datasets/README.md) 和 [任务层](../data/trajectory_tasks/README.md)。

**已有bucket对象只读适配，不复制或重新转换。** 自下载JFS数据可在获准后发布到自有bucket新目录；缺少自下载图片时记录等待，不借用bucket图像补齐。图文转换与发布入口见 [图文工具](../data/image_text_lmdb/README.md)。

## VQA 接入

1. 在 `data/dataset_info.json` 按数据集登记 `locations`、`reader` 和必要的 `partitions`；`names`兼容训练配置里的来源名称，经 `load_catalog()`展开。集合候选保留manifest引用与not_selected；运行记录另放 `processing_info.json`，选入训练须显式批准。
2. LMDB 由 `index/meta/labels/image` 四库组成。来源需有匹配的 `COMPLETED.json`；一图一个 episode，全部 QA 在 timestep 0，图片编码字节只存一份。
3. 同图不同问题是不同 QA；不得按图片路径去重后只留下一个问题。保留来源 ID、问题、答案与监督边界。
4. 按实际训练 tokenizer 做语言、unknown token 和长度检查；原始标注量、落盘 QA 数、过滤后样本数分别统计。
5. 图片/标签缺失、损坏、视频/多图策略不兼容必须显式报错，不用别的样本静默替代。
6. 只有明确加入训练 YAML 的 `train_datasets` 才会被选用；新增版本还需记录预算、权重、重复与评测隔离。

`train_dataset_samples=0` 表示全候选过滤；有限预算按现有适配器策略选样，不保证是所有 QA 上的均匀抽样。混训域比例和域内来源权重分别控制，不能把候选总量当作曝光比例。

## 轨迹接入

来源 adapter 负责 Episode、原生动作字段/语义、时间戳、主相机与语言段；任务层负责条件/目标、H、stride、有效范围。适配时至少覆盖：

- train/val 分区和重复路径处理；不把多个配置视为互不相交的数据集。
- 动作与观察时间关系，不预设 `state[t]=action[t-1]`；动作归一化必须有来源依据。
- 主视角和图像可读性；英文段的帧区间与完整窗口约束。
- 不完整标签对应的任务拒绝原因；无标签不得造零值当监督。
- 真实样本抽查、边界单测和有界训练验证；读取通过不等于全量训练就绪。

训练启动协作与 I/O 优化复用 `juice/data/preparation.py`，不要在新 adapter 中另造分布式扫描器或持久化过滤缓存。

## 自有 Caption 的可选 WebDataset 打包

只用于明确获准生成派生数据的来源，不是本轮 LMDB 训练的前置操作。输入 JSONL 每行 `image`、`caption`，示例为 `data/examples/base_vl.example.jsonl`：

```bash
python -m scripts.data.pack_base_vl --jsonl /path/to/captions.jsonl \
  --out /path/to/writable/jfs/wds --manifest /path/to/writable/jfs/train.txt
```

也可用 `--images-dir` 指向图片与同名 `.txt`。输出目录必须是新的可写 JFS 目录，不写入原 bucket 或代码目录。Manifest 每行一个 tar 路径；配置真实 `train_manifest_counts`，并清空 `train_datasets` 及对应预算。

下载用 `.tar.gz` 不等于 WDS 训练样本。只读 bucket 没有 tar 时可继续走原生适配器，无需为统一格式复制全部数据。保留独立 packer 和 `configs/train/` 兼容配方，不再维护使用旧目录和论文配比的一键全量打包脚本；当前 LMDB/轨迹训练不需要先打包 tar。
