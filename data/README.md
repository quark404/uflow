# 数据接入：只读原路径，不复制

## 当前 baseline

- 数据：`ALLaVA-Caption-LAION-4V`，使用图片及其 caption，不使用提问提示词或 Instruct 数据。
- 来源：`/horizon-bucket/robot_lab2/datasets/ALLaVA-4V`。
- 原标注共 468670 条，默认加载时固定随机选取 **10000 条**，只在内存中保存路径和文本；图片按需读取原文件。
- **不复制图片或标注、不生成 tar、不写入 `/horizon-bucket`、不保存转换后的数据缓存。**

## 配置在哪里

`data/dataset_info.json` 按数据集名称登记：

| 字段 | 含义 |
|---|---|
| `adapter` | 原始标注的解析方式 |
| `root` | 原数据所在的绝对路径 |
| `annotation` | 相对 `root` 的标注路径；当前内置支持 JSON 数组 / JSONL |
| `image_root` | 标注中图片相对路径的基准目录，相对于 `root` |

已登记 `allava_caption_laion` 和 `allava_caption_vflan`；两者图片路径规则不同，已分别配置。

`configs/base/base_vl.yaml` 选择训练数据：

```yaml
dataset_info_path: data/dataset_info.json
train_datasets: [allava_caption_laion]
train_dataset_samples: [10000]
```

`train_dataset_samples` 与数据集名称一一对应，`0` 表示全量；各数据集内部按图片路径去重。取样由 `seed` 控制，同配置恢复训练时子集不变。初始化会流式扫描原标注做随机取样，每个训练进程读取一次；不是取文件前 10000 条。多数据集按选中样本数量混合。

## 检查是否能读取

在仓库根目录运行，不加载模型、不训练：

```bash
conda run --no-capture-output -n juice python -m scripts.data.check_dataset
```

默认解码 8 张选中图片；加 `--images 0` 检查全部选中图片。训练和检查均不会写原数据。

## 后续增加数据集

1. 在 `dataset_info.json` 添加数据集名称和原始路径。
2. 标准 `image` / `caption` 标注使用 `image_caption`；其他格式在 `juice/data/adapters/` 添加解析器，并注册到 `ADAPTERS`。每个适配器分别提供文件读取 `iter_rows` 和图文提取 `normalize`，CSV/Parquet 等也可单独接入。
3. 在训练 YAML 中选择新名称即可，训练器接收的图像与文本张量格式不变。

训练入口自动区分 `train_datasets`（原文件直读）和原有 `train_manifests`（WebDataset），两种配置不能混用。之前建立的 `raw/annotations/wds/manifests` 空目录不参与当前 baseline。

注意：长 caption 仍按模型的 `text_canvas=128` 截断；缺图/坏图会明确报错，不静默替换样本。基础配置已改为 8 卡 batch（512）；集群短程验证使用独立 smoke 配置，见 `training_submit/README.md`。
