# 数据加载

图文和轨迹共用训练器，准备方式不同。训练时按需读取媒体，不将全部图片加载到内存。
来源、数量和路径见 [图文数据](../data/vqa/README.md)、[轨迹数据](../data/trajectory/README.md)。

## 图文：LMDB 流式读取

```text
来源登记 → LMDB 分片清单 → rank/worker 分配分片
         → 按来源权重选择流 → 读图文记录并过滤 → microbatch
```

`mixed_streaming_image_text=true` 时，启动只准备分片、采样配置和固定留出身份。
worker 迭代记录，读取当前图像，按 tokenizer 检查文本。
128 是文本画布长度，12 是 QA 答案窗口（含 EOS），不是转换 LMDB 时删掉长文本的规则；
完整有效原始记录保存在库中，训练时再按实际配置筛选。

VQA 与 caption 保留不同监督：VQA 有问题和答案，caption 按图文任务比例选择生成方向。
配置登记某个来源不代表自动使用，实际来源取决于 `train_datasets`。
某个 worker 分到的来源没有可用记录时会失败，不能用“整库有数据”代替 worker 覆盖检查。

匹配当前选源的 `image_text_dedup_index` 用于去重及跨来源内容隔离。
未提供时，只保证固定留出图像在所配置 LMDB 目录内被训练排除，不保证不同库中的同图被排除。
正式训练须先确认索引与选源一致，不能将关闭去重的诊断运行当成完整隔离验收。

## 轨迹：离线任务索引＋在线窗口读取

```text
离线：来源 catalog＋动作/语言检查＋任务规则 → 紧凑任务索引 → 发布
在线：读取匹配索引 → 按任务权重随机采样 → 定位 episode/窗口 → 读取动作与图像
```

已配置 `trajectory_task_cache_dir` 的训练复用已发布索引，训练入口不现场补建；
索引不再校验源码；修改任务窗口或过滤规则的实现后，需手动重建对应索引。
缺失或版本不匹配时需先离线生成。collection 按来源保存索引后组合，ABC 也有独立索引路径。
没有配置持久索引的路线仍会在启动构建内存任务池，因此不能笼统说所有启动都免扫描。

指定 `merged_catalog` 后，来源选择、去包别名和任务索引准备直接查询合并库，不再整库读取各来源 catalog。
启动不再计算 catalog 文件哈希：有 XYZ 统计的来源复用统计表中记录的 catalog 身份；无此记录的来源使用报告身份，
旧任务索引的键可能变化，需离线重新准备。来源配置、固定验证集和归一化仍须保持一致。
训练加载不重新校验图文清单、任务索引、URDF 或相机标定的文件哈希；固定验证集、去重配方和归一化身份仍用于保持训练语义。
移除文件哈希校验后，同尺寸或结构合法的文件内容损坏不一定能被发现。

索引保存 episode 身份、长度、任务区间和必要上下文，不展开成每个窗口一条媒体文件。
任务、tokenizer、动作表示、归一化或来源身份变更可能使索引失效，不能强行沿用旧表。
命中后只读取当前样本所需数据，不在每个 step 扫描全部轨迹。
当前 19 个 RoboTwin pretrain 来源均按动作窗口读取；LMDB 未分片的数组仍需整块取出再切片。
动作/state 转换和固定归一化在数据进入模型前完成，见 [动作接口](actions.md)。
5090 配方的 `trajectory_image_read_mode=batched` 复用旧 ABC 批读方式，也支持 HWM 多来源：
当前帧与目标帧共用一次图像 LMDB 事务，返回顺序、解码及动作/state 含义不变。
训练 worker 不按来源淘汰轨迹读取器，图文 worker 也不限制已打开的 LMDB 数；
轨迹每个 HWM 来源的 LMDB 缓存仍上限 64，文件句柄和内存开销需按数据量评估。

## 并发与等待

| 参数 | 作用 |
|---|---|
| 准备 rank / I/O 线程 | 启动或离线索引构建的 CPU 并行 |
| `num_workers` | 每个 DataLoader 后台取样进程数 |
| `prefetch` | 每个 worker 提前准备的 batch 数 |
| micro / accum | GPU 每次前向大小 / 每次更新的累计次数 |

图文和轨迹有各自的 loader，验证还可能增加 worker；不能只按 GPU 数估算 CPU 和共享内存。
硬件数值统一放 [部署配置](../deployment/5090/README.md)，本页不维护另一份基线。
索引复用减少准备工作，但不能消除 bucket 首次随机读取、图片解码和 worker 排队的长尾。
诊断分别记录启动、数据等待、存储取值、解码、GPU 计算及验证/保存耗时，不把热缓存重读当成全训练加速。

实现：[图文流](../juice/dataloader/vqa/streaming.py)、[轨迹加载](../juice/dataloader/trajectory/loader.py)、
[逐来源索引](../juice/dataloader/trajectory/collection_task_cache.py)、[混合批次](../juice/dataloader/mixed.py)。
