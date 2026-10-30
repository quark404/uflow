# 数据进度与 TODO

更新：**2026-10-29**。本页只维护完成状态与待办；数量见 [数据总览](../README.md#数据概况汇报口径)，实际训练选源见 [版本台账](TRAINING_DATASETS.md)，路径见 [dataset_info.json](dataset_info.json)。

## 已完成

| 范围 | 当前状态 |
|---|---|
| 基础四源 VQA | LMDB 读取与混训接通，本地短测通过；已选入提交的 32 卡配方 |
| ABC-130K | 全 train 候选、英文 WAM、主视角、七任务、HWM 归一化与 padded32 接通 |
| full load 优化 | 多 rank 协作＋批量 LMDB＋有界 I/O；选定 32×16，本地 ABC 全量端到端约 7 分钟；四节点待验收 |
| Cambrian | 已下载17源全部转好 LMDB；16个 train 格式来源登记，COCO review / caption 隔离，未选入现有训练 |
| 其他 HWM 轨迹 | 统一 reader、来源清单与 full 选源入口已适配/抽查；不等于每源动作契约及训练都已验收 |
| 其他 VQA / 评估集 | 部分完成格式抽查；RoboVQA、Robo2VLM、RefCOCO、NLVR2及空间评估不在当前配方 |

## 下一步

- [ ] **32 卡全量验收**：确认冻结源码/挂载/运行状态，记录全量 VQA＋ABC 启动耗时、100 步和真实恢复结果；不把本地 CPU 测试当集群验收。
- [ ] **Cambrian 下一版选源**：统计实际混训英文/分词/长度过滤量；处理与基础源重复、评测隔离及许可；确认预算和权重后新增训练版本。
- [ ] **保留隔离**：复核57个未匹配 probe 哈希；COCO review 不放行；caption 分类、缺图与是否使用另行确认。
- [ ] **扩展轨迹**：逐源核对 catalog 的 ready/failed/issues、图像和动作时间语义；归一化需对应 HWM 参数或明确依据，不能套 ABC 表。
- [ ] **新增语言目标**：只有可靠英文分段标注的来源才启用语言联合任务；不回退中文，不猜测段边界。
- [ ] **采样 I/O 优化**：解决 cache miss 读取整条轨迹再取 H16 的放大，保持任务结果不变；按 [技术路线](../TECHNICAL_ROADMAP.md) 验收。

## 专题入口

[Cambrian](juice_pretrain_vqa/README.md) · [bucket VQA](bucket_vqa_lmdb/README.md) · [轨迹来源](TRAJECTORIES.md) · [归一化](trajectory_datasets/ACTION_NORMALIZATION.md) · [英文标注](trajectory_datasets/LANGUAGE_ANNOTATIONS.md) · [任务规则](trajectory_tasks/README.md)

ALLaVA Caption、旧直读检查和其他动作接口保留兼容入口，不因代码存在就自动追加数据或重启长训。
