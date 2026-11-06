# V0 图文和轨迹读取：设计与小范围验证

## 参考与方案

- UniWAM `8dcd340` 的 README 描述预训练混合机器人、人类和 VQA；公开的训练数据工厂仅提供 RoboTwin/LIBERO 后训练加载器，不足以还原其预训练混合及采样实现。
- JUICE-Code-pre `1bc0e5f` 将 WebDataset 分片按 `(rank, worker)` 分配，逐分片读取并使用有界 shuffle buffer；继续训练按 checkpoint step 换种子，不保证逐样本精确续读。
- 建议保留现有 ABC-130K 轨迹随机索引和按窗口惰性读取；图文借鉴分片和有界 buffer，但直接读取已转换的 bucket LMDB，不改 bucket 数据。VQA、caption 和轨迹的目标、来源权重与域比例都应明确配置，不能把“可访问全部候选”理解为每条样本等概率。
- 当前流式实现仅为实验：默认关闭，不能替代 O05CL。分片固定分配给 worker，各 slot 的有效记录数和过滤率可能不均，因此不同记录曝光概率与旧随机索引不同；shuffle buffer 大小也会影响局部混合程度。

## 数据范围

`../configs/v0_bucket_dataset_info.json` 注册旧五源 VQA、Cambrian 单图 train QA 和四源 caption。完成标记给出的候选对数：VQA 11,315,445，caption 38,490,563；合计 49,806,008。它们是原始候选数，不是过滤后训练量或去重后的唯一数。Cambrian 限 `images_01`，不包括多图或视频；caption 会按配置截断至文本画布。过滤规则及源之间可能重叠，不能称为所有库存数据。

## 2026-11-06 本地检查

- 只读 bucket、真实 Flan-T5 tokenizer：此前分别抽样读通旧五源 VQA 与四源 caption；本轮读通 Cambrian 和 `coco_qa` 两种物理来源及 sequential image keys。仅为小样本，不等于遍历或完整性验收。
- 全部 10 个来源的清单与候选计数读取耗时 0.856 秒；集合成员在首次访问时再核验完成标记、来源和文件大小，不代表已校验所有分片。
- 真实图文数据、ABC-130K 8 个 episode、2 个 worker、micro=2、buffer=4：构建 loader 7.538 秒，读取 10 个图文/轨迹交替窗口 11.160 秒，20 个图文样本覆盖 8 个来源。以真实 tokenizer、微型 CPU 模型和模拟图像/文本编码器完成一次混合反向及 optimizer step；不能作为真实模型 loss、吞吐、显存或收敛结论。
- BLIP3o Long 单进程首样本，buffer 4 为 0.487/0.725 秒，64 为 0.928/0.978 秒，1000 为 9.099/8.781 秒；每组两次，缓存及共享存储条件未控制。大 buffer 每 worker、每来源首次填充可能带来延迟，但这些数字不是 GPU 吞吐对照，不能据此确定正式 buffer。
- 90 项 CPU 回归通过，含分片覆盖、来源核验、caption 任务 mask/反向、两 worker 来源权重及混合梯度检查。

## 正式使用前必须处理

1. 实验流当前主动拒绝 validation：需要固定且可复现的图文留出清单、训练排除和 fingerprint，并明确 QA 级还是图片级隔离；轨迹继续保留已有 episode 留出。
2. 需要明确 VQA/caption/轨迹曝光预算、来源权重、分片不均与过滤后的实际分布；不能声称与旧随机抽样或 JUICE-pre 完全等价。
3. 当前 caption 走 VLA 桥接目标，任务分配、角色条件及损失归一化均不同于 JUICE-pre 原生训练；图像使用拉伸 resize，而 JUICE-pre 使用短边 resize 加中心裁剪。需分别验证训练目标和图像预处理，不能只看能否反向。
4. 当前续训按 step 换随机种子，不保存 worker buffer/游标，无法保证中断前后与不中断逐样本一致。增加 caption objective 会改变模型 objective embedding 大小，旧 checkpoint 不能直接作为严格 resume。
5. 本地仅做小范围 CPU 检查，尚未做真实编码器、GPU、分布式、完整数据扫描及 500 step 稳定性验收；正式配方不要直接启用该实验开关。
