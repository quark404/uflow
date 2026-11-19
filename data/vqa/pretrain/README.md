# 图文预训练数据来源

按数据集或同源系列对应 `juice/dataloader/vqa/<名称>/`；QA 和 caption 同属图文，但监督不同。
所有现有来源暂归此目录管理；review、validation 和评测专用分区仍保持原有隔离，不能自动加入训练。
各页说明用途和限制，不复制路径、实时进度或训练配比：
[来源登记](../datasets.json) 是路径和分区入口，[处理进度](../progress.yaml) 是转换快照，
[数据总表](../README.md) 记录已核实数量；正式选源以训练配置为准。

| 类别 | 数据集 |
|---|---|
| 通用问答 | [VQAv2](vqav2/README.md)、[GQA](gqa/README.md)、[A-OKVQA](aokvqa/README.md)、[OK-VQA](okvqa/README.md)、[TallyQA](tallyqa/README.md) |
| 文字与文档 | [TextVQA](textvqa/README.md)、[InfoVQA](infovqa/README.md)、[Docmatix](docmatix/README.md)、[VisualWebInstruct](visualwebinstruct/README.md) |
| 空间与具身 | [SAT](sat/README.md)、[Robo2VLM](robo2vlm/README.md)、[RoboPoint](robopoint/README.md)、[RoboSpatial](robospatial/README.md)、[What'sUp](whatsup/README.md)、[RefCOCO](refcoco/README.md)、[NLVR2](nlvr2/README.md) |
| COCO 系列 | [COCO 2014](coco2014/README.md)、[InternVL](coco_internvl/README.md)、[Karpathy](coco_karpathy/README.md)、[REM](cocorem/README.md)、[TextV2](cocotextv2/README.md) |
| 描述与聚合 | [Cambrian10M](cambrian10m/README.md)、[BLIP3o](blip3o/README.md)、[JourneyDB](journeydb/README.md)、[PixelProse](pixelprose/README.md)、[ALLaVA](allava/README.md)、[DALL-E 3](dalle3/README.md) |
| 视频 | [RoboVQA](robovqa/README.md)；其他视频准备状态见 [video.md](../video.md) |
