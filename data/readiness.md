# 大规模训练数据版本

仅记录大规模训练配方的冻结选源，不记录清洗或发布进度；新版轨迹发布见[发布台账](trajectory/releases.yaml)。
图文按原生标注候选数、轨迹按划分验证集前的 Catalog 轨迹数统计；1 K = 1,000 条。

## VQA + Caption

2026-11-18：**67,020.604 K**（VQA 13,172.386 K，Caption 53,848.218 K）。
2026-11-18-b：**67,020.604 K**（VQA 13,172.386 K，Caption 53,848.218 K）。

| 数据名称 | 数据大小（K） | 类型 | 使用版本 |
|---|---:|---|---|
| VQAv2 | 443.757 | VQA | 2026-11-18、2026-11-18-b |
| GQA Balanced | 943.000 | VQA | 2026-11-18、2026-11-18-b |
| TextVQA | 34.602 | VQA | 2026-11-18、2026-11-18-b |
| A-OKVQA | 17.055 | VQA | 2026-11-18、2026-11-18-b |
| Robo2VLM | 678.034 | VQA | 2026-11-18、2026-11-18-b |
| Cambrian10M | 9,198.997 | VQA | 2026-11-18、2026-11-18-b |
| SAT | 151.036 | VQA | 2026-11-18、2026-11-18-b |
| InfoVQA | 23.934 | VQA | 2026-11-18、2026-11-18-b |
| Docmatix | 870.866 | VQA | 2026-11-18、2026-11-18-b |
| COCO REM | 650.332 | VQA | 2026-11-18、2026-11-18-b |
| COCOTextV2 | 16.210 | VQA | 2026-11-18、2026-11-18-b |
| OK-VQA | 9.007 | VQA | 2026-11-18、2026-11-18-b |
| TallyQA COCO | 135.556 | VQA | 2026-11-18、2026-11-18-b |
| BLIP3o Long | 29,202.153 | Caption | 2026-11-18、2026-11-18-b |
| BLIP3o Short | 4,766.690 | Caption | 2026-11-18、2026-11-18-b |
| JourneyDB | 4,107.734 | Caption | 2026-11-18、2026-11-18-b |
| COCO train2014 | 413.986 | Caption | 2026-11-18、2026-11-18-b |
| PixelProse | 15,054.414 | Caption | 2026-11-18、2026-11-18-b |
| ALLaVA VFLAN | 194.976 | Caption | 2026-11-18、2026-11-18-b |
| COCO InternVL | 108.265 | Caption | 2026-11-18、2026-11-18-b |

## 轨迹

2026-11-18：**348.323 K** 条轨迹。
2026-11-18-b：**333.130 K** 条轨迹。

| 数据名称 | 数据大小（K） | 类型 | 使用版本 |
|---|---:|---|---|
| challenge | 1.588 | Traj | 2026-11-18、2026-11-18-b |
| challenge_finetune | 0.100 | Traj | 2026-11-18、2026-11-18-b |
| challenge_self_collect | 0.149 | Traj | 2026-11-18、2026-11-18-b |
| horizon_beijing | 65.605 | Traj | 2026-11-18、2026-11-18-b |
| horizon_beijing_piper_x | 49.967 | Traj | 2026-11-18、2026-11-18-b |
| horizon_shanghai | 9.944 | Traj | 2026-11-18、2026-11-18-b |
| horizon_shanghai_fold_clothes | 23.967 | Traj | 2026-11-18、2026-11-18-b |
| agilex | 15.193 | Traj | 2026-11-18 |
| robotwin1_0 | 1.700 | Traj | 2026-11-18、2026-11-18-b |
| table30v2_aloha | 10.554 | Traj | 2026-11-18、2026-11-18-b |
| interna1_agile_split_aloha | 66.096 | Traj | 2026-11-18、2026-11-18-b |
| horizon_pnp | 4.315 | Traj | 2026-11-18、2026-11-18-b |
| horizon_shanghai_lowcam | 1.487 | Traj | 2026-11-18、2026-11-18-b |
| horizon_shanghai_highcam | 3.051 | Traj | 2026-11-18、2026-11-18-b |
| horizon_shanghai_piper_x | 7.847 | Traj | 2026-11-18、2026-11-18-b |
| horizon_giga_piper | 9.705 | Traj | 2026-11-18、2026-11-18-b |
| horizon_giga_piper_x | 26.613 | Traj | 2026-11-18、2026-11-18-b |
| horizon_agilex_piper | 33.099 | Traj | 2026-11-18、2026-11-18-b |
| horizon_wuwen_piper_x | 17.343 | Traj | 2026-11-18、2026-11-18-b |
