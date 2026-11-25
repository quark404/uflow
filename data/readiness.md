# 大规模训练数据版本（Legacy / Frozen）

> **只读选源记录**：仅记录历史大规模配方的冻结选源，不记录清洗或发布进度；新版轨迹发布见 [trajectory/releases.yaml](trajectory/releases.yaml)。图文按原生候选标注数、轨迹按划分验证前 Catalog 轨迹数统计（`1 K = 1,000`）。

- **`2026-11-18`**：图文 `67,020.604 K`（20 源）+ 轨迹 `348.323 K`（19 源，含 `agilex`）。
- **`2026-11-18-b`**：图文同上 + 轨迹 `333.130 K`（18 源，剔除 `agilex`）。

## VQA + Caption（两版本相同，合计 `67,020.604 K`）

| 类型 | 数据集（规模 K） | 小计（K） |
|---|---|---:|
| **VQA** | Cambrian10M (`9,198.997`)、GQA (`943.000`)、Docmatix (`870.866`)、Robo2VLM (`678.034`)、COCO REM (`650.332`)、VQAv2 (`443.757`)、SAT (`151.036`)、TallyQA COCO (`135.556`)、TextVQA (`34.602`)、InfoVQA (`23.934`)、A-OKVQA (`17.055`)、COCOTextV2 (`16.210`)、OK-VQA (`9.007`) | **13,172.386** |
| **Caption** | BLIP3o Long (`29,202.153`)、PixelProse (`15,054.414`)、BLIP3o Short (`4,766.690`)、JourneyDB (`4,107.734`)、COCO train2014 (`413.986`)、ALLaVA VFLAN (`194.976`)、COCO InternVL (`108.265`) | **53,848.218** |

## 轨迹（`2026-11-18`：19 源 / `348.323 K`；`2026-11-18-b`：18 源 / `333.130 K`）

| 数据集 | 规模（K） | 备注 |
|---|---:|---|
| interna1_agile_split_aloha | 66.096 | 两版本共用 |
| horizon_beijing / horizon_beijing_piper_x | 65.605 / 49.967 | 两版本共用 |
| horizon_agilex_piper / horizon_giga_piper_x | 33.099 / 26.613 | 两版本共用 |
| horizon_shanghai_fold_clothes / horizon_wuwen_piper_x | 23.967 / 17.343 | 两版本共用 |
| `agilex` | 15.193 | **仅 `2026-11-18`** |
| table30v2_aloha / horizon_shanghai / horizon_giga_piper | 10.554 / 9.944 / 9.705 | 两版本共用 |
| horizon_shanghai_piper_x / horizon_pnp | 7.847 / 4.315 | 两版本共用 |
| horizon_shanghai_highcam / robotwin1_0 / challenge / horizon_shanghai_lowcam | 3.051 / 1.700 / 1.588 / 1.487 | 两版本共用 |
| challenge_self_collect / challenge_finetune | 0.149 / 0.100 | 两版本共用 |