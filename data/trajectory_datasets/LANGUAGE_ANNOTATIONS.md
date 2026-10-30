# 语言标注：ABC英文适配与其他来源调查

**当前只适配ABC外部WAM英文段，不接其他WAM来源，不回退或混入中文。** 本文维护来源、标注字段和时间轴规则；任务形式见[任务层](../trajectory_tasks/README.md)，具体t=300/H=16样本及边界见[七任务示例](../../example/README.md)。

## ABC英文适配

只取 `instruction_variants.en`，配置仅接受 `annotations.language: en`；选第一条英文作确定性目标，其余作为改写保存，不扩成时间阶段。全局输入继续使用LMDB英文instruction，与目标子任务分别编码。动作归一化仍deferred，未启动训练。

### 覆盖与证据

- 外部根目录：`/horizon-bucket/robot_lab/users/tingyang.xiao/wam_annotation/abc_130k/`。
- 按`task/chunk/episode_UUID`清点到 **199类任务、106,165个episode条目**，全部与现有ABC **train** 目录唯一匹配；没有未匹配/歧义条目，没有匹配到val。
- **这是目录身份覆盖，不是106,165份JSON全部解析通过的结论。** 默认审计不逐文件stat全bucket；可加`--check-files`核查JSON存在性，速度较慢。
- 固定随机种子20261028，从24种不同任务各取1条：**24/24 JSON和时间轴校验通过，132个子任务段，覆盖65,169个保留步**。同批段落都有英文；再次仅核查英文及分词，24条共420条逐episode去重文本全部通过、0个unk，最长31个token含EOS。这不是全量质量验收，也未重复全量媒体扫描。
- 24条全部经过静态帧过滤；标注`index_range`仍能与保留帧纳秒时间戳精确对应，不需要按原帧/保留帧数量缩放。
- 原生LMDB的`subtask_annotations`抽查为空，与外部JSON有丰富标注并不矛盾。val继续隔离，缺英文标注不借用train标注。

初次目录/时间轴证据：`outputs/data-check/abc-wam/audit.json`；本次英文检查：`outputs/data-check/abc-wam-en/english-text-audit.json`。审计命令今后默认输出`outputs/data-check/abc-wam/audit-en.json`，不覆盖旧中文审计报告。`outputs`在本机指向JFS，其他机器按`data/dataset_info.json`登记路径访问。

### 原标注与保留字段

样本为`episode_annotation` **2.0.0**，生产模型字段为`HORIZON-OG-5.6-Luna`。这是**模型生成的弱监督**，不是已验证的人工逐帧标注；没有据此设置轨迹成功标签。

| 字段 | 内容 / 本轮用途 |
|---|---|
| `global_task_instruction` | 全局任务，样本通常英文；继续用原LMDB instruction作输入，不替换为子任务答案 |
| `subtask_segments[].instruction_variants.en` | 当前唯一子任务文字来源；默认确定性选择第一条，保留其余英文改写，不扩成多个时间阶段 |
| `subtask_segments[].instruction_variants.zh` | 原bucket保留，但不加载到任务文字、改写或段元数据，不回退使用 |
| `index_range / time_range` | 段落起止保留步 / 纳秒时间，用于对齐与窗口筛选 |
| `keyframe_grounding.source_frame_index / timestamp_ns` | 关键帧身份，额外核对同一时间轴；不是额外相机 |
| `scene_transition` | 双语阶段变化描述；当前不输出到任务或段元数据 |
| `global_context.scene_description_zh` | 整段场景及结果描述；未来caption候选，当前不送入条件，避免提前泄漏未来结果 |
| `object_catalog / caption_reference_zh` | 物体名称、颜色、位置等对象描述；尚未变成独立VQA数据 |
| `general_qa / grounding_qa / spatial_qa / temporal_qa` | 本次24条中全部为空，不能算已有QA监督 |
| `bbox_xyxy / point_xy` | 抽查的bbox均为空；不能据结构字段存在就认定有定位框监督 |

英文大多包含“动作＋物体＋位置/手臂”，例如“Open the plastic bag with both arms.”这类局部指令适合作为子任务目标。
但粒度不一致：24条中每条有1～17段，清理猫砂样本把长过程概括成一段；有些描述是场景动作概括而非细粒度控制指令。后续仍需检查漏段、左右臂、颜色指代与边界精度。

另读取并查看卷毛巾轨迹的5张主视角关键帧，物体、展开/折叠/收纳的大方向与描述一致；这不是人工标注验收，单帧检查不能验证整个动作过程或证明每个边界都准确。预览在`outputs/data-check/abc-wam/roll-towels-keyframes.jpg`。

### 适配约定

`juice/data/trajectories/abc130k_annotations.py`独立读取外部JSON，ABC专用reader和HWM reader的ABC分支复用同一套逻辑。

1. 校验`task + episode_UUID + chunk + 物理源包 + split + top相机`，不模糊匹配、不跨train/val复用。
2. 要求整数纳秒时间戳严格递增，逐段起点、内部终点及关键帧与LMDB时间戳**精确相等**；索引必须有序、不重叠且在轨迹范围内。
3. 统一半开区间`[start_step, end_step_exclusive)`：相邻段公共边界属于后段。末端等于T时没有第T帧，要求结束时间在末帧之后100ms内；仅作越界保护，不把duration或fps用于比例映射。
4. 没有英文的段不产生L目标，不拿中文或全局指令替代。JSON缺失保持V/A可用，坏JSON/错位按`on_error: skip`记录rejected且跳过L，debug用`raise`及时暴露问题；missing/rejected/empty/aligned分开报告。输入指令含中文会直接拒绝，不能随L跳过后仍流入V/A样本。
5. 数据层输出`Episode.language_segments`，`language=en`，只保留英文改写、来源、模型及数值时间/关键帧信息，不再夹带双语scene_transition或物体描述。按`.en`来源选取，并拒绝中文等非Latin字母；这不是自动翻译或通用语种识别。任务层和训练bridge均复查输入/目标，分词unk检查继续保留。
6. 外部标注不参与原有动作目录签名，复用已经发布的SQLite，不重扫/覆盖后台目录。任务索引单独记录语言段摘要，懒加载后发现段文本/边界变化会要求重建loader。

### 使用与复现

`abc130k_wam.yaml`复用ABC已发布目录；任务配置 `../trajectory_tasks/abc130k_wam_debug.yaml` 为单轨迹，`abc130k_wam_full.yaml`为全train。无标注的ABC/HWM四任务对照仍保留；HWM集合只允许ABC来源显式设置annotations override，其他family拒绝这一选项。

```bash
CUDA_VISIBLE_DEVICES='' python -m data.trajectory_datasets.audit_abc_wam
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m data.trajectory_tasks.inspect --joint --anchor 300 --check-tokenizer
```

Joint检查的卷毛巾轨迹有4,641保留步、10英文段，7任务共31,958候选；31条逐episode去重文本，0个unk、最长23token含EOS。抽样通过不保证全量无unk，训练bridge仍保留检查。归一化确认前不能由任务加载成功推断训练就绪；不在开发机运行full任务展开。

## 其他来源：仅调查，暂不适配

复用先前记录的随机train UUID，每来源2条，共**41项来源、82条抽查记录**。读取原始index、episode元数据、完整的有界episode元数据键清单及配置中的外部instruction LMDB。语言审计不解码图片、不读取动作数组、不扫描未登记的额外数据根目录，也不按“有标签”筛选样本。

**确实存在可用于语言联合生成的子任务标注，但不同来源的粒度、覆盖和时间轴不一致。** 下表比例仅代表此次抽查，不是全集标注覆盖率，也不代表文本与画面内容已经人工验收。

| 来源 | 抽查发现 | 标注粒度 / 能否直接使用 |
|---|---|---|
| RH20T，7项配置 | 14条中7条有非空`meta_data.subtask`，列表长度与保留帧数一致；另有外部`UUID/subtask` | 已有逐帧子任务文本，是优先接入候选；有空白区间，需结合图像/动作有效掩码 |
| Horizon Grasp-Anything | 2/2条有外部`UUID/subtask`，分别18段和16段 | `(end_step, text或改写列表)`；端点落在当前长度内，需统一端点闭开约定后转为分段标签 |
| BEHAVIOR操作 / 导航 | 4/4条有`skill_text`和`subtask_text` | 每个已切分LMDB part上的标量文本；是片段级监督，不是长视频内逐帧变化的标签数组 |
| AgiBot | 2/2条有`meta_data.task_info.label_info.action_config`，每条6段 | 有`start_frame/end_frame/action_text/skill`，但帧号超过当前轨迹长度，不能直接用于保留帧索引 |
| ABC-130K 原生LMDB | 2/2条有`subtask_annotations`键，但都是空列表 | 此次旧审计不包括WAM外部JSON；外部双语段已另行适配，现在只选英文，见ABC专项说明 |
| 其余来源 | 剩余58条未发现非空时序子任务标签 | RoboTwin、DROID、EgoDex、InternData、LIBERO、Table30v2、RoboCasa及其余Challenge/Horizon/AgileX来源；不能由小样本断言全集没有 |

其中RoboTwin的`instructions.seen/unseen`和DROID的多条`instructions`是整条任务的不同措辞，不是按时间排列的子任务。某条任务文字包含多个动词，也不能自行当作已知帧边界。

### RH20T：已有逐帧文本，但不能把所有外部标签原样展开

此次逐配置非空逐帧标注数量：`flexiv 0/2`、`flexiv_v2 2/2`、`ur5 0/2`、`ur5_v2 1/2`、`franka 1/2`、`kuka 1/2`、`kuka_v2 2/2`。

例如285步的Franka样本，`meta_data.subtask`也有285项，中间包括“Push the silver faucet handle forward”和“Task completed, reset the robot arm”，前后存在空白。审计记录了非空位置和变化点，不能把空白替换为全局指令。

需要注意外部LMDB的两个问题：

1. HWM `starVLA/dataloader/holobrain_dataset/lmdb/base_lmdb_dataset.py`的`StepLevelTags`注释称end为exclusive，但实现使用`bisect_left`，边界行为是inclusive；不能只根据注释转换。
2. 一个KUKA样本出现重复端点152，分别对应“Place the block on the table”和“Task complete, reset the robot arm”。这不是两个正常的非空连续区间，审计已标记`strictly_increasing=false`。优先使用已对齐的逐帧数组，重复边界的外部标签要单独处理，不能凭意愿排序或覆盖。

### Grasp-Anything：有真实分段，包含双臂同时执行的描述

1,807步样本的18段标注最后端点是1,806；1,896步样本的16段最后端点是1,895，与inclusive端点解释相符。标签包含“Use right arm to place plastic cup white into the basket.”，也有同一区间同时描述左右臂的文本。每段的5或9条文本是改写候选，不应扩成5或9个时间阶段。

### BEHAVIOR：clip级子任务可作为候选，不虚构更细的分界

例如某个376步part：`skill_text`为“pick up soap dispenser from hamper”，`subtask_text`同时描述拿取和放置。导航part也有“move to bottle of olive oil”等技能描述。全局`instruction`描述完整任务，与这些局部文字不同。

HWM的BEHAVIOR reader按UUID读取上述标量；辅助`annotation.py`支持原始skill/primitive的`frame_duration`，但**有解析器不等于当前LMDB中仍保存了整段原视频的边界**。当前样本没有发现part内部逐帧标签序列；可先使用clip关联的技能文本，但需抽帧确认语义覆盖，不能直接声称每个滑动窗口都精确对应整段subtask。

### AgiBot：有详细动作描述，当前主要缺时间轴映射

- 样本一当前493步，标注区间延伸至1,689；样本二当前684步，标注延伸至2,185。
- 描述确实包含开冰箱、靠近、取物、后退、放物、关门等子任务。
- 当前选用过滤版轨迹；此次样本的episode元数据键中未找到能把这些标注帧号映射到保留帧的明确索引。
- **不能按493/1689之类的比例缩放边界**：去静态帧通常不是均匀抽帧。要找回源转换时保留的帧索引或可对齐时间戳，否则暂不启用语言目标。

## 多来源审计复现

```bash
CUDA_VISIBLE_DEVICES='' python -m data.trajectory_datasets.audit_language
CUDA_VISIBLE_DEVICES='' python -m data.trajectory_datasets.audit_language \
  --sources rh20t_franka agibot behavior_manipulation \
  --output outputs/data-check/hwm-language/selected.json
```

默认报告 `outputs/data-check/hwm-language/audit.json`；每episode最多枚举4,096个meta键，触及上限标记不完整，空标签与失败分开。路径统一登记在 `../dataset_info.json`。这份文本字段审计不解码媒体，不将小样本结论提升为全量覆盖率。

新增标注adapter必须先解决原帧/保留帧映射与英文来源，转为有序、不重叠的半开 `LanguageSegment`；不能比例缩放、猜测边界、把空文本换成全局指令，或把目标Plan拼入输入条件。
