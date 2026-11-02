# 轨迹数据层：来源、目录与只读加载

这里回答“有哪些轨迹、怎样读取”，[任务层](../trajectory_tasks/README.md)回答“生成什么训练任务”。可复用实现统一在 `juice/data/trajectories/`，本目录只放来源配置、审计命令和说明。

## 入口与职责

| 文件 / 模块 | 职责 |
|---|---|
| `hwm.yaml` | 统一集合入口，复用 `../trajectory_sources.json` 的41项来源定义，不依赖导入HWM |
| `abc130k.yaml` | 已发布的独立ABC目录，保留train/val及原目录签名 |
| `abc130k_wam.yaml` | 同一ABC目录叠加外部英文段，不复制数据或改变动作目录签名 |
| `prepare.py` | 可续扫元数据目录；会执行扫描，只在需要时显式运行 |
| `status.py` | 只读已发布目录的规模/签名/状态，不扫描动作或图片 |
| `inspect.py` / `check_hwm.py` | 单来源目录抽查 / HWM多来源动作、主图和任务抽查 |
| `audit_hwm_actions.py` | 动作范围审计，结论见[ACTION_NORMALIZATION.md](ACTION_NORMALIZATION.md) |
| `audit_language.py` / `audit_abc_wam.py` | 多来源原生语言字段调查 / ABC外部英文时间轴审计，见[语言标注](LANGUAGE_ANNOTATIONS.md) |

ABC入口在 `../dataset_info.json` 的 `datasets.abc130k`，扫描和证据在 `../processing_info.json` 的 `trajectory_inventory`；其他来源与原路径调查见[TRAJECTORIES.md](../TRAJECTORIES.md)。不要将来源根目录和扫描状态复制到多套任务配置或新增“最新版本”说明。

## 已覆盖来源

**2026-11-01：ABC 清单已按授权复制到 bucket 新版本目录**，两个 ABC source YAML 均已引用；数据入口在 `dataset_info.json`，SHA256和报告在 `processing_info.json`。仅新增 `catalog.sqlite`（124,219,392 字节）及原报告，SHA256 与 JFS 原件一致，SQLite `quick_check=ok`；原始 LMDB、图片、动作和 WAM 标注未复制、未修改。清单为 **106,165 条 train / 1,359 条 val**，训练只取 train，运行时继续重新过滤与构造任务。

bucket 文件只新增，不覆盖、不删除、不重命名。更新清单时在可写盘生成，再发布到新版本路径，不能对 bucket 路径运行 `prepare.py`；原报告内部的 JFS 路径只是生成记录。

截至2026-10-28，12类reader、41项配置已接入；每项抽查2条train轨迹，共82条、43,631步、246张主图和328个四任务样本通过。**这是抽样读取，不是全量媒体/动作验收或联合训练就绪。** 额外LeRobot overlay、AgiBot历史副本和无确定路径的EgoSuite不在这41项配置内。

所有来源仅暴露逻辑主相机 `top`；实际相机名保留在metadata，不读取其他视角。

| 来源族 | 配置数 | 原生动作/目标维度 | 读取方式与主视角 |
|---|---:|---|---|
| RoboTwin 1.0/2.0 | 6 | 14 / 16 | 观测关节及夹爪；`head_camera` |
| ABC-130K | 1 | 14 | 观测关节、master夹爪；`top` |
| AgileX / Challenge / Horizon | 9 | 14 | 观测关节、可用时替换master夹爪；`front / middle / mid` |
| AgiBot | 1 | 20 | 保留双臂、夹爪、头部和机身原始维度；`head` |
| DROID | 1 | 8 | 7关节+夹爪，skip_action只置无效、不压缩时间轴；固定外部相机`ext1` |
| EgoDex | 1 | 3×命名关键点数，抽到204 | 世界坐标XYZ目标，保留完整transform/confidence；`camera` |
| InternData A1 | 2 | 14 | 支持Torch tensor pickle及时间分片；`head` |
| LIBERO | 4 | 7 | 原生绝对EE控制命令；`agentview`，处理原始BGR及上下翻转 |
| Table30v2 | 4 | 7 / 14 | 保留各机器人关节顺序；`cam_global / cam_high` |
| BEHAVIOR | 2 | 23 | 20维观测关节+3维底盘轨迹，原robot_action另存；`rgb_head` |
| RH20T | 7 | 7 / 8 | 排除wrist后固定排序首个外部相机；图像时间误差≥200ms置无效 |
| RoboCasa | 3 | 7 | 原生OSC 6维+夹爪，保留观测EE姿态；`robot0_agentview_left` |

这是**来源覆盖与原生读取适配，不是复制HWM最终训练张量**：不做FK、噪声、上采样、跳到下一运动时刻或强行映射到14维。BEHAVIOR保留导航，AgiBot保留头部，EgoDex不虚构机器人控制标签。

## 时间、语言与划分约定

- `action_targets[s]`对齐第s个目标观测。观测型目标保留索引；LIBERO/RoboCasa在t发出的控制命令移到t+1，首行无效，末条无后继帧的命令仅留在原生字段。H以保留步计，不冒充固定秒数。
- `Episode.observations`保留实际读取的状态/控制/关键点；metadata声明字段、单位、坐标系、主相机、语言与时间来源。完全无语言记录issues，不生成指令。任务层只接受英文，不回退中文。
- ABC的train/val、EgoDex的test隔离；其他来源不擅自划val。RoboCasa保留mobile/mimicgen过滤。Challenge历史UUID映射后再读语言库。
- 单来源重复UUID的所有行均排除；集合中别名共享的“物理包＋UUID”按配置顺序只保留一次。这不是跨路径内容去重；选源顺序不改变归属规则。
- EgoDex名称读取meta全局键 `transform_names`；部分旧metadata长度未更新时，以index和实际数组一致性校验为准。

## 目录准备与状态

目录只检查index和episode头、长度、语言及主相机声明，不全量解码图片或读取动作分片。空包、episode issues和包级失败分别记录；包失败阻止正式加载，未知数量不写成0。

```bash
CUDA_VISIBLE_DEVICES='' python -m data.trajectory_datasets.status
CUDA_VISIBLE_DEVICES='' python -m data.trajectory_datasets.status \
  --sources droid agibot --require-ready \
  --output outputs/data-check/hwm-full/selected-status.json
```

`ready`表示目录完成、签名匹配且无包失败；`missing / failed / stale / unreadable`不能绕过。状态按每来源独立计数，尚未去除跨来源别名，不能直接相加。实时状态以该命令及JFS进度报告为准，不在README维护PID或“仍在运行”的断言。

2026-10-28记录过RoboTwin2.0的 `agilex_demo_clean` 声明100、实际4,474条索引的包失败；未修改源数据或伪装ready。单独选已就绪来源无需打开未选来源的目录。

确需准备目录时，先检查JFS的 `scan.pid / scan.log / collection-progress.json`，不要与既有扫描重复启动：

```bash
CUDA_VISIBLE_DEVICES='' python -m data.trajectory_datasets.prepare \
  --config data/trajectory_datasets/hwm.yaml \
  --work-dir outputs/data-check/hwm-catalog --workers 1
```

工作库在JFS，每包提交、单进程锁保护，重跑复用签名未变的包并重试失败包。扫描完成后发布 `catalog.sqlite / catalog.json`，loader不读扫描中的工作库。来源/划分/相机改变要新建目录版本；不要为了改任务H或添加ABC英文段而重扫已有动作目录。

独立ABC扫描快照见 `abc130k_summary.json`：938包、train 106,165条、val 1,359条，302,500,990个保留步；另有8条轨迹全部动作和24张主图抽查。这份轻量证据快照保留，不作后台进度表。

## 各来源full：统一入口

**full是所选train路径经过原过滤/去重后的全部合格轨迹，不合并train/val/test。** 默认不设episode上限；`selected_sources`支持单源、多源或省略为全集。

```python
from juice.data.trajectories import build_episode_dataset

episodes = build_episode_dataset(
    "data/trajectory_datasets/hwm.yaml", split="train", selected_sources=["droid"],
)
try:
    print(len(episodes))
    reference, header = episodes.descriptor(0)
    episode = episodes[0]
    with episodes.read_image(0, step=0) as image:
        print(reference.uuid, header["instruction"], episode.action_targets.shape, image.size)
finally:
    episodes.close()
```

构造episode dataset只读轻量目录；`descriptor`读元数据，`episodes[index]`才读该条完整动作，`read_image`只解码指定步主图。episode缓存有界，切换来源关闭上个reader，多worker在本进程打开只读LMDB。

`max_episodes`限制集合总数，`max_episodes_per_source`限制每来源数量，均在别名去重后应用。单来源ABC可改用 `abc130k.yaml` 或 `abc130k_wam.yaml`。抽查命令：

```bash
CUDA_VISIBLE_DEVICES='' python -m data.trajectory_datasets.inspect --samples-per-split 4
```

## 与任务、归一化的边界

全量任务入口是 `../trajectory_tasks/hwm_full.yaml`，可添加 `episode_sources: [droid, agibot]` 或通过API `selected_sources`选择；两处指定不同列表会报错。任务构建会顺序读所选全集动作及可用语言段，生成有效锚点，**比只读目录重得多**。开发机查询规模用status，不展开full任务。

原生adapter仍返回原生值，不除π、不clip、不拟合统计。ABC已确认并接入HWM固定仿射表，其他未确认来源仍为 `deferred` 并被训练bridge拒绝。`ActionNormalizer / register_action_normalizer / normalize_episode_actions`为显式扩展接口，策略获取来源、字段、语义、metadata及有效mask，不能修改原始数组；ABC共用正反变换与checkpoint契约，见 [动作归一化](ACTION_NORMALIZATION.md#6-uflow-的处理建议与当前状态)。旧单轨迹debug物理边界不是全集统计。

新来源实现 `discover / read_episode / read_image / close`，登记split、动作对齐与主相机，补样本/测试后再复用任务层。新增任务只修改任务层，不另存展开数据；跨源动作映射、源混合权重、持久化任务索引和冷启动优化分别验收。
