# 轨迹数据层：来源、目录与只读加载

这里回答“有哪些轨迹、怎样读取”，[任务层](../trajectory_tasks/README.md)回答“生成什么训练任务”。可复用实现统一在 `juice/data/trajectories/`，本目录只放来源配置、审计命令和说明。

单臂 EEF 3+3+1 的真实路径检查、转换实验和验收证据见 `eef_checks/README.md`；它独立于当前训练，不修改原始轨迹或评测配置。
RoboTwin Piper 双臂候选、抽样 FK 验证和默认关闭的在线转换见 [ROBOTWIN_PIPER_EEF.md](ROBOTWIN_PIPER_EEF.md)；尚未完成物理标定或后训练接入。
Piper 预训练第一、二轮选源及各来源 EEF 处理状态见 [pretrain_traj.md](pretrain_traj.md)。

## 入口与职责

| 文件 / 模块 | 职责 |
|---|---|
| `hwm.yaml` | 历史41源调查/离线准备入口，复用 `../trajectory_sources.json`；不是当前训练入口 |
| `hwm_selected.yaml` | 本轮12源，来源特定HWM动作表；读取自有bucket的固定catalog版本 |
| `HWM_DATASETS.md` | HWM全部49个原生来源、LeRobot的78个路径项及示例配方；按本体、任务、规模和状态选择预训练/后训练数据 |
| `benchmark_recipes/README.md` | LIBERO与RoboTwin2-Piper预训练/后训练选源配方；独立留benchmark示范，未验收来源不冒充可启动配置 |
| `ROBOTWIN2.md` / `robotwin2_inventory.json` | RoboTwin 2 五种机械臂版本、相关真实轨迹候选及新版HWM线索；只作统计，不改变选源 |
| `abc130k.yaml` | 已发布的独立ABC目录，保留train/val及原目录签名 |
| `abc130k_wam.yaml` | 同一ABC目录叠加外部英文段，不复制数据或改变动作目录签名 |
| `prepare.py` | 可续扫元数据目录；会执行扫描，只在需要时显式运行 |
| `publish.py` | 只将已完成的catalog/报告发布到自有bucket新版本；校验SHA256和SQLite计数，不复制媒体 |
| `status.py` | 只读已发布目录的规模/签名/状态，不扫描动作或图片 |
| `inspect.py` / `check_hwm.py` | 单来源目录抽查 / HWM多来源动作、主图和任务抽查 |
| `audit_hwm_actions.py` | 动作范围审计，结论见[ACTION_NORMALIZATION.md](ACTION_NORMALIZATION.md) |
| `audit_language.py` / `audit_abc_wam.py` | 多来源原生语言字段调查 / ABC外部英文时间轴审计，见[语言标注](LANGUAGE_ANNOTATIONS.md) |

ABC入口在 `../dataset_info.json` 的 `datasets.abc130k`，扫描和证据在 `../processing_info.json` 的 `trajectory_inventory`；其他来源与原路径调查见[TRAJECTORIES.md](../TRAJECTORIES.md)。不要将来源根目录和扫描状态复制到多套任务配置或新增“最新版本”说明。

## 已覆盖来源

**2026-11-03：ABC及本轮12源统一使用自有 `-labs/catalog/` 版本目录**。两个ABC source YAML共用新位置，ABC SQLite内容与11月1日版本一致：124,219,392字节、**106,165条train / 1,359条val**；旧位置保留。新12源目录也已全部完成并发布，路径和发布收据只维护在 `processing_info.json`。原始LMDB、图片、动作和WAM标注未复制、未修改；训练仍只取train。ABC 可选择复用下述离线任务索引，其余来源仍按各自配置准备。

bucket 文件只新增，不覆盖、不删除、不重命名。更新清单时在可写盘生成，再发布到新版本路径，不能对 bucket 路径运行 `prepare.py`；原报告内部的 JFS 路径只是生成记录。

### ABC 轨迹任务索引

轨迹任务索引记录已筛选的 episode、上下文及任务窗口引用，不复制图片或动作；训练仍按需读取源数据。它当前仅支持单个 catalog-backed ABC 来源，默认关闭。

1. 在本地可写目录用 `torchrun --standalone --nnodes=1 --nproc_per_node=<准备进程数> -m scripts.train.prepare_trajectory_cache --config <训练配置.yaml> --cache-dir <本地目录>` 离线生成，使用与训练相同的代码、数据、tokenizer 和轨迹任务配置。
2. 检查完成事件、episode 数和 SQLite 完整性，再以独占新建方式复制到自有 bucket 新目录，核对源和目标 SHA256；不要在 bucket 上生成临时文件、覆盖、删除或重命名。
3. 训练配置指定 `trajectory_task_cache_dir` 后只读：加载时验证来源、标注、配置、tokenizer、实现和索引完整性。缺失或不匹配直接报错，不自动重建；来源或契约变更须离线生成新版本。加载时仍有校验成本，并非零初始化。

分布式加载由准备组 rank0 直接从原 bucket 读取并完整校验任务索引，再通过 Gloo 内存广播给其他准备进程；不复制到本地目录，不修改 bucket 文件。读取失败或缓存不匹配会传播到整个准备组。来源及标注的原有校验不变；仅为本次两份经过回归的读取代码精确兼容旧指纹，未审批的源码变更仍使缓存失效。

2026-11-06 全量 ABC train 索引已生成并发布到 `/horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/trajectory_task_cache/abc130k_full_v0_20261106/`：106,165 条 episode，1,187,958,095 个候选任务窗口，SQLite 文件 SHA256 为 `d6b35ca328da5aea4191ff3324412fd5b3c8835e8e7004ea92c59182ff3c505e`。四卡 500 步任务 `bcloud-bj-zone1-105859bdc8d8` 已确认命中并正常结束；这是旧的逐 rank 索引读取版本，不代表新的协作读取或全量媒体已验收。协作读取对照及训练验收见 [5090 优化总结](../../training_submit/5090/optimization/README.md)。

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

来源包的声明与实际索引不一致时保持失败，不修改源数据或伪装ready。单独选择已就绪来源无需打开未选来源的目录。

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

构造episode dataset只读轻量目录；`descriptor`读元数据，`episodes[index]`才读该条完整动作，`read_image`只解码指定步主图。episode缓存有界，最多保留4个来源reader，按最近使用顺序淘汰；多worker在本进程打开只读LMDB。

`max_episodes`限制集合总数，`max_episodes_per_source`限制每来源数量，均在别名去重后应用。单来源ABC可改用 `abc130k.yaml` 或 `abc130k_wam.yaml`。抽查命令：

```bash
CUDA_VISIBLE_DEVICES='' python -m data.trajectory_datasets.inspect --samples-per-split 4
```

## 与任务、归一化的边界

全量任务入口是 `../trajectory_tasks/hwm_full.yaml`，可添加 `episode_sources: [droid, agibot]` 或通过API `selected_sources`选择；两处指定不同列表会报错。任务构建会顺序读所选全集动作及可用语言段，生成有效锚点，**比只读目录重得多**。开发机查询规模用status，不展开full任务。

原生adapter仍返回原生值，不除π、不clip、不拟合统计。ABC及本轮12源有显式HWM仿射入口；原 `hwm.yaml` 的未确认来源仍为 `deferred` 并被训练bridge拒绝。`ActionNormalizer / register_action_normalizer / normalize_episode_actions`为显式扩展接口，策略获取来源、字段、语义、metadata及有效mask，不能修改原始数组；共用正反变换与checkpoint契约，见 [动作归一化](ACTION_NORMALIZATION.md#6-uflow-的处理建议与当前状态)。旧单轨迹debug物理边界不是全集统计。

新来源实现 `discover / read_episode / read_image / close`，登记split、动作对齐与主相机，补样本/测试后再复用任务层。新增任务只修改任务层，不另存展开数据；跨源动作映射、源混合权重、持久化任务索引和冷启动优化分别验收。

## 本轮扩展：12个HWM来源

入口为 `hwm_selected.yaml` → `../trajectory_tasks/hwm_selected_full.yaml`。来源路径仍只维护在 `trajectory_sources.json`，不复制或转换bucket原始媒体。

| 来源 | 动作表 / 主相机 |
|---|---|
| `challenge`、`challenge_finetune` | AgileX默认min_max；`front` |
| `challenge_self_collect` | AgileX默认min_max；`middle` |
| `horizon_grasp_anything`、`horizon_beijing`、`horizon_beijing_piper_x` | AgileX默认min_max；`middle` |
| `horizon_shanghai`、`horizon_shanghai_fold_clothes` | AgileX默认min_max；`middle` |
| `agilex` | 同一仿射表，但保留原生观测夹爪，不虚构master；`mid` |
| `robotwin1_0` | ALOHA v1，夹爪scale/shift为0.0325/0.0125；`head_camera` |
| `robotwin2_0` | ALOHA v2，夹爪scale/shift为0.5/0.5；`head_camera` |
| `robotwin2_0_piper` | Piper独立表，夹爪scale/shift为0.5/0.5；`head_camera` |

- 与ABC复用同一Episode、任务、训练bridge：**H16、stride=1、仅主视角、英文、224×224，14维先归一化再补零到32维**。动作仍是目标观测行，窗口为 `t+1…t+16`；不是擅自改成控制命令。
- 本轮启用 `action_policy / goal_prediction / world_model / joint_va`。没有接入已验收的英文分帧子任务，不生成 `joint_la / joint_lv / joint_lva`；不能用整条指令冒充分帧标注。ABC原七任务配方不变。
- Grasp-Anything先于Beijing/Piper-X，集合仍按物理包＋UUID去重。同一轨迹不因属于两个来源重复计入。
- 五个旧失败来源显式使用 `index_length_policy: actual_records`：沿用HWM遍历索引键的方式，不把过时的 `__len__` 当作真值；兼容已核实的ASCII数字计数。空包不造轨迹，坏记录仍隔离，计数差异写入目录报告。原配置保持strict，不放宽pickle安全限制。
- 轻量目录已发布到bucket固定版本，训练不读取JFS目录。JFS仅保留离线生成和历史证据；本轮复用七个目录，重扫其余五源。**没有保存训练筛选索引或展开任务文件**，每次训练启动仍重新过滤、生成内存窗口；本轮不提交训练。
- AgileX/RoboTwin运行时按动作窗口读取所需时间分片，不再每个样本重读整条动作；完整动作检查仍在训练初始化执行。

验收记录（2026-11-03）：每来源2条，共24条真实train轨迹，原生动作、主图、四任务读取、来源仿射和32维训练契约通过；这是有界CPU检查，**不是全集动作/图片验收或GPU短训**。全量目录状态和证据只查 `processing_info.json → trajectory_inventory.hwm_selected`。

```bash
python -m data.trajectory_datasets.status \
  --config data/trajectory_datasets/hwm_selected.yaml --require-ready
python -m data.trajectory_datasets.check_hwm \
  --config data/trajectory_datasets/hwm_selected.yaml \
  --samples-per-source 2 --horizon 16 --training-contract \
  --output outputs/data-check/hwm-selected/contract-check.json
```

当前12个目录全部ready，集合去除5,839条跨源别名后为 **187,807条train轨迹**。`hwm_selected_full.yaml`选择这一完整范围，不等于训练契约全部通过：AgileX源内观测/master夹爪语义混用仍待明确，当前全量训练会按契约拒绝。调试时通过API选择来源或临时有界配置，不改full入口为单轨迹；详见[动作契约](ACTION_NORMALIZATION.md#本轮12源契约2026-11-03)。

## Catalog版本发布

训练入口只使用明确版本，不通过可变的 `latest`、软链接或JFS回退寻找清单：

```text
<自有-labs>/catalog/
  abc130k/v1_20261103_7284dcf53389/{catalog.sqlite,catalog.json,PUBLISHED.json}
  hwm_selected/v1_20261103_e96b0d2bddba/
    <source>/{catalog.sqlite,catalog.json}
    PUBLISHED.json
```

当前路径来自 source YAML；原始媒体路径仍来自来源清单。`PUBLISHED.json`记录文件大小、SHA256、来源签名和split计数；`LOAD_VALIDATED.json`记录发布后的只读加载结果。catalog报告内部旧JFS路径只是生成出处，不会作为读取或回退路径。

新版本流程：**在可写盘生成 → 全部目录ready → 发布新bucket版本 → 从bucket加载验证 → 切换source YAML**。不对当前bucket配置运行 `prepare.py`；离线配置入口在 `processing_info.json → trajectory_inventory.hwm_selected.offline_build_config`，生成下一版时使用新的可写输出目录。

```bash
python -m data.trajectory_datasets.publish \
  --config "$WRITABLE_SOURCE_CONFIG" \
  --destination "/horizon-bucket/robot_lab/users/yaoting.huang-labs/catalog/<集合名>/<新版本>"
```

发布器只复制SQLite和原报告，采用排他创建、顺序写入；不rename、不覆盖、不删旧版本、不复制原始媒体。复制前后核对哈希、SQLite `quick_check`、来源签名和实际计数，最后写 `PUBLISHED.json`。失败留下的未完成版本不能复用或覆盖，修复后另选新版本。配置只在验证通过后更新；已提交集群快照不随本地配置改变。
