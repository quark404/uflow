# 轨迹 Action / State 关节检测

> **Legacy / Frozen**：2026-11-19 候选索引的历史审计，不是新版逐源发布证明。新版见[发布台账](../releases.yaml)。

代码：`scripts/data/trajectory/check_joints.py` 和
`scripts/data/trajectory/reindex_joint_checks.py`；逐来源结果见[进度表](joint-check-progress.md)。
该批候选索引已发布到 Bucket，当时的仓库配置切换仅涉及 ABC 和 Clean2500。

## Bucket 发布

版本根目录：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/trajectory_task_cache/joint_checked_20261119T1748/`。

- `pretrain18/collection.yaml` 和 `pretrain18/tasks.yaml`：18 源组合，不含 `agilex` 和 Robotwin2；
  各来源索引在 `pretrain18/indexes/<数据集>/tasks.sqlite`。训练读取时组合这些独立文件，
  并复用原有的合并 episode catalog，并不是将所有任务索引合为一个 SQLite。
- `posttrain/robotwin2_clean_2500/indexes/`：Clean2500 五任务索引；不属于上述 18 源。
- `pretrain/abc130k/abc-tasks.sqlite`：ABC 原单源筛查索引；不属于上述 18 源。
- 18 份完整单源索引：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/juice_artifacts/trajectory_task_cache/joint_single_20261119T1803/indexes/<数据集>/tasks.sqlite`；
  以该 `indexes/` 为单源配方的 `trajectory_task_cache_dir`。发布回读记录及 JFS 原始索引位于
  `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/joint-check/20261119-single-v1/`。
- Bucket 的 18 源组合及 Clean2500 索引已通过本机实际索引读取；尚未在其他服务器实测训练。
  发布记录和源文件在 `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/joint-check/publish-joint_checked_20261119T1748/`。
- 这些文件按 18 源组合去重后的实际选源生成。`horizon_shanghai_highcam` / `lowcam`
  仅含组合选中的 3,051 / 1,487 条；完整单源索引分别为 27,018 / 11,431 条，
  已复用原检测结果过滤并逐块核验。其他 16 源的组合选源与完整单源的轨迹 ID 和长度逐项一致，
  复用了已筛选索引。两套索引不可混用：18 源组合必须使用 `pretrain18/indexes/`，
  单独选源使用 `joint_single_20261119T1803/indexes/`。改变组合后仍需确认跨源去重和任务规则匹配。
- 单源任务索引在训练/验证划分之前生成；当前 EEF8 XYZ 统计绑定原组合的 92 条验证轨迹，
  单独训练一个来源时不能直接沿用该验证配置。单源索引可读取不等于单源训练已验收，
  需先解决验证集与统计的对应关系，不能为了绕过检查关闭验证。
  按 `(pack, uuid)` 核对发现，完整 `lowcam` 和 `highcam` 各含 5 条原组合验证轨迹的跨源别名；
  必须按物理轨迹隔离验证，重新核对完整单源 XYZ 统计的拟合范围。
- `horizon_giga_piper_x` 的经验阈值过滤仍待复核；发布仅表示候选结果可读取，
  不代表全部异常已确认或数据通过正式训练验收。

## 2026-11-19 新索引

- RoboTwin pretrain 的不含 `agilex` 配方：18 源、333,130 条训练选中轨迹，生成 18 份任务索引，
  共剔除 76,344 个窗口、保留 1,142,217,826 个窗口；位置为
  `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/joint-check/20261119-v2-pretrain/indexes/<数据集>/tasks.sqlite`。
- Clean2500：基于当前五任务训练的原索引生成新索引，保留全部 2,586,435 个窗口；
  `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/joint-check/20261119-v2-clean2500/indexes/robotwin2_clean_2500/tasks.sqlite`。
  全部 2,500 条轨迹的 action 第 0 帧为无前驱 NaN 占位；训练从 anchor 后的第 1 帧读取 action，
  因此这些占位不进入训练，也没有因其剔除窗口。独立 observed state 未检出异常。
- 两批索引已用原索引逐块对比过滤规则；18 源已通过训练的多来源索引组合入口读取。
  Clean2500 五种任务还实读了首帧样本，
  action/state 及归一化结果有限，原/新索引的 100 条验证轨迹一致且与训练隔离。
  这不是完整训练或全媒体验收，其他来源未做全量训练读取。
- 高/低摄像头先前索引数量不匹配：单源扫描包含其他来源的共享轨迹，而训练选源跨来源去重。
  新索引按实际训练集合及 `(pack, key, uuid, length)` 重映射已有扫描，未重新扫描。
- `horizon_giga_piper_x` 7 条轨迹有 14,727 个候选异常步，均为第 14 维夹爪（索引 13）超阈值，
  原值约 -0.584 至 -0.350，按 HWM 夹爪 scale/shift 归一化约为 -16.1 至 -10.0；
  7 条来自同一采集编号，其中 5 条连续轨迹整段超阈值且数值持续向负方向漂移。
  对应剔除 73,884 个窗口。应复核该源夹爪的原始单位与归一化参数；
  经验阈值不能证明这些都是坏数据，新索引需审核后再用于正式训练。
- `challenge`、`horizon_agilex_piper`、`horizon_shanghai` 分别有 20、22、2 个候选异常步，
  分别剔除 1,188、1,134、138 个窗口。`horizon_agilex_piper` 与已排除的 `agilex` 是不同来源。
- 这些其他来源出现约 -293、33,000 的关节值及夹爪极值，过滤对应被读取的窗口有明确依据。
- 原扫描的 31 个来源共 545,689 条轨迹（逐来源计数，可能重复）；ABC 原扫描已生成索引且无异常，
  `rh20t_flexiv` / `rh20t_flexiv_v2` 分别有 16 / 8 个候选异常步，但尚无本轮对应任务索引。
- `agilex` 已因既有数据问题排除；`agibot`、`horizon_grasp_anything`、`interna1_arx_lift2`
  因 catalog 不完整或含失败包未扫描。LIBERO、RoboCasa、BEHAVIOR 的 9 个来源目前不支持此检测。
  RoboTwin2 五种原始本体按先前决定沿用原索引、未扫描；新接入的 RoboDojo 不在本次队列中。

每批 `summary.json` 和 `work/<数据集>/progress.json` 记录选源与窗口数，
异常步、维度和原值存于同目录 `joints.sqlite`。索引只适配所用选源和任务规则；
其他配方不能直接视为已筛选。集群使用 bucket 路径，不直接读取 JFS。

## 检测范围和使用

检测 train split 原始关节与夹爪的非有限值，以及按来源 joint 的 scale/shift 归一化后
绝对值大于 10 的候选异常；10 是经验排查阈值，不是硬件极限或安全认证。
Clean 2500 分别读取 action 和 observed state；其他已扫描来源的 observed 关节用于 state，
action 的关节来自同一字段，部分来源的 action 夹爪来自 master 字段。该检测不覆盖 EEF XYZ、
图像、时序抖动、数据语义或所有潜在异常。

每个来源按对应原任务索引过滤：有 action 的窗口剔除读取异常 action 的窗口；
state 异常 anchor 对有/无 state 的训练均保守剔除。无 action 的 `goal_prediction` /
`joint_lv` 不因 action 异常剔除；padding 不读取未来越界步。不同任务规则仍须处理各自原索引。

```bash
python -m scripts.data.trajectory.check_joints \
  --task-config data/trajectory/tasks/robotwin.yaml --source <数据集> \
  --index-root <原任务索引目录> \
  --work-dir <JFS关节检测工作目录> --output-dir <JFS新索引目录> \
  --ranks 32 --io-threads 16 --normalized-limit 10
```

ABC 可用 `--index <原SQLite文件>`；只扫描时使用 `--scan-only`，不传索引或输出目录。
扫描参数和轨迹身份须与续跑记录一致。使用前先复核异常、验证与训练规则及数据加载匹配，
再经授权发布到新的 bucket 版本并验证服务器访问；不得覆盖原始数据或旧 bucket 索引。
已完成的单源扫描可通过 `python -m scripts.data.trajectory.reindex_joint_checks --help`
按完整训练选源重映射并生成新索引，不必重复扫描。
