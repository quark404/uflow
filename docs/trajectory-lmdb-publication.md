# 轨迹 LMDB 接入与发布

新接入使用独立相机帧的 LMDB。三视角按 `head_camera`、`left_camera`、`right_camera` 分键存储，训练读取后才通过共享 Mosaic 逻辑拼接。历史 LMDB 读取保持兼容；旧 Clean2500 Parquet/MP4 路径仅保留给历史单源配置，不与 LMDB 混训。

## 转换与质检

Clean2500 的新版转换器需要 PyAV（`robotwin-raw` extra）；训练读取 LMDB 不依赖 PyAV。转换前准备：

- `splits.json`：以 `clean_NNNNNN` 为键，为每个入库候选 episode 明确声明 `train`、`holdout`、`val` 或 `test`。`holdout` 落入物理 `val` pack，绝不与训练帧共用 pack。
- `policy.json`：分别声明 `action` 和 `state` 的 `fields`、`semantics`、通道分组、物理 `bounds` 及 `step_thresholds`。分组支持 `joint`、`xyz`、`quaternion`、`rotation_6d`（连续两组 3D 轴向量）、`unit_gripper`、`encoder_gripper`。关节和原始编码器夹爪必须提供明确限位；单位夹爪固定在 `[0,1]`。适用的 `joint` / `xyz` / `rotation` 步差阈值各为 `[warn, fail]`，单位分别是关节弧度向量范数、位置原始单位、弧度。限位由源维护方确认，不把语料极值冒充物理限位。
- Clean2500 使用原生 14D 双臂关节字段：每臂六个关节加一个单位夹爪。动作语义为 `lerobot_action_from_previous_observation`，状态为 `observed_joint_position`，不可互相替代。

```bash
python -m scripts.data.trajectory.convert_robotwin_clean \
  --output "$NEW_JFS_VERSION" --camera-layout t_mosaic_3view \
  --split-manifest splits.json --action-policy policy.json
```

转换固定使用原分辨率无损 PNG，按相机和帧独立存储；不缩边、不做有损压缩或离线拼图。新版输出必须是新目录；有限 `--limit-episodes` 验证可输出到 `/tmp`。转换检查每个视角的 PTS、帧数和标签时间对齐。`qa_report.json` 记录拒收项、告警、通过硬门禁的全量分位数及尾部异常 episode；分位数离群本身不自动删帧。`norm_stats.json` 只拟合通过门禁的训练集；动作末帧没有目标观测，不用于拟合动作统计。默认 `p1/p99`，可用 `--normalization-percentile 0.5` 切至 `p0.5/p99.5`。旋转不缩放，近常数通道采用单位尺度。超出分位数的合法值允许映射到 `[-1,1]` 之外，不裁剪。

## 发布、建索引与交付

经授权后才运行 `publish_robotwin_clean`，目标必须是专用 Bucket 根下的全新版本。发布复查所有必需视角的帧键、逐帧 PTS 证据和已接受动作，按持久化训练数组重验统计量；先写 `qa_report.json` 和 `norm_stats.json`，最后原子写入 `PUBLISHED.json`。未完成的版本不可建索引或加载。

新源在 source config 或 source bundle 中声明 `publication_root` 和 `camera_layout`。独立 source config 的 split pattern 指向 `<publication_root>/packs/<split>/*`；collection 的 bundle 自动从收据生成这些 pattern。使用物理验证 split 时 bundle 内的 `validation_episodes` 留空，禁止事后在已参与拟合的训练 pack 中重划 holdout。发布的原生关节统计自动绑定对应 LMDB 版本，Clean2500 默认提供 14D 动作和独立的 14D 状态。切换到 EEF 表示须另用匹配该表示的统计，不把关节统计套在 XYZ 或四元数上。动作模型使用原生 `.pt` 交付；如只做 VQA，可显式 `export --vqa-only`，导出目录不具备动作推理契约。
