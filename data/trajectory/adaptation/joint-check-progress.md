# 轨迹关节值检测进度

> **Legacy / Frozen**：2026-11-19 候选索引进度。历史路径与验收范围见[检测结果](joint-check.md)；此路径仍是 `check_joints.py --progress-file` 的默认值，新版清洗不写入这里。

完整单源索引：18/18 已发布并核验读取；16 源复用现有筛选结果，`horizon_shanghai_lowcam` 和 `horizon_shanghai_highcam` 已补全并逐块核验。单源训练的验证集与 XYZ 统计仍需单独对齐。

## 2026-11-19 新索引

| 配方 | 已生成 | 候选异常步 | 剔除窗口 | 说明 |
|---|---:|---:|---:|---|
| RoboTwin pretrain，不含 agilex | 18/18 源 | 14,771 | 76,344 | 已逐块核验；Giga Piper X 的阈值候选待复核 |
| Clean2500 五任务 | 1/1 源 | 2,500 | 0 | 首帧 action NaN 是不读取的占位；五任务真实样本及固定验证集已检查 |

pretrain 中 `challenge`、`horizon_agilex_piper`、`horizon_shanghai`、`horizon_giga_piper_x`
分别剔除 1,188、1,134、138、73,884 个窗口，其他 14 源均为 0。
`horizon_shanghai_lowcam` / `highcam` 采用训练去重后的 1,487 / 3,051 条轨迹，
对应索引均已生成，选中轨迹无候选异常。
这两份仅供 18 源组合使用；完整单源索引已另行发布。

## 原始单源扫描

以下是 v1 原始单源扫描进度，并非上述训练去重后 v2 索引状态；轨迹数可能跨来源重复。

| 数据集 | 状态 | 已检轨迹 | 已检步数 | 异常步数 | 剔除窗口 | 问题 |
|---|---|---:|---:|---:|---:|---|
| abc130k | indexed | 106165/106165 | 298290045 | 0 | 0 | - |
| agibot | failed | ?/? | ? | ? | - | ValueError: catalog has failed packs or is incomplete; rescan before loading |
| agilex | excluded | ?/? | ? | ? | - | 关节及夹爪异常，暂停使用 |
| behavior_manipulation | unsupported | ?/? | ? | ? | - | NotImplementedError: native control or unchecked mobile channels |
| behavior_navigation | unsupported | ?/? | ? | ? | - | NotImplementedError: native control or unchecked mobile channels |
| challenge | indexed | 1588/1588 | 1626905 | 20 | 1188 | - |
| challenge_finetune | indexed | 100/100 | 78313 | 0 | 0 | - |
| challenge_self_collect | indexed | 149/149 | 104591 | 0 | 0 | - |
| droid | scanned | 39481/39481 | 9666381 | 0 | - | - |
| horizon_agilex_piper | indexed | 33099/33099 | 38804622 | 22 | 1134 | - |
| horizon_beijing | indexed | 65605/65605 | 24778241 | 0 | 0 | - |
| horizon_beijing_piper_x | indexed | 49967/49967 | 9973325 | 0 | 0 | - |
| horizon_giga_piper | indexed | 9705/9705 | 7670706 | 0 | 0 | - |
| horizon_giga_piper_x | indexed | 26613/26613 | 22072737 | 14727 | 73884 | - |
| horizon_grasp_anything | failed | ?/? | ? | ? | - | ValueError: catalog has failed packs or is incomplete; rescan before loading |
| horizon_pnp | indexed | 4315/4315 | 787276 | 0 | 0 | - |
| horizon_shanghai | indexed | 9944/9944 | 3929128 | 2 | 138 | - |
| horizon_shanghai_fold_clothes | indexed | 23967/23967 | 15462612 | 0 | 0 | - |
| horizon_shanghai_highcam | indexed | 27018/27018 | 17286026 | 0 | 0 | 完整单源索引 |
| horizon_shanghai_lowcam | indexed | 11431/11431 | 4584816 | 2 | 138 | 完整单源索引 |
| horizon_shanghai_piper_x | indexed | 7847/7847 | 3268352 | 0 | 0 | - |
| horizon_wuwen_piper_x | indexed | 17343/17343 | 44550411 | 0 | 0 | - |
| interna1_agile_split_aloha | indexed | 66096/66096 | 46535455 | 0 | 0 | - |
| interna1_arx_lift2 | failed | ?/? | ? | ? | - | ValueError: catalog has failed packs or is incomplete; rescan before loading |
| libero_10 | unsupported | ?/? | ? | ? | - | NotImplementedError: native control or unchecked mobile channels |
| libero_goal | unsupported | ?/? | ? | ? | - | NotImplementedError: native control or unchecked mobile channels |
| libero_object | unsupported | ?/? | ? | ? | - | NotImplementedError: native control or unchecked mobile channels |
| libero_spatial | unsupported | ?/? | ? | ? | - | NotImplementedError: native control or unchecked mobile channels |
| rh20t_flexiv | scanned | 2844/2844 | 1487901 | 16 | - | - |
| rh20t_flexiv_v2 | scanned | 1493/1493 | 707945 | 8 | - | - |
| rh20t_franka | scanned | 622/622 | 278467 | 0 | - | - |
| rh20t_kuka | scanned | 1224/1224 | 633127 | 0 | - | - |
| rh20t_kuka_v2 | scanned | 895/895 | 352490 | 0 | - | - |
| rh20t_ur5 | scanned | 513/513 | 307064 | 0 | - | - |
| rh20t_ur5_v2 | scanned | 1545/1545 | 861509 | 0 | - | - |
| robocasa_pretrain | unsupported | ?/? | ? | ? | - | NotImplementedError: native control or unchecked mobile channels |
| robocasa_pretrain_mg | unsupported | ?/? | ? | ? | - | NotImplementedError: native control or unchecked mobile channels |
| robocasa_target | unsupported | ?/? | ? | ? | - | NotImplementedError: native control or unchecked mobile channels |
| robotwin1_0 | indexed | 1700/1700 | 545543 | 0 | 0 | - |
| robotwin2_clean_2500 | indexed | 2500/2500 | 549787 | 2500 | 0 | - |
| table30v2_aloha | indexed | 10554/10554 | 10154810 | 0 | 0 | - |
| table30v2_arx5 | scanned | 6250/6250 | 6023166 | 0 | - | - |
| table30v2_dos_w1 | scanned | 12043/12043 | 14257576 | 0 | - | - |
| table30v2_ur5 | scanned | 3073/3073 | 2733441 | 0 | - | - |

另有 5 个来源未处理：`robotwin2_0`、`robotwin2_0_arx_x5a`、`robotwin2_0_franka_panda`、`robotwin2_0_piper`、`robotwin2_0_ur5_wsg`。

逐来源详细结果：`/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/joint-check/20261119-v1/work/<数据集>/progress.json` 和 `joints.sqlite`。
