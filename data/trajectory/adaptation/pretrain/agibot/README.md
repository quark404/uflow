# AgiBot

代码：`juice/dataloader/trajectory/agibot/source.py`；当前112,846条部分库存，1包失败。

| 来源ID | joint | EEF8 | Norm |
|---|---|---|---|
| agibot | 原生20维，含双臂/夹爪/head/body | 左右臂各 `[x,y,z,qw,qx,qy,qz,gripper]`；不支持 EEF7 | joint 保留原 HWM affine；EEF8 用训练集位置分位数、单位四元数及 0 闭 / 1 开的夹爪标定 |

FK输入打包为18维，head2单独保留；训练joint20不按FK宽度截断。
state仍取同一时刻全部observed20维，不用未来目标替代。
全身 FK 保留躯干 pitch 与以米计的 lift，计算共享 `base_link` 下的双臂 TCP；
仅 EEF8 输出丢弃 head 两维、pitch、lift，记录在 `dropped_body_dims` 中。
夹爪用 HWM 负斜率标定连续孔径，保持开合极性且不裁剪。首版相机为 `top → head`。

代码支持不等于资产已发布。先在新 Catalog 排除 `707_shard_000`，再走 [总流程](../../README.md)。
