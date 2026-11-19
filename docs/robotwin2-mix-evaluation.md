# RoboTwin 2.0：mix-none 与 mix-state 评测快照

> 账本快照，不是实时进度；原始结果与账本仍是唯一权威。两个模型均未完成，不能报告整体正式成功率。

## 评测协议与进度

- 50 个任务 × `demo_clean` / `demo_randomized` × 每组 10 个固定 seed，即每个模型 1,000 回合。不是每组 100 回合；不重新筛选 seed。
- 统一使用历史固定清单及缓存指令，模型 15k checkpoint；采样 20 steps、horizon 16、`model` 权重。镜像 `docker.hobot.cc/imagesys/starvla-robotwin:20260806`。
- 成功、任务失败计入已完成；执行错误不计入失败。只有完成配额的组显示成功率。不同批次的实际冻结源码与执行协议可能不同，续跑前核对，勿声称与旧结果完全一致。

| 模型 | 账本快照时间（北京时间） | 成功 / 已完成 / 计划 | 执行错误 | 待调度 | 预留中 | 整体成功率 |
|---|---|---:|---:|---:|---:|---|
| mix-none | 2026-11-19 01:38:24 | 280 / 951 / 1000 | 29 | 20 | 0 | 未完成 |
| mix-state | 2026-11-19 03:38:07 | 332 / 942 / 1000 | 33 | 25 | 0 | 未完成 |

按场景统计（成功 / 已完成 / 计划）：

| 模型 | demo_clean | demo_randomized |
|---|---:|---:|
| mix-none | 268 / 462 / 500 | 12 / 489 / 500 |
| mix-state | 272 / 472 / 500 | 60 / 470 / 500 |

## 场景 × 任务

每格为“成功 / 已完成 / 计划（成功率）”；未完成组不报告成功率。

| 场景 | 任务 | mix-none | mix-state |
|---|---|---:|---:|
| demo_clean | adjust_bottle | 10 / 10 / 10（100.00%） | 10 / 10 / 10（100.00%） |
| demo_clean | beat_block_hammer | 7 / 10 / 10（70.00%） | 8 / 10 / 10（80.00%） |
| demo_clean | blocks_ranking_rgb | 4 / 4 / 10（未完成） | 7 / 7 / 10（未完成） |
| demo_clean | blocks_ranking_size | 5 / 5 / 10（未完成） | 1 / 1 / 10（未完成） |
| demo_clean | click_alarmclock | 9 / 10 / 10（90.00%） | 10 / 10 / 10（100.00%） |
| demo_clean | click_bell | 10 / 10 / 10（100.00%） | 10 / 10 / 10（100.00%） |
| demo_clean | dump_bin_bigbin | 10 / 10 / 10（100.00%） | 10 / 10 / 10（100.00%） |
| demo_clean | grab_roller | 7 / 10 / 10（70.00%） | 10 / 10 / 10（100.00%） |
| demo_clean | handover_block | 2 / 10 / 10（20.00%） | 2 / 6 / 10（未完成） |
| demo_clean | handover_mic | 7 / 10 / 10（70.00%） | 5 / 10 / 10（50.00%） |
| demo_clean | hanging_mug | 1 / 9 / 10（未完成） | 3 / 7 / 10（未完成） |
| demo_clean | lift_pot | 9 / 10 / 10（90.00%） | 5 / 10 / 10（50.00%） |
| demo_clean | move_can_pot | 5 / 10 / 10（50.00%） | 5 / 10 / 10（50.00%） |
| demo_clean | move_pillbottle_pad | 7 / 10 / 10（70.00%） | 6 / 10 / 10（60.00%） |
| demo_clean | move_playingcard_away | 5 / 10 / 10（50.00%） | 8 / 10 / 10（80.00%） |
| demo_clean | move_stapler_pad | 0 / 4 / 10（未完成） | 0 / 10 / 10（0.00%） |
| demo_clean | open_laptop | 7 / 10 / 10（70.00%） | 4 / 10 / 10（40.00%） |
| demo_clean | open_microwave | 1 / 1 / 10（未完成） | 5 / 10 / 10（50.00%） |
| demo_clean | pick_diverse_bottles | 1 / 10 / 10（10.00%） | 4 / 10 / 10（40.00%） |
| demo_clean | pick_dual_bottles | 7 / 10 / 10（70.00%） | 10 / 10 / 10（100.00%） |
| demo_clean | place_a2b_left | 3 / 10 / 10（30.00%） | 3 / 10 / 10（30.00%） |
| demo_clean | place_a2b_right | 1 / 9 / 10（未完成） | 5 / 10 / 10（50.00%） |
| demo_clean | place_bread_basket | 6 / 10 / 10（60.00%） | 5 / 10 / 10（50.00%） |
| demo_clean | place_bread_skillet | 6 / 10 / 10（60.00%） | 6 / 10 / 10（60.00%） |
| demo_clean | place_burger_fries | 9 / 10 / 10（90.00%） | 8 / 10 / 10（80.00%） |
| demo_clean | place_can_basket | 4 / 6 / 10（未完成） | 2 / 10 / 10（20.00%） |
| demo_clean | place_cans_plasticbox | 6 / 9 / 10（未完成） | 7 / 10 / 10（70.00%） |
| demo_clean | place_container_plate | 10 / 10 / 10（100.00%） | 9 / 10 / 10（90.00%） |
| demo_clean | place_dual_shoes | 2 / 10 / 10（20.00%） | 1 / 10 / 10（10.00%） |
| demo_clean | place_empty_cup | 8 / 10 / 10（80.00%） | 9 / 9 / 10（未完成） |
| demo_clean | place_fan | 1 / 10 / 10（10.00%） | 0 / 10 / 10（0.00%） |
| demo_clean | place_mouse_pad | 1 / 10 / 10（10.00%） | 2 / 10 / 10（20.00%） |
| demo_clean | place_object_basket | 7 / 10 / 10（70.00%） | 6 / 10 / 10（60.00%） |
| demo_clean | place_object_scale | 3 / 10 / 10（30.00%） | 4 / 10 / 10（40.00%） |
| demo_clean | place_object_stand | 9 / 10 / 10（90.00%） | 7 / 10 / 10（70.00%） |
| demo_clean | place_phone_stand | 5 / 10 / 10（50.00%） | 6 / 10 / 10（60.00%） |
| demo_clean | place_shoe | 3 / 10 / 10（30.00%） | 1 / 10 / 10（10.00%） |
| demo_clean | press_stapler | 10 / 10 / 10（100.00%） | 10 / 10 / 10（100.00%） |
| demo_clean | put_bottles_dustbin | 4 / 10 / 10（40.00%） | 2 / 3 / 10（未完成） |
| demo_clean | put_object_cabinet | 3 / 10 / 10（30.00%） | 3 / 10 / 10（30.00%） |
| demo_clean | rotate_qrcode | 3 / 10 / 10（30.00%） | 5 / 10 / 10（50.00%） |
| demo_clean | scan_object | 5 / 10 / 10（50.00%） | 1 / 10 / 10（10.00%） |
| demo_clean | shake_bottle | 10 / 10 / 10（100.00%） | 10 / 10 / 10（100.00%） |
| demo_clean | shake_bottle_horizontally | 10 / 10 / 10（100.00%） | 10 / 10 / 10（100.00%） |
| demo_clean | stack_blocks_three | 1 / 10 / 10（10.00%） | 2 / 10 / 10（20.00%） |
| demo_clean | stack_blocks_two | 3 / 10 / 10（30.00%） | 4 / 10 / 10（40.00%） |
| demo_clean | stack_bowls_three | 8 / 10 / 10（80.00%） | 4 / 10 / 10（40.00%） |
| demo_clean | stack_bowls_two | 8 / 10 / 10（80.00%） | 9 / 9 / 10（未完成） |
| demo_clean | stamp_seal | 3 / 10 / 10（30.00%） | 3 / 10 / 10（30.00%） |
| demo_clean | turn_switch | 2 / 5 / 10（未完成） | 5 / 10 / 10（50.00%） |
| demo_randomized | adjust_bottle | 1 / 10 / 10（10.00%） | 1 / 8 / 10（未完成） |
| demo_randomized | beat_block_hammer | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | blocks_ranking_rgb | 0 / 10 / 10（0.00%） | 0 / 4 / 10（未完成） |
| demo_randomized | blocks_ranking_size | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | click_alarmclock | 2 / 10 / 10（20.00%） | 4 / 10 / 10（40.00%） |
| demo_randomized | click_bell | 1 / 10 / 10（10.00%） | 6 / 10 / 10（60.00%） |
| demo_randomized | dump_bin_bigbin | 0 / 10 / 10（0.00%） | 1 / 10 / 10（10.00%） |
| demo_randomized | grab_roller | 0 / 10 / 10（0.00%） | 7 / 10 / 10（70.00%） |
| demo_randomized | handover_block | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | handover_mic | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | hanging_mug | 0 / 10 / 10（0.00%） | 0 / 7 / 10（未完成） |
| demo_randomized | lift_pot | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | move_can_pot | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | move_pillbottle_pad | 0 / 9 / 10（未完成） | 0 / 8 / 10（未完成） |
| demo_randomized | move_playingcard_away | 0 / 10 / 10（0.00%） | 0 / 8 / 10（未完成） |
| demo_randomized | move_stapler_pad | 0 / 7 / 10（未完成） | 0 / 7 / 10（未完成） |
| demo_randomized | open_laptop | 0 / 10 / 10（0.00%） | 2 / 9 / 10（未完成） |
| demo_randomized | open_microwave | 0 / 10 / 10（0.00%） | 0 / 9 / 10（未完成） |
| demo_randomized | pick_diverse_bottles | 1 / 10 / 10（10.00%） | 1 / 10 / 10（10.00%） |
| demo_randomized | pick_dual_bottles | 1 / 10 / 10（10.00%） | 2 / 10 / 10（20.00%） |
| demo_randomized | place_a2b_left | 0 / 10 / 10（0.00%） | 0 / 8 / 10（未完成） |
| demo_randomized | place_a2b_right | 0 / 10 / 10（0.00%） | 1 / 10 / 10（10.00%） |
| demo_randomized | place_bread_basket | 0 / 10 / 10（0.00%） | 2 / 10 / 10（20.00%） |
| demo_randomized | place_bread_skillet | 0 / 10 / 10（0.00%） | 1 / 10 / 10（10.00%） |
| demo_randomized | place_burger_fries | 0 / 10 / 10（0.00%） | 1 / 10 / 10（10.00%） |
| demo_randomized | place_can_basket | 0 / 9 / 10（未完成） | 0 / 10 / 10（0.00%） |
| demo_randomized | place_cans_plasticbox | 0 / 10 / 10（0.00%） | 2 / 10 / 10（20.00%） |
| demo_randomized | place_container_plate | 0 / 10 / 10（0.00%） | 3 / 5 / 10（未完成） |
| demo_randomized | place_dual_shoes | 0 / 10 / 10（0.00%） | 0 / 7 / 10（未完成） |
| demo_randomized | place_empty_cup | 0 / 10 / 10（0.00%） | 1 / 10 / 10（10.00%） |
| demo_randomized | place_fan | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | place_mouse_pad | 0 / 9 / 10（未完成） | 0 / 10 / 10（0.00%） |
| demo_randomized | place_object_basket | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | place_object_scale | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | place_object_stand | 0 / 10 / 10（0.00%） | 3 / 10 / 10（30.00%） |
| demo_randomized | place_phone_stand | 0 / 7 / 10（未完成） | 0 / 10 / 10（0.00%） |
| demo_randomized | place_shoe | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | press_stapler | 2 / 10 / 10（20.00%） | 6 / 10 / 10（60.00%） |
| demo_randomized | put_bottles_dustbin | 0 / 9 / 10（未完成） | 1 / 10 / 10（10.00%） |
| demo_randomized | put_object_cabinet | 0 / 10 / 10（0.00%） | 1 / 10 / 10（10.00%） |
| demo_randomized | rotate_qrcode | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | scan_object | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | shake_bottle | 2 / 10 / 10（20.00%） | 5 / 10 / 10（50.00%） |
| demo_randomized | shake_bottle_horizontally | 2 / 10 / 10（20.00%） | 5 / 10 / 10（50.00%） |
| demo_randomized | stack_blocks_three | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | stack_blocks_two | 0 / 10 / 10（0.00%） | 1 / 10 / 10（10.00%） |
| demo_randomized | stack_bowls_three | 0 / 9 / 10（未完成） | 1 / 10 / 10（10.00%） |
| demo_randomized | stack_bowls_two | 0 / 10 / 10（0.00%） | 1 / 10 / 10（10.00%） |
| demo_randomized | stamp_seal | 0 / 10 / 10（0.00%） | 0 / 10 / 10（0.00%） |
| demo_randomized | turn_switch | 0 / 10 / 10（0.00%） | 1 / 10 / 10（10.00%） |

## 尚未完成的 seed

本表只列未完成 seed，不是结果回执；执行错误与账本中 `new`（待调度，可能含中断回合）分开。快照中所有待调度的 seed 都属于含执行错误的组，调度器会阻断这些组，不能直接把它们视为可立即提交的任务。

| 模型 | 场景 | 任务 | 执行错误 seed | 待调度 seed |
|---|---|---|---|---|
| mix-none | demo_clean | blocks_ranking_rgb | 100001, 100002, 100004, 100005, 100006, 100009 | — |
| mix-none | demo_clean | blocks_ranking_size | 100000, 100003, 100006, 100007, 100008 | — |
| mix-none | demo_clean | hanging_mug | 100010 | — |
| mix-none | demo_clean | move_stapler_pad | 100005 | 100000, 100003, 100006, 100008, 100009 |
| mix-none | demo_clean | open_microwave | 100000, 100004, 100009 | 100001, 100003, 100005, 100006, 100007, 100012 |
| mix-none | demo_clean | place_a2b_right | 100008 | — |
| mix-none | demo_clean | place_can_basket | 100004, 100005, 100010 | 100009 |
| mix-none | demo_clean | place_cans_plasticbox | 100005 | — |
| mix-none | demo_clean | turn_switch | 100007 | 100002, 100004, 100008, 100009 |
| mix-none | demo_randomized | move_pillbottle_pad | 100001 | — |
| mix-none | demo_randomized | move_stapler_pad | 100006 | 100003, 100008 |
| mix-none | demo_randomized | place_can_basket | 100003 | — |
| mix-none | demo_randomized | place_mouse_pad | 100006 | — |
| mix-none | demo_randomized | place_phone_stand | 100015 | 100000, 100010 |
| mix-none | demo_randomized | put_bottles_dustbin | 300002 | — |
| mix-none | demo_randomized | stack_bowls_three | 100023 | — |
| mix-state | demo_clean | blocks_ranking_rgb | 100000, 100005, 100008 | — |
| mix-state | demo_clean | blocks_ranking_size | 100000, 100001, 100003, 100004, 100005, 100006, 100007, 100008, 100009 | — |
| mix-state | demo_clean | handover_block | 100002 | 100000, 100007, 100011 |
| mix-state | demo_clean | hanging_mug | 100000, 100006, 100010 | — |
| mix-state | demo_clean | place_empty_cup | 100000 | — |
| mix-state | demo_clean | put_bottles_dustbin | 100010, 100015 | 100002, 100004, 100006, 100008, 100013 |
| mix-state | demo_clean | stack_bowls_two | 100011 | — |
| mix-state | demo_randomized | adjust_bottle | 100010 | 100012 |
| mix-state | demo_randomized | blocks_ranking_rgb | 100005 | 100000, 100001, 100004, 100007, 100008 |
| mix-state | demo_randomized | hanging_mug | 100004, 100009 | 100000 |
| mix-state | demo_randomized | move_pillbottle_pad | 100002 | 100013 |
| mix-state | demo_randomized | move_playingcard_away | 100005, 100009 | — |
| mix-state | demo_randomized | move_stapler_pad | 100006 | 100001, 100005 |
| mix-state | demo_randomized | open_laptop | 100002 | — |
| mix-state | demo_randomized | open_microwave | 100005 | — |
| mix-state | demo_randomized | place_a2b_left | 100004 | 100007 |
| mix-state | demo_randomized | place_container_plate | 100000 | 100001, 100002, 100006, 100007 |
| mix-state | demo_randomized | place_dual_shoes | 100005 | 100002, 100016 |

## 在另一台服务器续测

先确保旧控制器已退出，并核对平台作业和原回执；本次快照中两个 controller 状态均为 `controller_error`，所有本地作业收据都有终态审计标记，但本次未重新查询平台。不要并行启动同一 campaign 的多个控制器。

Git 中的本报告只保存汇总和未完成清单，**不是续跑账本**。要保持原 seed 的已完成状态并由调度器去重，新服务器必须访问原 JFS 上两个完整 campaign 目录（包括 `state.sqlite3`、`inputs/`、所有 `round-*/` 冻结计划和收据）及固定清单，并保留原路径：

```text
/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/robotwin2-campaigns/clean2500-mix-none-h20-20261118
/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/robotwin2-campaigns/clean2500-mix-state-h20-20261118
/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/robotwin2-campaigns/vl2a-cosine15k-historical1000/historical_prepared_seeds.json
```

若新服务器不能访问这些原路径，不能只靠 `git pull` 或新建同名账本安全自动续跑；需先在私有存储完整迁移并验证账本、缓存、冻结计划和历史收据，且确保运行入口使用正确路径。不要覆盖历史输出或在 Git 中提交原始账本、日志和 checkpoint。

两个 checkpoint 分别是：

- mix-none：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-training/clean2500-eef8-20261118T1206/mix-none/checkpoint_015000.pt`
- mix-state：`/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-training/clean2500-eef8-20261118T1206/mix-state/checkpoint_015000.pt`

在仓库根目录、具有 AIDI SDK 和共享存储的控制器环境中，先使用 `--plan` 同步及审计历史回执（不提交作业，但会更新账本和报告，并可能按已有规则解除已确认的错误）。下面以 5090 AIDC、6 卡为例，换模型仅替换 `MODEL`；每卡 4 路：

```bash
MODEL=mix-none  # 或 mix-state
CHECKPOINT="/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-training/clean2500-eef8-20261118T1206/${MODEL}/checkpoint_015000.pt"
RUN="clean2500-${MODEL}-h20-20261118"
python -m deployment.5090.robotwin2_cluster_test \
  --checkpoint "$CHECKPOINT" --run-name "$RUN" \
  --result-root "evaluation/.result/robotwin2/$RUN" \
  --cluster project-5090-horizon-labs-aidc --gpus 6 --plan
```

排查仍被阻断的执行错误并确认执行协议后，获准提交时移除 `--plan`，保持控制器运行。控制器只自动续跑合格且未完成的回合，不会把未知执行错误当成失败或自动重试。报告自动导出到上述 `--result-root`；本机单独运行 benchmark 不会自动继承集群账本，不能直接当作无重复续跑。详细规则见 `deployment/5090/robotwin2_cluster_test/README.md`。
