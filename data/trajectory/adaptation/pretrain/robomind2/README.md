# RoboMind2 r8 single-top EEF8

The pinned r8 manifest supplies profile and split per index row. `robomind2_catalog`
checks its train/validation record, sequence, and anchor counts. UR sequences
belong to their original `source_uuid`; a group is never split across train and
validation. Sequences remain separate windows, even within the same group.

| Source | Native camera for `top` | Native rows | Train / val records | Train / val sequences |
|---|---|---|---|---|
| `robomind2_franka_set1` | `front` | 2 × (7 arm joints + 1 gripper) | 39,208 / 4,291 | 39,208 / 4,291 |
| `robomind2_ur01` | `top` | 2 × (6 arm joints + 1 gripper) | 27,428 / 1,452 | 27,463 / 1,453 |
| `robomind2_ur03` | `top` | 2 × (6 arm joints + 1 gripper) | 19,786 / 1,003 | 19,803 / 1,003 |

Both slots are in the profile's installed robot base, with left before right.
The installed URDF and TCP for each profile are pinned independently in
`juice/dataloader/trajectory/common/hwm_contracts.json`. QA uses the installed
joint limits, not the wider ranges in the producer's normalization table.

At destination row `i`, the target combines puppet arm angles and master
gripper commands from row `i`. Observed state uses puppet arms and grippers.
Native gripper closure is converted to aperture with `1 - u`, without clipping.
Row 0 is observable but unlabeled and does not enter the clean-train fit.
The action window starts at `anchor + 1` and never crosses a segment boundary.
Publication fits exact train-only EEF8 p1/p99 with identity quaternion
normalization and fixed unit-aperture normalization.
