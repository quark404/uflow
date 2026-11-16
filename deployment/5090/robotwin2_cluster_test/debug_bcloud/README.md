# RoboTwin 执行错误排查（独立 debug 作业）

此目录的代码只用于 `project-5090-robot-lab-debug-bcloud-bj` 故障复现，不能将结果
合并进原 AIDC 评测。它复制原批次的冻结源码和 seed 清单到新提交目录，核验相同镜像及
checkpoint；同一张 5090 上先四路、再单路运行 8 个原报错案例。重复运行是诊断对照，
不覆盖或替代原评测收据。模型每路随机流从头开始，非完整重放原 worker 的 RNG 历史，
因此 policy 路径和指令可能不同；单路与四路结果也不能证明逐动作等价。

额外对 `click_bell` 同一个场景和 seed 比较原始报错指令与仅去掉尖括号的固定指令。
这改变了输入，仅作实验，不能自动视作原协议的修复或计入原成绩。

## 已有证据（2026-11-16 22:48 收据快照）

- 22 条新批次执行错误中，15 条为专家 `expert_check` 未通过（含一条专家阶段断言）、
  1 条为专家阶段对象不稳定。固定 seed 检查不通过时按执行错误停止；原因可能涉及缓存
  与运行环境差异或仿真不稳定，尚未确定，不能直接关闭专家检查或替换 seed。
- 2 条 TOPP `Fail to parameterize path`；例如失败路径最大关节变化 0.006085 rad，超过
  当前实验性短路径兜底 0.005 rad 的范围。不应未经验证扩大阈值或跳过动作。
- 1 条 IK 无解；另 1 条当前关节超出训练 URDF 限位，记录中的一个关节为 10 rad。
  根因未确认，不应静默裁剪关节或改动作/归一化契约。
- 1 条 `click_bell` 指令含 `<`，本地同一 T5 tokenizer 将其编码为 `<unk>`；服务按原契约
  拒绝未知词。去尖括号可通过本地 tokenizer 检查，但仍需集群闭环对照。
- 1 条 `blocks_ranking_rgb` 客户端在专家阶段开始后异常退出，日志没有足够信息确认根因。
  以上按原始应用日志分类，不等同于任务失败；错误以实际收据持续变化为准。

## 当前 debug 批次

- 作业：`bcloud-bj-zone1-02ac44921a93`；单卡 4 worker。
- 提交目录：`/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/cluster-submissions/robotwin2-debug-bcloud-20261116-225730`。
- 应用输出：作业的 `/job_data/uflow/uflow_robotwin2_debug_bcloud_20261116_225829_f8d1ce/`；
  `debug_status.json`、`plan.json` 和各阶段 `worker_*/attempts.jsonl`、应用日志记录进度。
  不要读取可能含凭据的平台自动 shell 启动日志。
- 新提交前需用户明确授权、检查活动作业并使用新的私有目录；参考
  `submit_debug.py --help`。不要修改现有冻结源码或历史输出。
