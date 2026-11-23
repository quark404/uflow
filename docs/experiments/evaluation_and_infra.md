# 评测与基础设施

## `defer-render`：满足条件时仅在策略重规划时取观测。

**参考** 内部假设 / 待补充 paper；[RoboTwin2 回合实现](../../evaluation/simulation/benchmarks/robotwin2/episode.py)。｜**做法与结果** 单主相机、无录像及额外视觉需求等条件满足时，省去 action chunk 中间的观测采集，不改物理步进；本机 `adjust_bottle` Clean 单个成功局记录 12 次观测、`t_env_step_render=16.92s`，不代表多任务平均。｜**结论与处置** 保留按条件启用的优化，不将单局耗时当作通用提速倍数。

## `server-microbatch`：Server 微合批提升吞吐，但不保证逐位一致。

**参考** 内部假设 / 待补充 paper；[Server 合批配置](../../evaluation/simulation/README.md)与本次交接的微基准结果。｜**做法与结果** `max_batch_size=4`，保留逐回合 RNG；相比串行，Policy Server 微基准吞吐为 4.04×（请求数未留档，不是整局吞吐），BF16 SDPA 对照观察到 1 ULP 量级差异（样本量未留档）。｜**结论与处置** 保留动态微合批，不承诺串行与合批逐位一致。

## `prepared-seed-cache-10k`：成品已发布，10,000 / 10,000 条冻结指令已核对。

**参考** 内部假设 / 待补充 paper；[冻结缓存说明](../../evaluation/simulation/README.md)。｜**做法与结果** 只读回验 Bucket 成品 `/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-data/robotwin2_prepared_seed_cache/v20261123_fallback/robotwin2_prepared_seed_cache_10k.json`：HWM 计划 10,000 / 10,000 条有冻结指令，9,804 strict + 196 fallback，其中 `planned_seed != actual_seed` 为 123 条；文件 SHA256 `a7c85c706d84a6c499ae12f1f4ff9d350f69716535bf75edc327c59ebe94ae0f`。｜**结论与处置** 保留可复用缓存；含替换的结果不能按原 HWM 固定 seed 协议直接对比。
