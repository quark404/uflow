# LIBERO

使用 LIBERO 原生固定初始状态、环境 `done` 和 HWM 各 suite 的步数上限；UFlow 适配器使用头部相机、7D delta 动作和显式 LIBERO 归一化键，不等同 HWM 双相机输入。需安装 LIBERO/MuJoCo 并启动独立模型服务。

```bash
python -m evaluation.simulation.benchmarks.libero.run --suite libero_goal \
  --unnorm-key <libero-key> --result-root evaluation/.result/libero/<new-run>
```

逐回合收据在 `episodes.jsonl`，全部回合完成后输出 `summary.json`；异常中断不产生完整成功率。此新运行入口尚未在真实 LIBERO 环境及对应模型上验收。
