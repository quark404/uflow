# VQAv2 后训练

使用 `deployment/H20/configs/vqav2_posttrain.yaml` 从 ABC130K + 图文的 60k Raw 检查点初始化，仅训练 VQAv2。
8 卡 `micro=64 / accum=2`，15k steps，参考 JUICE SFT 使用 250 步线性 warmup 至 `1e-4`，之后保持恒定；每 1k 验证、每 5k 保存并启用 TensorBoard。
轨迹分支和任务 embedding 保留，但本次不读取轨迹数据；验证按图像隔离。

```bash
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
python -m deployment.H20.scripts.vqav2_posttrain.submit \
  --directory ~/uflow-operations/<新目录> --name <新任务名> --dry-run
```

移除 `--dry-run` 才会提交至 `project-h20-robot-lab-tcloud-bj`。
