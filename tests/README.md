# 回归测试

这里是离线回归代码，不是训练数据、长训脚本或实验输出。
文件按功能组织；不按行数删除测试，也不为减少文件数把所有测试塞进一个文件。

## 保留范围

| 范围 | 主要入口 | 保留原因 |
|---|---|---|
| 模型与动作 | `test_vla.py`、`test_action_codec.py`、`test_padded_action.py`、`test_heterogeneous_action.py` | 检查形状、mask、反向传播、采样和动作兼容性 |
| 联合训练 | `test_mixed_training.py`、`test_mixed_loss.py`、`test_mixed_optimization.py`、`test_mixed_transfer.py` | 检查采样、归一化、梯度及优化开关的等价性 |
| 数据与缓存 | `test_streaming_image_text.py`、`test_lmdb_vqa.py`、`test_trajectory_catalog.py`、`test_trajectory_task_cache.py` | 防止漏样本、错索引、写入输入和缓存误用 |
| 验证与保存 | `test_training_validation.py`、`test_checkpoint.py`、`test_tensorboard_logging.py` | 防止训练/验证混用、恢复错误、指标丢失 |
| 转换与评测 | `test_hwm_*.py`、`test_vqa_*.py`、`test_simulation_eval.py` | 保护单位、坐标系、来源标注和评分协议 |
| RoboTwin 批跑 | `test_robotwin_benchmark.py` | 固定 seed 计划、逐 episode 收据、超时与输出隔离；不启动真实仿真 |
| 诊断与兼容入口 | `test_train_gc.py`、`test_train_tail.py`、`test_cluster_*.py` | 开关仍存在，诊断清理和旧入口仍需覆盖；不能因正式配方未启用而删除 |

5090配方和平台说明只维护在 [training_submit/5090](../training_submit/5090/README.md)；
平台测试用 mock，不代表真实集群训练已经通过。

## 运行

在仓库根目录、安装对应依赖后执行。先跑受影响模块，再扩大范围：

```bash
python -m pip install -e '.[train,tensorboard,piper-eef]'

CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
  python -m unittest tests.test_mixed_optimization tests.test_mixed_transfer -q

CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
  python -m unittest discover -s tests -t .
```

基础提交契约用离线mock，不依赖私有平台SDK；真实SDK序列化测试单独要求SDK。
CUDA、真实tokenizer、TensorBoard和FK测试有各自依赖；
skip不等于已验证，缺依赖导致的error也不能用删测试掩盖。
`helpers/`仅放共享的合成数据和测试加载工具，不放训练实现。

## 本次精简边界

- `test_mixed_non_blocking.py`合入`test_mixed_transfer.py`；
  `test_mixed_worker_tokenize.py`合入`test_mixed_optimization.py`，原测试类和断言保留。
- 提交测试的重复模块加载收敛到`helpers/submission_5090.py`，不再导入另一个测试文件取得fixture。
- 静态调用检查未发现可以确认删除的私有函数；注册回调、外部协议入口及兼容代码不以“当前训练没调用”作为删除依据。
- 未拆分训练/轨迹大文件：它们涉及分布式生命周期、动作语义和已发布索引指纹，机械移动有兼容风险。
- 不改`.output/`冻结源码、历史输出或已发布数据，也不清理运行中的训练文件。
- 后续回归修复同步5090兼容配方的第五种轨迹任务；短测仍保留低学习率，不冒充正式预训练日程。
- RoboTwin 三表示的逐源契约检查合入转换选源检查；state+动作布局回归放回动作布局模块，去掉重复循环及跨测试模块导入。模型、隔离、采样与 checkpoint 检查保留。
