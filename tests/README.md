# 回归测试

测试按被测模块分类，不放训练脚本、真实 benchmark 运行结果或大规模实验副本。

| 目录 | 覆盖范围 |
|---|---|
| `model/` | 骨干、动作布局、padding、采样和 head |
| `dataloader/common/` | LMDB、索引、分布式准备和计时 |
| `dataloader/vqa/` | VQA / caption adapter 和流式读取 |
| `dataloader/trajectory/` | ABC / HWM / RoboTwin、任务、时间对齐、归一化和 state |
| `training/` | loss、混训、验证隔离、AdamW / EMA、checkpoint 和 TensorBoard |
| `deployment/{h20,gpu5090}/` | 离线平台提交、只读挂载和运行时约束 |
| `evaluation/{vqa,simulation}/` | 评分协议、动作转换和仿真执行接口 |
| `tools/data/` | 下载、转换、去重、审核和发布 |
| `helpers/`、`fixtures/` | 共享合成数据与保留的 FK 数值对照 |

## 运行

在仓库根目录，使用已安装项目依赖的环境：

```bash
python -m pip install -e '.[train,tensorboard,piper-eef,simulation,eval]'
make test
make test-data
make test-training
make test-evaluation
```

单个模块示例：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -m unittest tests.training.test_training_validation -q
```

默认不访问 bucket、不申请 GPU、不提交任务。平台 SDK、CUDA、真实 tokenizer 和真实 HWM 数据的检查
依赖各自环境；skip 不等于通过。完整测试使用 `unittest discover -s tests -t .`，
每层目录均有 `__init__.py`，避免整理后漏掉子目录测试。

## 保留与删除

新增或修改的 `test_*.py` 在文件顶部 docstring 标记 `Last modified: YYYY-MM-DD`；
旧文件尚未标记时用 `git log --follow -- <文件>` 查询历史。修改时间不等于最后执行时间，
没有执行记录就不能认定“未使用”。定期按日期筛选，再对照现有功能和覆盖检查：
只删功能已撤销或已被其他回归完整覆盖的测试，不通过删测试掩盖失败。
归一化、时间对齐、train/val 隔离、缓存校验和 checkpoint 兼容性应保留。
具体规则见 [.agent 测试规范](../.agent/instructions/testing.md)。
