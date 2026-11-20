# Clean2500 任务比例消融

提交北京 H20 六个独立双卡作业，使用 Clean2500 EEF8＋state、15k 步、
micro64/accum2、cosine、workers16/prefetch32 和 `lambda_img=1`。
所有作业沿用同一五任务 bucket 索引和固定验证轨迹；零权重任务不参加训练及验证。

| 配方 | VL2A | goal | world | joint VA | world 无语言 |
|---|---:|---:|---:|---:|---:|
| ratio42211 | 0.4 | 0.1 | 0.2 | 0.2 | 0.1 |
| ratio805 | 0.8 | 0.05 | 0.05 | 0.05 | 0.05 |
| no_goal | 0.625 | 0 | 0.125 | 0.125 | 0.125 |
| no_world | 0.625 | 0.125 | 0 | 0.125 | 0.125 |
| no_joint | 0.625 | 0.125 | 0.125 | 0 | 0.125 |
| no_nolang | 0.625 | 0.125 | 0.125 | 0.125 | 0 |

```bash
python deployment/H20/scripts/clean2500_sampling/submit.py --directory ~/uflow-operations/<新目录> --dry-run
python deployment/H20/scripts/clean2500_sampling/submit.py --directory ~/uflow-operations/<新目录>
```

提交目录保存冻结源码和每个作业的开始标记及回执；若提交结果不明，先查询作业，勿重复提交。
