# Cambrian旧probe规则移除

2026-11-05：删除原来的1024 probe linehash文件，未读取其内容。

- 直接Cambrian QA加载不再隐式读取或排除旧probe行。
- Cambrian打包与VQA转LMDB默认不设置probe名单。保留 `--exclude-linehash` / `--probes`，仅显式传入时使用自定义排除规则。
- 原生Cambrian10M新建包不再继承旧linehash及inventory的 `probe_image_policy`；若复用旧工作索引，仅在新包的临时副本中清除legacy heldout标记，不改原工作索引。
- COCO转换不再读取inventory的旧probe图片规则，也不继承工作索引的legacy heldout标记；**COCO val2014/val2017隔离继续保留**。
- 当前训练的固定validation划分不变。既有数据包、catalog、checkpoint和冻结实验源码不重写。

已生成数据中此前被排除的样本不会自动补回；若要重新生成，使用新版本/新输出目录。VQA转换的输入策略签名记录无默认probe，旧目录会因策略变化拒绝覆盖。不要把历史包的数量或split报告当作新策略产物。
