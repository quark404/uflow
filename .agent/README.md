# AI 修改规则

参考 HWM 的“入口 → 工程规则 → 运行约束”组织方式，不复制其项目名称或多余层级。
这里只维护稳定约束，不存实验日志、临时计划或另一套项目文档。

开始修改前读取：

1. [工程原则](instructions/engineering.md)：最小实现、边界校验、测试与文档。
2. [运行约束](instructions/runtime.md)：bucket、快照、提交和产物。
3. [项目布局](../docs/layout.md)：代码归属和扩展入口。

目录迁移必须同步调用者、相对配置路径、提交上传清单、测试和文档链接。
规则变更更新本入口；数据状态在 `data/`，性能结论在对应平台手册，不在此重复。
分析使用 `.codex/skills/{debug,tensorboard,results-analysis}/`，报告放忽略的 `docs/.report/`。
