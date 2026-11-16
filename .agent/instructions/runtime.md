# 数据与运行约束

- 已有 `/horizon-bucket/` 对象只读：不覆盖、删除、改名、移动或复制为另一套媒体库。
  经用户批准的发布仅写自有 bucket 新版本目录；完成后回读校验和更新登记。
- 新增图文/轨迹训练数据统一注入 LMDB；缺少 LMDB 时先在
  `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/` 下按数据集独立转换。
  LMDB保存完整原始文本和图像，不在转换/去重阶段按128文本槽或12答案窗删减；
  token窗口筛选/截断只在训练reader执行，独立索引只做原生监督精确去重。
  完整转换、计数/去重及 LMDB 读取验收通过后，保留 JFS 副本并发布到
  `/horizon-bucket/robot_lab/users/yaoting.huang-labs/` 下自有新版本；
  更新来源注册表后才用于训练。原始标注/压缩包只用于离线转换，训练 dataloader 只读 LMDB。
  逐数据集进度记录在 `data/vqa/` 或 `data/trajectory/`；集群正式输入只依赖已发布 bucket。
- 不在仓库存数据、模型、checkpoint、event、trace 或转换临时文件。
  清理保留全部 checkpoint；删除权重须另获用户明确授权。
- 本机临时源码、依赖和工具放 `/tmp/yaoting.huang-labs/uflow/`；清理只处理确认属于自己的闲置内容。
  正在运行的挂载保留原位，退出后才归档或清理；不改历史快照路径。
- 正在运行的源码快照、历史输出和记录中的物理路径不因目录整理改写。
- H20 / 5090 镜像、配置和提交工具分别在 `deployment/H20/`、`deployment/5090/`。
  使用冻结源码快照提交，不热改正在训练的代码；修改布局同时验证上传后的目录重建。
- 集群产物遵守平台导出目录，TensorBoard 保持 `/job_tboard`；评测产物放忽略的 `evaluation/.result/`。
- 新训练必须开启TensorBoard并保留固定、从训练排除的验证集；默认每1,000步验证，
  短测调整到测试步数以内，不为显存或速度禁用监控。修改micro时明确global batch是否改变。
- 5090新启动默认micro=8；保持所选accum，global batch按GPU×micro×accum同步计算。
  显式batch4096时32卡accum16、8卡accum64；历史micro4日志和冻结快照保持原值。
- 分析报告、数值表和图表放 `docs/.report/<日期>/<主题>/`，不提交生成内容；文档用小写短名，
  保留README/AGENTS/SKILL工具约定，目录改名不改运行快照和历史产物。
- 只暂停或启动用户要求的任务，不扰动他人的 GPU；CPU 回归不占训练卡。
- 不生成 `.planning` 或每次试验一个持久 Markdown。实验按日期存输出，手册只保留有效设置和结论。
- 不将 token 写入代码、配置或文档；日志不展示凭据。提交、push、下载和长训按用户授权执行。
