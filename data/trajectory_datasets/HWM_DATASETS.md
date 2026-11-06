# HWM 轨迹数据选源总表

整理日期：2026-11-05。**预训练按机械臂类型选，不要求任务相同；RoboTwin1/2全部留后训练，LIBERO示范留给LIBERO后训练。** 表中RoboTwin预训练建议默认指 **Piper路线**，不是默认ALOHA榜单；其他本体变体单独注明。

- 数量是既有catalog的合格train轨迹数，不是训练窗口数。“部分”表示有包失败、完整总量未知；“未统计”不等于0。别名、版本和转换副本不能直接相加。
- 动作列优先写**本机原生reader读取的物理目标**，不是数据集所有格式都只有该表示。`joint position`为绝对关节位置，`EEF pose`为绝对末端位姿，`delta EEF`为增量末端命令。HWM可通过FK把部分关节数据转成EEF，但原始字段仍是关节。
- “预训练候选”是选源建议，不代表可直接开训；还需对齐关节顺序、夹爪、坐标和时间。新源/LeRobot字段未核实的明确写待核，不从名称或维度猜动作。

| 数据源 / 入口 | 数据特点 | 机械臂 / 本体 | train轨迹数量 / 状态 | 动作表示（缩放前） | 适合benchmark / 阶段 | 选源注意 |
|---|---|---|---|---|---|---|
| **`horizon_beijing`** | 真机；抓放、插槽、折叠、盖章、擦板、折纸盒 | 双臂Piper435，低相机 | **69,568；完整** | joint position＋夹爪；14维 | **RoboTwin-Piper预训练主力** | 名单排除Piper-X；仍需逐episode验收 |
| **`horizon_shanghai`** | 真机；杯/鞋/瓶、插槽、叠块/碗、折毛巾 | 双臂Piper435，低相机 | **9,944；完整** | joint position＋夹爪；14维 | **RoboTwin-Piper预训练** | 与新版lowcam入口去重 |
| **`horizon_shanghai_fold_clothes`** | 真机；长过程衣物/短裤折叠 | 双臂Piper435，高相机 | **23,967；完整** | joint position＋夹爪；14维 | **RoboTwin-Piper预训练** | 与新版highcam去重；共享默认未选 |
| **`table30v2_aloha`** | Table30真机；放书、盖章、擦板、舀取、打包等10任务 | **双臂Piper（配置URDF证据）** | **10,554；完整** | joint position＋夹爪 | **RoboTwin-Piper预训练候选** | aloha名称不证明默认ALOHA本体；Table30自身评测按协议留出 |
| **`interna1_agile_split_aloha`** | InternData-A1多任务；本地LMDB真/仿组成待核 | Split ALOHA with Piper | **部分66,096；1包失败** | joint position＋夹爪；14维；HWM替换master夹爪 | **RoboTwin-Piper预训练候选** | 同臂候选但安装不同；修包、核夹爪/控制；不是默认ALOHA证据 |
| `agilex` | 真机多任务；两类夹爪语义混合 | 双臂Piper | 15,193；目录完整 | joint position＋夹爪；观测/master混合 | RoboTwin-Piper预训练候选 | 10,298条观测＋4,895条master夹爪，分源或统一后训 |
| `horizon_grasp_anything` | 真机放物到篮子；外部分段语言 | 配置Piper435；部分包为Piper-X | 5,839；完整 | joint position＋夹爪；14维 | 拆出Piper后用于RoboTwin-Piper预训练 | 与Beijing/Piper-X重叠，不能整源混入 |
| `challenge` | 真机；倒水、叠毛巾/盘子/短裤、盖笔帽 | Piper-old | 1,588；完整 | joint position＋夹爪；14维 | RoboTwin-Piper扩展候选 | 旧臂变体先核硬件 |
| `challenge_finetune` | 真机；上述五任务finetune集合 | Piper | 100；完整 | joint position＋夹爪；14维 | RoboTwin-Piper预训练小补充 | 名称finetune不决定我们的阶段；查重 |
| `challenge_self_collect` | 真机自采；叠盘等补充 | Piper | 149；完整 | joint position＋夹爪；14维 | RoboTwin-Piper预训练小补充 | 非大规模主力；查重 |
| `horizon_shanghai_lowcam` | 真机；9类任务新名单 | 双臂Piper435，低相机 | 未统计；61命中目录 | joint position＋夹爪（配置；新源未抽查） | RoboTwin-Piper预训练扩展 | 统计相对旧Shanghai差集 |
| `horizon_shanghai_highcam` | 真机；高相机折衣新名单 | 双臂Piper435，高相机 | 未统计；141命中目录 | joint position＋夹爪（配置；新源未抽查） | RoboTwin-Piper预训练扩展 | 统计相对旧fold-clothes差集 |
| `horizon_giga_piper` | Giga采集批次；任务覆盖待统计 | 双臂Piper435 | 未统计；48命中目录 | joint position＋夹爪（配置；新源未抽查） | RoboTwin-Piper预训练扩展 | 优先补catalog，目录数不是轨迹数 |
| `horizon_agilex_piper` | 清扫、烤面包、旋管盖、擦水等大量任务 | 双臂Piper | 未统计；164命中目录 | joint position＋夹爪（配置；新源未抽查） | RoboTwin-Piper预训练扩展 | 106个路径表达式；与旧AgileX关系待核 |
| `horizon_beijing_piper_x` | 真机Piper-X抓放/操作 | 双臂Piper-X435 | 22,929；完整 | joint position＋夹爪；14维 | 两套同臂方案暂不选 | 与普通Piper分组；部分重复Grasp-Anything |
| `horizon_pnp` | PnP；夹爪套附件、外参、分段语言 | 双臂Piper-X405/455 | 未统计；9命中目录 | joint position＋夹爪（配置；未抽查） | 两套同臂方案暂不选 | 独立Piper-X组 |
| `horizon_shanghai_piper_x` | 真机T恤折叠 | 双臂Piper-X405/455 | 未统计；37命中目录 | joint position＋夹爪（配置；未抽查） | 两套同臂方案暂不选 | 14维不证明普通Piper |
| `horizon_giga_piper_x` | 已标定采集批次 | 双臂Piper-X | 未统计；120命中目录 | joint position＋夹爪（配置；未抽查） | 两套同臂方案暂不选 | 配置不加载外参；独立验收 |
| `horizon_wuwen_piper_x` | 装配、折衣、装袋、棋子、充电器、拼词 | 双臂Piper-X435 | 未统计；157命中目录 | joint position＋夹爪（配置；未抽查） | 两套同臂方案暂不选 | 不共用普通Piper动作契约 |
| **`droid`** | 真机；11机构success子集，去静态帧 | **单臂Franka Panda** | **39,481；完整** | **joint position＋夹爪；8维** | **LIBERO预训练主力** | 本地reader取观测关节目标，不代表原始DROID所有动作格式；需joint到EEF适配 |
| `rh20t_franka` | 真机多任务；部分逐帧语言 | Franka，精确型号/夹爪待核 | 622；完整 | joint position＋夹爪 | LIBERO预训练候选 | 核实Panda；HWM instruction参数冲突待核 |
| **`robocasa_pretrain`** | 厨房仿真；非移动、非MimicGen | 环境机器人型号待逐记录确认 | **21,237；完整** | **delta EEF / OSC＋夹爪；7维**；HWM可转目标EEF pose | **LIBERO预训练条件候选** | mobile=False不证明单Panda；先核本体 |
| **`robocasa_pretrain_mg`** | 厨房仿真；非移动MimicGen生成记录 | 环境机器人型号待核 | **436,964；完整** | **delta EEF / OSC＋夹爪；7维**；HWM可转目标EEF pose | **LIBERO大规模预训练条件候选** | 与普通pretrain共享包、按记录标记区分；核本体/去重 |
| `robocasa_target` | 厨房仿真非移动target任务 | 环境机器人型号待核 | 16,299；完整 | delta EEF / OSC＋夹爪；7维 | LIBERO预训练条件候选；RoboCasa自身后训练 | 留出取决于评测目标，不按target名称一律排除 |
| `abc130k` | 真机长轨迹、多任务；外部WAM英文段 | 双臂YAM | 106,165；完整；另1,359 val | joint position＋master夹爪；14维 | 两套同臂方案暂不选；多本体预训练可用 | YAM不是Piper；train/val禁止混用 |
| `agibot` | 真机；去静态帧，多任务及动作段语言 | G1_120s双臂、头部/机身 | 部分112,846；1包失败 | joint position＋机身/头部量＋夹爪；原始20维 | 两套同臂方案暂不选；多本体预训练候选 | 非纯关节向量；语言原帧边界映射未解决 |
| `interna1_arx_lift2` | InternData-A1多任务；LMDB真/仿组成待核 | ARX Lift2 | 部分157,710；6包失败 | joint position＋夹爪；14维；HWM替换master夹爪 | 两套同臂方案暂不选 | Lift2不是X5A；intern_piper只是适配标签 |
| `table30v2_ur5` | Table30真机；水果整理、分类、碎纸 | 单臂UR5＋WSG | 3,073；完整 | joint position＋夹爪 | RoboTwin-UR5变体预训练候选 | 单双臂布局需适配；不属Piper/Panda方案 |
| `table30v2_arx5` | Table30真机；插花、挂杯、挑块、开灯、浇花、擦桌 | ARX X5A recorded-EE | 6,250；完整 | **当前reader为joint position＋夹爪** | RoboTwin-ARX变体预训练候选 | recorded-EE是URDF名称，不能认作EEF动作；单双臂需核 |
| `table30v2_dos_w1` | Table30真机；折衣、叠碗、抽屉、扫垃圾、绳结 | DOS-W1 | 12,043；完整 | joint position＋夹爪 | 两套同臂方案暂不选；多本体预训练可用 | Table30自身评测按协议留出 |
| `rh20t_flexiv` | 真机多任务cfg1 | Flexiv | 2,844；完整 | joint position＋夹爪 | 两套同臂方案暂不选 | 精确夹爪/安装/语言待核 |
| `rh20t_flexiv_v2` | 真机多任务cfg2 | Flexiv | 1,493；完整 | joint position＋夹爪 | 两套同臂方案暂不选 | v2是采集配置，不自动当新任务 |
| `rh20t_ur5` | 真机多任务cfg3 | UR5 | 513；完整 | joint position＋夹爪 | RoboTwin-UR5变体预训练候选 | 单双臂、WSG、控制单位待核 |
| `rh20t_ur5_v2` | 真机多任务cfg4 | UR5 | 1,545；完整 | joint position＋夹爪 | RoboTwin-UR5变体预训练候选 | 与cfg3配置/夹爪差异待核 |
| `rh20t_kuka` | 真机多任务cfg6 | KUKA | 1,224；完整 | joint position＋夹爪 | 两套同臂方案暂不选 | 独立本体预训练候选 |
| `rh20t_kuka_v2` | 真机多任务cfg7 | KUKA | 895；完整 | joint position＋夹爪 | 两套同臂方案暂不选 | 不按v2直接认定无重复 |
| `behavior_manipulation` | 家庭仿真操作；clip级技能/子任务语言 | R1-Pro | 未知；50包全失败 | 20维观测关节/机身量＋3维底盘轨迹 | 两套同臂方案暂不选 | 已读0不是源为空，先修读取 |
| `behavior_navigation` | 家庭仿真导航片段 | R1-Pro | 未知；50包全失败 | 关节/机身量＋底盘轨迹；非纯臂动作 | 两套同臂方案暂不选 | 共享默认未选、权重0 |
| **`robotwin2_0_piper`** | **仿真**；27任务clean/noise | 双臂Piper | **13,329；完整**（clean 5,333 / noise 7,996） | **joint position＋夹爪；14维** | **RoboTwin-Piper后训练，不进预训练** | 默认先clean，noise留增强实验；不冒充默认ALOHA榜单 |
| `robotwin2_0` | 仿真clean/randomized | ALOHA v2配置 | 29,340；完整（4,474 clean / 24,866 randomized） | joint position＋夹爪；14维 | RoboTwin默认本体后训练，不进预训练 | 库存数量不等于官方示范预算 |
| `robotwin1_0` | 仿真RoboTwin1任务 | ALOHA v1 | 1,700；完整 | joint position＋夹爪；14维 | RoboTwin后训练，不进预训练 | v1/v2不同设置，不混报 |
| `robotwin2_0_ur5_wsg` | 仿真clean任务 | 双臂UR5＋WSG | 2,032；完整目录 | joint position＋夹爪 | RoboTwin-UR5后训练，不进预训练 | 训练适配deferred |
| `robotwin2_0_arx_x5a` | 仿真clean任务 | 双臂ARX X5A | 2,306；完整目录 | joint position＋夹爪 | RoboTwin-ARX后训练，不进预训练 | 训练适配deferred |
| `robotwin2_0_franka_panda` | 仿真clean任务 | **双臂**Franka Panda | 2,269；完整目录 | joint position＋夹爪；16维 | RoboTwin双Panda后训练，不进预训练 | 非LIBERO单Panda；训练适配deferred |
| **`libero_spatial`** | 仿真空间关系suite | 单臂Panda | **439；完整** | **EEF pose＋夹爪；7维（本地abs版本）** | **LIBERO Spatial后训练** | 非所有官方版本都abs；核控制契约/示范身份 |
| **`libero_object`** | 仿真物体suite | 单臂Panda | **464；完整** | **EEF pose＋夹爪；7维（本地abs版本）** | **LIBERO Object后训练** | 独立suite训练/评测，不冒充官方完整500条 |
| **`libero_goal`** | 仿真目标suite | 单臂Panda | **432；完整** | **EEF pose＋夹爪；7维（本地abs版本）** | **LIBERO Goal后训练** | 不放本路线预训练 |
| **`libero_10`** | 仿真Long/10长程suite | 单臂Panda | **382；完整** | **EEF pose＋夹爪；7维（本地abs版本）** | **LIBERO Long后训练** | 四suite合计1,717，不是每模型1,717 |
| `egodex` | 人类操作；手/人体关键点、世界变换 | 人体/人手 | 314,445；完整train | 非机器人动作；关键点XYZ/变换，HWM构造手位姿 | 两套均可补视觉/人类动作支路 | 不直接监督机器人joint/EEF；test原始3,243条不进train |
| **InternData-A1 LeRobot / Franka** | 仿真basic、articulation、long、pick-and-place及updated | Franka标签，精确Panda配置待核 | 未统计；6路径项，挂载未验收 | **待核转换字段**；不照搬LMDB joint语义 | **LIBERO预训练候选** | 核单Panda；新旧版本/LMDB副本去重 |
| **InternData-A1 LeRobot / Split ALOHA** | 仿真四任务族＋updated articulation | Split ALOHA with Piper候选 | 未统计；5路径项 | 待核LeRobot动作字段 | **RoboTwin-Piper预训练候选** | 与原生LMDB可能重复；安装/控制需适配 |
| InternData-A1 LeRobot / Lift2 | 仿真四任务族＋updated articulation | ARX Lift2 | 未统计；5路径项 | 待核，不按intern_piper猜本体 | 两套同臂方案暂不选 | 不与原生Lift2部分数相加 |
| InternData-A1 LeRobot / Genie1 | real/genie1及sim basic、PnP、updated basic | Genie1 | 未统计；4路径项 | 待核转换字段 | 两套同臂方案暂不选 | InternData共20路径，不是20套独立语料 |
| **RoboMIND LeRobot / Franka** | 1.0/1.1/1.2；1RGB/3RGB、双FR3、仿真等 | Franka/Panda/FR3、单双臂线索 | 未统计；挂载未验收 | 待核各子集joint/EEF字段 | **筛单Panda后用于LIBERO预训练** | FR3、双臂、相机副本、版本分开核对 |
| **RoboMIND LeRobot / AgileX** | 1.0/1.1 agilex_3rgb | AgileX；具体臂型待核 | 未统计；挂载未验收 | 待核；agilex标签不证明Piper/ALOHA | **确认Piper后用于RoboTwin-Piper预训练** | 尚无默认ALOHA同本体证据 |
| RoboMIND LeRobot / 其他 | UR、TienKung gello/xsens/prod1、simulation | UR/TienKung等 | 未统计；与上两项共17路径 | 待核各子集字段 | UR变体候选；其余多本体预训练 | 重复episode和仿真本体待核 |
| DROID LeRobot / droid、droid_2 | DROID转换副本 | 单臂Panda候选 | 未统计；2路径项 | 待核；本地原生LMDB为joint position | LIBERO预训练候选 | 不与39,481条LMDB直接相加 |
| AgiBotWorld-Beta2.1 LeRobot及_2/_3 | 真机夹爪/灵巧手格式 | AgiBot | 未统计；3路径项 | 待核，gripper/dex分开 | 两套同臂方案暂不选 | 与过滤版LMDB关系待核 |
| Galaxea LeRobot | 机器人操作 | Galaxea，精确型号待核 | 未统计；1路径项 | 待核 | 两套同臂方案暂不选 | 独立本体 |
| Humanoid_everyday_10hz LeRobot | 人形日常操作 | Unitree标签 | 未统计；1路径项 | 待核 | 两套同臂方案暂不选 | 精确硬件/频率待验收 |
| RoboCOIN / g1edu、leju、r1lite | 多机器人操作 | G1 EDU / 乐聚 / R1 Lite | 未统计；各1路径项 | 待核各本体字段 | 两套同臂方案暂不选 | R1 Lite不等同R1-Pro |
| RH20T LeRobot | RH20T转换集合 | 多本体 | 未统计；1路径项 | 待核转换字段；原生LMDB为joint position | 筛Panda用于LIBERO；UR用于RoboTwin对应变体 | 与原生7源潜在重复 |
| OXE / open-x-embodiment LeRobot | 多本体集合 | 多种，必须展开子集 | 未统计；1集合入口 | 混合动作体系；本地joint/EEF/delta字段待核 | 筛同臂子集后考虑两套预训练 | 不能整包当Piper或Panda |
| Bridge / RT-1示例 | bridge_orig / fractal转换入口 | oxe_bridge / oxe_rt1标签 | 未统计；示例入口 | 待核各格式字段 | 两套同臂方案不直接选 | OXE子集/副本不算独立新增总量 |
| RobotData/2025-challenge-demos | 挑战示范LeRobot | R1-Pro标签 | 未统计；1路径项 | 待核 | 两套同臂方案暂不选 | 不等于Piper challenge |
| **Table30 RoboChallenge示例** | UR5、ARX5、DOS-W1任务混合入口 | 以上三本体；无新增Piper证据 | **未独立统计；可能复用Table30** | 待核示例字段；原生Table30为joint position | 同臂筛选后预训练；Table30自身评测按协议留出 | **不是能与table30v2直接相加的新数据包** |
| Piper任务示例 | Grasp-Anything、折纸盒、装袋、难插槽 | Piper候选 | 未独立统计；复用Beijing等 | joint/EEF取决于模式 | RoboTwin-Piper预训练筛选参考 | 不算新语料 |
| Robotwin / LIBERO-plus示例 | clean/random、eef10、窗口转换配方 | 对应benchmark本体 | 未独立统计 | 模式相关joint/EEF，逐配方核对 | 对应benchmark后训练 | 转换格式不是新数据；Robotwin全留后训练 |
| RoboCasa365示例 | human300预训练、atomic/composite目标集 | 本体待核 | 未统计 | 待核动作/环境配置 | 确认单Panda后用于LIBERO预训练 | 与v1.0重叠待核 |
| RoboCasa tabletop / Fourier GR1示例 | GR1统一24任务路径、历史窗口变体 | GR1 arms＋waist | 未统计；1000名称不作轨迹数 | 待核关节/机身/EEF字段 | 两套同臂方案暂不选 | 历史配置不增加独立语料 |
| RoboDojo示例 | ARX X5仿真v30/v21及语言变体 | ARX X5 | 未统计 | 待核示例字段 | RoboTwin-ARX变体预训练候选 | RoboDojo自身评测按协议留出 |
| VLA-Arena示例 | L0 S/M/L仿真任务 | Franka标签，精确本体待核 | 未统计 | 待核 | 确认单Panda后用于LIBERO预训练候选 | VLA-Arena自身评测按协议留出 |
| DOMINO / CALVIN / SO101 / demo示例 | benchmark、单任务、占位入口 | 多种/待核 | 未统计 | 待核，不按libero_franka标签认本体 | 两套同臂方案不直接选 | 非已确认大规模库存 |
| BEHAVIOR示例 | challenge、另一格式/版本入口 | R1-Pro标签 | 未统计 | 待核 | 两套同臂方案暂不选 | 示例不证明失败LMDB已修复 |
| HumanData/EgoDex LeRobot | 人手操作转换版 | 人手 | 未统计；1路径项 | 人手表示，转换字段待核 | 视觉/人类动作辅助 | 与原生EgoDex潜在重复 |
| HOI4D / HoloAssist / HOT3D / OakInk2 / SEA-small / TACO | 人类操作/手物交互 | 人手/人体 | 未统计；各1路径项 | 非机器人joint目标；具体关键点/位姿待核 | 视觉/人类动作辅助 | 不直接加入机器人动作loss |
| TASTE-Rob LeRobot | 清单归HumanData，实际监督待核 | 待核 | 未统计；1路径项 | 待核，不凭名称认机器人动作 | 待确认 | 查适配器/媒体 |
| EgoExo4D / EPIC-KITCHENS / Ego4D / egocentric-10k | 人类视频；Ego4D操作分片 | 人体/视频 | 未统计；1 / 1 / 17 / 1路径项 | 无已验收机器人动作；视频支路 | 两套均可补视频预训练 | 分片不等于独立数据集；媒体根未验收 |
| EgoSuite | 手部物理表示、train/val builder | 人手 | 未统计；媒体根未确认 | 手位姿/物理表示，非机器人joint | 人类动作辅助 | 不在共享49源；示例路径不是已收录证据 |
| ShareGPT4V COCO | 图文JSON、VLM联合训练 | 无机械臂 | 未统计；本机可用性未核 | 无动作 | 两套图文辅助；**不是轨迹** | 不与caption/QA副本重复计数 |

## 数量与证据入口

- **覆盖范围**：原生49来源逐项列出；LeRobot `all_dataset` 的78路径项按本体/数据族合并；示例不算新增独立数据。共享默认只选39源，定义存在不证明某次训练使用。
- **动作依据**：`juice/data/trajectories/hwm.py`、HWM `starVLA/config/holobrain_data_configs/config_*_dataset.py`及对应reader。[动作/夹爪审计](ACTION_NORMALIZATION.md)、[语言标注](LANGUAGE_ANNOTATIONS.md)、[RoboTwin本体库存](ROBOTWIN2.md)。
- **媒体路径**：旧41源在 `data/trajectory_sources.json`；新增8源及命中数在 `robotwin2_inventory.json`。HWM源码在 `/home/users/yaoting.huang-labs/hwm-main/`；LeRobot清单为其 `starVLA/dataloader/gr00t_lerobot/mixtures.py`。LeRobot挂载未验收，不能自动当成原生LMDB地址。
- **我们自己的catalog**：12源为 `/horizon-bucket/robot_lab/users/yaoting.huang-labs/catalog/hwm_selected/v1_20261103_e96b0d2bddba/<source>/`；ABC为 `/horizon-bucket/robot_lab/users/yaoting.huang-labs/catalog/abc130k/v1_20261103_7284dcf53389/`；其他旧源为 `/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/trajectory_catalogs/hwm_native_v1/<source>/`。登记见 `data/processing_info.json`。**catalog在我们目录不表示媒体已复制到我们JFS。**
- 数量来自2026-10-28至2026-11-03扫描快照；未新扫全集、未生成去重/train/val manifest、未启动训练。预训练按episode/session划分，禁止同轨迹窗口跨集；最终benchmark评测另行隔离。
- HWM来源文件SHA256：`1361be10c72b5dae7e0d7c48964bdeaf92a7a4d16269cb57aa15fd841b3cba65`；ZIP注释标识：`459c913e56b9725385f090752d388dc295925a01`（非独立Git核验）。本次只整理此文档，不改冻结登记和训练选源。
