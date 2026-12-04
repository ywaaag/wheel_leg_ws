# Codex 会话索引

本文件记录本项目各 Codex 会话的 ID、职责和可复制引用，供新会话确定协作对象。它维护人员与会话的对应关系；稳定规则见 [AGENTS.md](AGENTS.md)，当前任务见 [STATUS.md](STATUS.md)，模块边界见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 登记表

引用键用于文档和沟通；联系会话使用完整 HAPI Session ID。尚未核实的身份保留为 UNKNOWN，不按标题猜测。

| 引用键 | 会话职责 | HAPI Session ID | 会话引用 | 最近核实 |
|---|---|---|---|---|
| `public-integration` | 公共框架、只读训练看板与跨领域集成；唯一 main 串行集成人 | `76f769e5-de2c-40a7-881a-174c5ad24cef` | [公共框架与最终集成](/sessions/76f769e5-de2c-40a7-881a-174c5ad24cef) | 2026-11-18 |
| `motion-spin` | Motion／Spin 领域；Motion PPO 与 Stair 训练唯一负责人 | `efdb6e8c-3b9f-4924-af78-0182cfda2298` | [Motion／Spin 领域与训练](/sessions/efdb6e8c-3b9f-4924-af78-0182cfda2298) | 2026-12-04 |
| `recovery-training` | Recovery 起身训练领域；奖励、课程、完整恢复、来源保护及训练分支集成；Recovery PPO 唯一负责人 | `28fcbdf7-17ad-4af3-958f-96e5dbd17c4b` | [Recovery 领域与训练](/sessions/28fcbdf7-17ad-4af3-958f-96e5dbd17c4b) | 2026-11-18 |
| `distill-deploy` | 跨任务蒸馏、部署导出与训练／电控合同集成；Motion 三Teacher自动BC补教负责人 | `7e855c08-0408-4c8a-aafd-3b6b29238d96` | [蒸馏、部署与电控合同集成](/sessions/7e855c08-0408-4c8a-aafd-3b6b29238d96) | 2026-11-18 |
| `jump` | Jump 领域实现、集成验收与唯一 Jump 训练负责人 | `bd9b1e6d-f441-479c-9565-9b42574e9395` | [Jump 领域与训练](/sessions/bd9b1e6d-f441-479c-9565-9b42574e9395) | 2026-11-18 |

## 公共框架与最终集成

- HAPI Session ID：`76f769e5-de2c-40a7-881a-174c5ad24cef`。
- Codex Thread ID：`01a1c2d2-437c-7e92-8013-2c3197045e48`；两项身份均从当前会话进程环境核实。联系使用 HAPI ID，底层会话重建后重新核实 Thread ID。
- 负责公共 CLI、配置与 dispatch 接线、owner／worker／driver 生命周期、公共 PPO 装配与性能记录接口；复用既有预算、停止恢复、推理 factory、ModelIndex 和 RuntimePaths，不另建训练入口或索引。
- 负责跨领域交付审阅与 main 唯一串行集成、集成态 CPU／portable 与干净检出验收、架构检查和 CI、文档导航、已完成分支／worktree的安全收尾。
- 负责公共只读训练与能力看板、远端只读产物接入、依赖闭包与路径搬迁、云端准备的公共边界；不把快照当实时存活证明，不将训练窗口、固定模型验证和实机结果混用。
- 当前任务是接收已验收领域提交、维护会话职责索引与公共接口，并保留集成收据。本次重构已结项；新增能力、算法效果与持续提速作为正常开发任务处理，不重开迁移工程。
- Motion／Spin、Recovery、Jump 的任务语义与训练操作由各自负责人管理；蒸馏／部署与 sim2sim 等交付由对应负责人验收后串行集成。本会话不接管活动训练，不因合入代码而修改冻结目录、重启任务、刷新预算或同步远端。源码合入与模型能力验收分别记录。

可直接复制的会话引用：

```text
See session "公共框架与最终集成" (/sessions/76f769e5-de2c-40a7-881a-174c5ad24cef) for context.
```

职责与任务定位：

| 内容 | 入口 |
|---|---|
| 唯一源码主仓与集成主线 | `/home/kellen/wheel_leg_refactor_ws`；`main` |
| 公共固定开发分支与工作区 | `dev/core`；`/home/kellen/wheel_leg_worktrees/core` |
| 协作规则与正式扩展位置 | [AGENTS](AGENTS.md)、[ARCHITECTURE](ARCHITECTURE.md) |
| 正式用法与当前任务 | [README](README.md)、[STATUS](STATUS.md) |
| 合入审阅问题 | [PR 模板](.github/PULL_REQUEST_TEMPLATE.md) |
| 模型、依赖与运行证据数据根 | `/home/kellen/wheel_leg_training_data`；复用现有 `models.json` 和逐文件 SHA 路径映射 |
| 本批公共集成收据 | 数据根 `history/branch_integration_20261118/`；各收据绑定自身提交，不拼接成另一源码版本的通过结果 |

公共开发长期复用 `dev/core`；每个可验收交付串行合入main后，在原领域分支同步main继续。仅相互阻塞的真实并行工作或冻结版本隔离才建临时工作区；合入后仅清理无活动或恢复消费者的临时工作区。领域冻结目录由其负责人核对后退役。本索引只说明职责，不登记训练进度或代替实际运行身份与授权。

## Motion／Spin 领域与训练

- HAPI Session ID：`efdb6e8c-3b9f-4924-af78-0182cfda2298`。
- Codex Thread ID：`01a235bf-0452-7d00-a817-8262af3f475e`，从当前进程环境核实。HAPI 引用和训练终态提醒使用上表的 HAPI ID；会话重建后重新核实。
- 负责 Motion／Spin 的任务语义、动作与观测合同、课程、奖励、质量门、来源保护和领域验收；负责 Motion PPO／Stair 的训练接续与预算核对。
- 负责数据根 `motion_preservation` 和本会话名下的 Motion PPO／Stair 产物。Motion050 蒸馏目录归 `distill-deploy`。
- 与独立蒸馏／部署负责人协作处理 Teacher 资格、路由与能力矩阵，不接管对方活动 BC 任务；Jump、Recovery、公共生命周期和 main 集成由各自负责人管理。
- Spin 的目标与来源按 [Spin 能力矩阵](docs/SPIN_CAPABILITY_MATRIX.md)维护；本项登记不表示已启动 Spin 训练。

可直接复制的会话引用：

```text
See session "Motion／Spin 领域与训练" (/sessions/efdb6e8c-3b9f-4924-af78-0182cfda2298) for context.
```

领域与任务定位：

| 内容 | 入口 |
|---|---|
| Motion 目标与能力证据边界 | [Motion 能力矩阵](docs/MOTION_CAPABILITY_MATRIX.md) |
| Isaac／MuJoCo／实机执行合同 | [Motion 执行口径](docs/MOTION_EXECUTION_ALIGNMENT.md) |
| 蒸馏与最佳 Student、恢复状态的用途 | [Motion 蒸馏工作流](docs/MOTION_DISTILLATION_WORKFLOW.md) |
| Motion v10 PPO 后继 run | `/home/kellen/wheel_leg_training_data/motion050_core_maneuver_v10_f102afc1_formal_8435_r2` |
| Stair v11 接续入口 | `/home/kellen/wheel_leg_training_data/motion040_stair020_contact_tuck_reset_local_v11` |
| 各 run 绑定的不可变源码 | 由各自 `run.json` 中 `source.root` 和 `config.assets.source_release` 定位；日常开发继续用 `dev/motion` |

run 定位会随任务切换而更新；实际状态、累计消耗、checkpoint 与冻结依赖分别核对原 run 的 `state.json`、`budget.json`、`run.json` 及恢复身份记录。本索引不复制训练进度，不授予模型能力通过结论。

## Recovery 领域与训练

- HAPI Session ID：`28fcbdf7-17ad-4af3-958f-96e5dbd17c4b`。
- Codex Thread ID：`01a1d3cc-5406-79c0-bb7a-5a8eef13c113`，本次从进程环境核实。联系使用 HAPI ID；底层会话重建后重新核实 Thread ID。
- 负责 Recovery 起身的任务语义、奖励、课程、阶段与命令时序、Actor／Critic 合同、PPO 装配、完整保存恢复、预算接续、教师来源保护及训练领域验收。复用公共 CLI、owner／worker／driver、ModelIndex 和 RuntimePaths。
- 区分原 v8／v9 的自主起身并连续保持10秒，与腿主导低轮速配方的收短／转腿可重叠、抬升、接稳0.5秒目标；分别维护候选和能力证据，不互授通过。
- 当前任务是保全用户已暂停的 Recovery run 与冻结来源，维护恢复入口及领域语义。`ca67cbb` 训练交付已合入 `5bfc65a`；progress、leg 与 training-integration 三组无消费者本地分支／worktree已退役，原模型、账本和证据保留。
- 蒸馏、DAgger、MuJoCo 起身与电控交接由 `distill-deploy` 主整理，本会话提供 Recovery 教师适用性、阶段与资格语义审阅，避免重复集成。通用采集、普通播放与确定性推理不等于独立 sim2sim 资格；未定义任务成绩保持 UNKNOWN。
- main 由 `public-integration` 串行集成；不接管 Motion／Stair、Jump 或其他负责人的训练，不因合入或存储通知移动冻结依赖、重启任务或刷新预算。Recovery 暂停期间不自动续训；进度查询仅按用户请求作单次只读快照。

可直接复制的会话引用：

```text
See session "Recovery 领域与训练" (/sessions/28fcbdf7-17ad-4af3-958f-96e5dbd17c4b) for context.
```

职责与任务定位：

| 内容 | 入口 |
|---|---|
| Recovery 训练合同与支持边界 | [Recovery 训练合同](docs/RECOVERY_LEG_DRIVEN.md) |
| 教师2100蒸馏与部署协作 | [Recovery 蒸馏说明](docs/RECOVERY2100_DISTILLATION.md)；负责人 `distill-deploy` |
| 用户暂停的 run | `/home/kellen/wheel_leg_training_data/2026_11_15__recovery_overlap_remaining8203` |
| 暂停 run 冻结源码与分支 | `/home/kellen/wheel_leg_recovery_overlap_ws`；`recovery/overlap-short-turn`；`f3634431bc6018f8718eb01a88d588daf95c8832` |
| 原账本续训与授权边界 | 数据根 `recovery_overlap_20261115/CONTINUE.md`；实际恢复须用户明确继续 |
| 教师2100及旧 v9 部署源码 | `/home/kellen/wheel_leg_recovery_ws`；`recovery/continuation-reset`；`6de00aebdda7343df53789fb34d36928a7b9cf1a`，仍有部署源码消费者 |
| 训练交付与清理证据 | 数据根 `history/recovery_training_integration_20261117/delivery_main90.json`、`closeout_after_cleanup.json` |
| 公共集成验收收据 | 数据根 `history/branch_integration_20261117/recovery_training/verification.json` |

本表只登记职责和任务入口。实际状态、消耗、checkpoint 与冻结依赖读取原 run 的 state、budget、run 和恢复身份；不复制 PID、逐轮进度或能力成绩。固定教师2100、最终3149、暂停u10及下游依赖继续保护，不能按分支名、update或文件大小推定可删除。存储位置以磁盘负责人的迁移收据和实际路径为准；本次登记不操作训练、模型、预算、硬件或数据搬迁。

## 蒸馏、部署与电控合同集成

- HAPI Session ID：`7e855c08-0408-4c8a-aafd-3b6b29238d96`。
- Codex Thread ID：`01a1d3c9-9761-79d1-9c78-5253351de7ba`，本次从进程环境核实。HAPI 联系与会话引用使用前者，不能混用。
- 主审跨任务公共监督与部署链：多Teacher标签及当前可见输入路由、物理单位转换、完整episode划分、BC／DAgger、最佳Actor选优、完整BC状态停止恢复，以及PT／ONNX／C权重与真实状态golden的身份和数值对应。复用公共CLI、owner／worker、ModelIndex与RuntimePaths。
- 负责训练仓与电控仓之间的观测列序、归一化、decoder、动作中心、previous、PD／限矩、时序、V4及弹簧补偿边界；保持两个Git仓库，只共享C核心与执行契约，不把训练生命周期搬进固件仓。
- 当前管理Motion三Teacher自动补教任务：固定vM1 MuJoCo、31D／256学生和原050中心，只要求复刻同条件路由Teacher已经通过的能力。原worker自动循环闭环测试、失败状态补教及选优；不依赖会话轮询，独立最终检查通过后才导出部署候选。
- Motion／Recovery负责人确认各自任务资格与评分；Jump特有训练及C／FSM语义由Jump负责人确认。本会话不接管Motion／Stair PPO、Recovery PPO或Jump训练；main串行集成由公共负责人 `76f769e5-de2c-40a7-881a-174c5ad24cef` 负责。

可直接复制的会话引用：

```text
See session "蒸馏、部署与电控合同集成" (/sessions/7e855c08-0408-4c8a-aafd-3b6b29238d96) for context.
```

职责与任务定位：

| 内容 | 入口 |
|---|---|
| 训练主仓 | `/home/kellen/wheel_leg_refactor_ws` |
| 电控集成仓 | `/home/kellen/combat-dm-balance-control-integration` |
| 公共蒸馏流程与停止恢复 | [Motion 蒸馏工作流](docs/MOTION_DISTILLATION_WORKFLOW.md) |
| 能力与执行合同 | [Motion 能力矩阵](docs/MOTION_CAPABILITY_MATRIX.md)、[Motion 执行口径](docs/MOTION_EXECUTION_ALIGNMENT.md) |
| 当前自动补教配方 | `configs/jobs/motion050_teacher_replication_auto.json`；以原run绑定版本为准 |
| 本会话管理的自动补教run | `/home/kellen/wheel_leg_training_data/motion050_teacher_replication_v4` |
| v4冻结源码与分支 | `/home/kellen/wheel_leg_motion_replication_v4_ws`；`motion/teacher-replication-continuation`；`5afc9e328853e389c76deb26e727aad0a7d72a48` |
| 前段v3冻结源码 | `/home/kellen/wheel_leg_motion_replication_ws`；原run、Teacher资格及开发参考仍是后继依赖 |
| 启动、来源与交付凭据 | `/home/kellen/wheel_leg_training_data/motion050_teacher_replication_20261118/continuation_v4/` |
| main集成收据 | `/home/kellen/wheel_leg_training_data/history/branch_integration_20261118/teacher_continuation/verification.json` |

本表只登记负责人和任务入口。实际状态、选中Actor、latest完整BC、累计消耗及部署验收分别读取原run的state、iteration、budget与manifest，不在本表复制PID、逐轮进度或能力成绩。代码合入main不授权热改、重提训练或清理仍有消费者的冻结目录；本次登记不操作训练、模型、预算或硬件。

## Jump 领域与训练

- HAPI Session ID：`bd9b1e6d-f441-479c-9565-9b42574e9395`。
- Codex Thread ID：`01a1d3cc-9107-71c0-b9dd-d7df8a0229e2`，本次从进程环境核实。联系与会话引用使用 HAPI ID；底层会话重建后重新核实 Thread ID。
- 负责 Jump 任务语义、Actor／Critic 与观测／动作合同、C／FSM、课程、奖励、物理接触、terminal／partial reset、GPU 执行与性能，以及完整保存恢复、来源和预算核对、候选分池及播放／导出消费者的领域验收。
- 当前管理有效蹬地配方与原地起跳课程的持续训练，分析正常 PPO 结束回合中的起跳、上升和落稳表现；后续扩展带速度跳跃。后端工程验收与模型能力分开记录，不以奖励、loss 或保存恢复通过代替能力认证。
- 复用统一 CLI、owner／worker、公共 driver、Jump adapter 和既有 PPO；不另建 trainer、watcher、预算系统或模型索引。学习状态完整恢复与物理 fresh-reset 分开表达，消耗按原账本累计。
- 只管理 Jump；不操作 Motion／Stair、Recovery 或其他负责人的任务。共享本机 GPU，Motion 优先；需要改变负载时重新核实 GPU UUID、显存与实际消费者，不沿用历史资源快照。
- main 交付由公共负责人串行集成。活动训练源码保持冻结；在非活动工作区开发与验收，合入代码不授权热改、重启或清理仍有消费者的目录。

可直接复制的会话引用：

```text
See session "Jump 领域与训练" (/sessions/bd9b1e6d-f441-479c-9565-9b42574e9395) for context.
```

职责与任务定位：

| 内容 | 入口 |
|---|---|
| Jump 合同、课程与奖励 | [Jump 起跳配方](docs/JUMP_FIRST_TAKEOFF_RECIPE.md) |
| 当前有效蹬地设计配置 | `configs/jobs/jump_effective_push_isaac_prepared.json`；设计配置为零额度，实际执行以原 run 冻结配置为准 |
| 当前 Jump run 定位 | `/home/kellen/wheel_leg_training_data/2026_11_18__jump_effective_push4096_remaining7936` |
| 该 run 的冻结源码与分支 | `/home/kellen/wheel_leg_jump_effort_ws`；`jump/effective-push`；`5b8b2b6e390c6fd2aefc2c6a84f4546dd154aa26` |
| 当前恢复身份入口 | 原 run 的 `resume_formal_r5031637_07c5b0.json`；不以首次 startup 握手代替 |
| 源码、接续与验收证据 | `/home/kellen/wheel_leg_training_data/jump_effective_push_20261118/` |
| 旧 stationary 冻结来源 | `/home/kellen/wheel_leg_jump_stationary_ws`；旧 run、完整 checkpoint 与源码仍有恢复消费者，暂留 |

本表只登记身份、职责与任务入口。实际状态、累计消耗、checkpoint、课程及能力结果读取原 run 的 `state.json`、`budget.json`、`run.json`、恢复身份和正常 PPO 数据，不在本表复制 PID、逐轮进度或能力成绩。冻结目录在确认没有活动或恢复消费者后再退役；本次登记不改变训练、模型、预算或硬件。

## 引用与维护

新会话开始时按 AGENTS 的顺序核对现场，再从本表查找职责与协作对象。HAPI 的 `/sessions/<id>` 是会话路径，使用 `inspect_peer` 只读读取上下文，不能作为本地文件搜索；确有用户授权的协调再用 `ping_peer` 联系。

各会话只维护自己负责的条目，新增时填写引用键、职责、完整 HAPI Session ID、可复制引用和核实日期。职责交接保留原 ID 并注明接替关系；标题、`active` 标记和旧 PID 都不能证明当前训练归属。公共文件变更仍由公共负责人串行集成。

身份与职责改变时更新本文件；当前进度写 STATUS，原始运行与验证证据写数据根对应任务目录。凭据不进入本文件。运行时继续使用已有 owner、ModelIndex 和 RuntimePaths，不读取会话索引决定训练、模型或预算。
