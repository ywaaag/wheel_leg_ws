# Codex 会话索引

本文件记录本项目各 Codex 会话的 ID、职责和可复制引用，供新会话确定协作对象。它维护人员与会话的对应关系；稳定规则见 [AGENTS.md](AGENTS.md)，当前任务见 [STATUS.md](STATUS.md)，模块边界见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 登记表

引用键用于文档和沟通；联系会话使用完整 HAPI Session ID。尚未核实的身份保留为 UNKNOWN，不按标题猜测。

| 引用键 | 会话职责 | HAPI Session ID | 会话引用 | 最近核实 |
|---|---|---|---|---|
| `motion-spin` | Motion／Spin 领域；Motion PPO 与 Stair 训练唯一负责人 | `a7045b76-7848-4211-9af5-1ea5d5f38b6a` | [Motion／Spin 领域与训练](/sessions/a7045b76-7848-4211-9af5-1ea5d5f38b6a) | 2026-11-18 |
| `distill-deploy` | 跨任务蒸馏、部署导出与训练／电控合同集成；Motion 三Teacher自动BC补教负责人 | `7e855c08-0408-4c8a-aafd-3b6b29238d96` | [蒸馏、部署与电控合同集成](/sessions/7e855c08-0408-4c8a-aafd-3b6b29238d96) | 2026-11-18 |

## Motion／Spin 领域与训练

- HAPI Session ID：`a7045b76-7848-4211-9af5-1ea5d5f38b6a`。
- Codex Thread ID：`01a1d3cc-117d-7331-8dd1-a182462ab43b`，本次从进程环境核实。它与 HAPI Session ID 不同，HAPI 引用使用上表的 ID；底层会话重建后应重新核实。
- 负责 Motion／Spin 的任务语义、动作与观测合同、课程、奖励、质量门、来源保护和领域验收；负责 Motion PPO／Stair 的训练接续与预算核对。
- 与独立蒸馏／部署负责人协作处理 Teacher 资格、路由与能力矩阵，不接管对方活动 BC 任务；Jump、Recovery、公共生命周期和 main 集成由各自负责人管理。
- Spin 的目标与来源按 [Spin 能力矩阵](docs/SPIN_CAPABILITY_MATRIX.md)维护；本项登记不表示已启动 Spin 训练。

可直接复制的会话引用：

```text
See session "Motion／Spin 领域与训练" (/sessions/a7045b76-7848-4211-9af5-1ea5d5f38b6a) for context.
```

领域与任务定位：

| 内容 | 入口 |
|---|---|
| Motion 目标与能力证据边界 | [Motion 能力矩阵](docs/MOTION_CAPABILITY_MATRIX.md) |
| Isaac／MuJoCo／实机执行合同 | [Motion 执行口径](docs/MOTION_EXECUTION_ALIGNMENT.md) |
| 蒸馏与最佳 Student、恢复状态的用途 | [Motion 蒸馏工作流](docs/MOTION_DISTILLATION_WORKFLOW.md) |
| 当前 Motion PPO／Stair run 定位 | `/home/kellen/wheel_leg_training_data/motion040_stair020_local_remaining9962_v5` |
| 该 run 绑定的冻结源码工作区 | `/home/kellen/wheel_leg_motion_stair_clearance_ws`；实际来源核对该 run 的 `run.json` |

run 定位会随任务切换而更新；实际状态、累计消耗、checkpoint 与冻结依赖分别核对原 run 的 `state.json`、`budget.json`、`run.json` 及恢复身份记录。本索引不复制训练进度，不授予模型能力通过结论。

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

## 引用与维护

新会话开始时按 AGENTS 的顺序核对现场，再从本表查找职责与协作对象。HAPI 的 `/sessions/<id>` 是会话路径，使用 `inspect_peer` 只读读取上下文，不能作为本地文件搜索；确有用户授权的协调再用 `ping_peer` 联系。

各会话只维护自己负责的条目，新增时填写引用键、职责、完整 HAPI Session ID、可复制引用和核实日期。职责交接保留原 ID 并注明接替关系；标题、`active` 标记和旧 PID 都不能证明当前训练归属。公共文件变更仍由公共负责人串行集成。

身份与职责改变时更新本文件；当前进度写 STATUS，原始运行与验证证据写数据根对应任务目录。凭据不进入本文件。运行时继续使用已有 owner、ModelIndex 和 RuntimePaths，不读取会话索引决定训练、模型或预算。
