# 工程结构与依赖方向

## 会话职责与协作入口

[Codex 会话索引](CODEX_SESSIONS.md)集中维护会话 ID、职责边界及可复制的 HAPI 引用。新会话按 AGENTS 核对现场后，从该索引确定协作对象；当前任务与证据仍查 STATUS，实际训练身份与配置查原 run 的状态、账本和冻结来源。

会话索引由各会话维护自己的条目，公共负责人串行集成。它属于协作文档，独立于稳定规则、模块设计和任务进度；正式源码不读取它决定运行行为，owner、ModelIndex、RuntimePaths 继续承担原有职责。

## 主调用链

```text
wheel-leg / python -m native_stand          cli.py：参数、展示、退出码
  → experiments/config.py                  一次解析，形成不可变JobConfig
  → experiments/plan.py                    --dry-run 共用同一份计划
  → simulation/dispatch.py                 操作×任务×算法×后端；execution_service()是唯一判定点
  → experiments/owner.py                   建run、写run.json/state、一次握手、停止、续训
  → experiments/worker.py                  阶段循环、计费、指标、checkpoint、终态、报告
  → simulation/driver.py                   公共阶段驱动器：调度、计费、保存、边界、资源关闭
  → simulation/engine.py                   通用PPO适配者（GenericPPOAdapter）
  → simulation/isaac/motion_backend.py     生产Motion适配者（_Adapter：V4环境+受控PPO）
  → simulation/jump_backend.py            注册ABI4合同→JumpAdapter→IsaacJump或MuJoCo UnifiedJumpEnv
  → learning/ppo/networks.py               显式输入/隐层，state_dict与既有Student一致
  → learning/ppo/assembly.py               观测列、两路学习率、完整恢复状态
  → learning/ppo/evaluate.py               完整评估（逐条件逐环境）
  → learning/distillation/loop.py          BC蒸馏与选模
  → simulation/<backend>/                  引擎适配；纯控制与时序在 simulation/timing.py
  → artifacts/                             IO、checkpoint、指标、评估、保存策略、模型引用、报告
  → integrations/hapi.py                   可选通知
```

自动迭代蒸馏从同一worker分派，具体调用链为：

```text
wheel-leg distill --config configs/jobs/motion050_iterative_auto.json
  → experiments/owner.py → experiments/worker.py → experiments/distillation_job.py
  → experiments/iterative_supervision.py
      → owner.DiagnosticPool → simulation/motion_replication_probe.py → 公共MotionPlayer
      → experiments/supervision_flow.py → learning/distillation/{routing,loop}.py
      → tasks/motion/replication_selection.py
      → 冻结候选 → 独立最终验收 → artifacts/deployment.py、c_weights.py
      → simulation/deployment_golden.py → 公共评估索引、报告和ModelIndex
```

`supervision.iteration`选择自动跨块编排；普通监督仍使用原有有序phase流程。两者共用BC数学循环、预算、停止恢复和产物协议。用法与能力边界见[自动蒸馏工作流](docs/MOTION_DISTILLATION_WORKFLOW.md)。

Jump v8 的 115D MCU Actor 用原 `distill` 接收 `precomputed_jump_relay_history_labels_v2`：完整 850 ms 回合按 episode 分集，标签是冻结 Jump Teacher 在实际访问状态上的插值前均值。更换采集分布时，新 BC 块可从上一块选中的 Actor 初始化；完整 BC 恢复仍限原块。播放清单保留原物理 run，并用独立的 `student_run` SHA 绑定小 Actor 的 BC 配方；只允许声明的隐层变化。`sim2sim` 的 `capture_poses` 可在同一次正式积分中保存每毫秒位姿。Jump v8 MCU 导出使用 `[1,115] → [1,6]` FP32 ONNX，`observation` / `mean_action`，并保留实测状态的 PyTorch、ONNX 和主机 C 核对件；板端编译与实机验收另计。

## 模块职责

| 模块 | 职责 | 不做什么 |
|---|---|---|
| `cli.py` | 参数、帮助、展示、退出码 | 不实现训练、不写状态文件 |
| `experiments/config.py` | preset 加显式覆盖、严格校验、路径解析 | 不读运行状态 |
| `experiments/plan.py` | 只读估算与计划 | 不创建文件 |
| `experiments/owner.py` | run 生命周期、进程身份、停止请求、唯一worker及有界诊断池创建 | 不训练 |
| `experiments/worker.py` | 阶段执行、计费、终态、报告 | 不解析CLI |
| `experiments/distillation_job.py` | 在公共worker中分派普通监督或自动迭代，并接预算与保存回调 | 不另建生命周期 |
| `experiments/supervision_flow.py` | 有序collect/label/fit/compare/export及同块完整恢复 | 不复制BC数学循环 |
| `experiments/iterative_supervision.py` | 最佳学生补教、开发选优、停滞停止、冻结最终与自动导出 | 不用最终集选模、不实现PPO |
| `experiments/diagnostic_batch.py` | 有界诊断attempt、部分证据与可恢复回执 | 不创建进程、不退款或重造物理状态 |
| `experiments/budget.py` | 单文件预算账本，attempt 级记账 | 不存配置副本 |
| `experiments/state.py` | `state.json` 单写入者协议 | 不从曲线反推消耗 |
| `tasks/motion` | 31D 输入编码、6D 解码、支撑中心、语义记录 | 不做项目健康检查 |
| `tasks/motion/replication_selection.py` | 配对条件校验、核心能力保护与固定优先级选优的纯计算 | 不读写文件、不创建任务 |
| `tasks/stair` | 触阶后观测合同、收腿/过棱奖励、台面站稳和晋级 | 不读场景对象、不管理进程 |
| `tasks/recovery` | 起身门槛、保持时间、进入条件 | 不复用 Motion 动作版本 |
| `learning/ppo` | 显式隐层构造、受控PPO装配、warmup 语义 | 不读状态文件 |
| `learning/distillation` | Teacher路由、单位转换、确定性BC数学循环 | 不创建worker、不消费holdout补教 |
| `simulation` | 时相纯函数、后端适配、公共阶段驱动器、分派表 | 不依赖 HAPI 或文档 |
| `learning/ppo/evaluate.py` | 完整评估执行 | 不授予能力结论 |
| `learning/distillation/loop.py` | BC蒸馏与选模 | 不用留出集补教 |
| `artifacts` | IO、checkpoint、指标、评估、保存策略、模型引用、报告 | 不知道日期配方 |
| `integrations/hapi.py` | 可选通知，异常不外抛 | 决定能否训练 |

## 依赖方向

- `tasks` 不导入 `cli`、`owner`、`report`。
- `learning` 不导入脚本或 CLI。
- `simulation` 不依赖 `integrations` 与文档。
- `artifacts` 不导入任务模块。
- `simulation/dispatch.py` 是唯一的组合判定点；后端可用性由后端 `available(job)` 决定。
- `artifacts/io.py` 是文件SHA、规范化JSON摘要、原子写入、NPZ 的唯一实现；新代码不要再写本地 helper。
- 函数内延迟导入只用于 Isaac、torch 等重依赖，不用来隐藏模块循环。

## 关键不变量

- `action` 与 `observation` 的尺度分别校验：输入 1.5 rad / 100 rad/s；输出按显式动作版本为腿0.15或0.50 rad / 轮40或80 rad/s，当前Motion／Spin配方为80，不能随输出改输入。
- `previous` 只由实际采用目标换算（`tasks/motion/encoding.py::previous_from_adopted`）。
- 完整恢复状态必须包含 Actor、Critic、optimizer、std、RNG、计数与课程状态；Actor-only 导出不能替代。
- Critic-only warmup 次数来自配置；完整恢复的 formal 不重复 warmup。
- 保存策略只清理本run中未选中、未引用的中间 checkpoint。

## Motion跨后端执行口径

训练、sim2sim、播放器和部署负责人先读[Motion执行口径](docs/MOTION_EXECUTION_ALIGNMENT.md)。当前Isaac和MuJoCo使用同源完整V4与NET分路，不额外叠旧弹簧／C补偿；已有015实机保留原补偿。采集与拟合的等效边界、尚未绑定的原CSV／烧录身份及完整电控验证要求在该文档集中维护。

复用`simulation/isaac`、`v4_response.py`、`playback_execution.py`与`control_core.py`现有消费者。共享C编码／解码／PD不等于完整`RLControlExecute`补偿链，Isaac张量执行也不等于每个子步直接调用C固件。本次说明不新增执行模式、接口或生命周期。

## 实机反馈与版本追溯

[实机版本反馈](docs/HARDWARE_FEEDBACK.md)集中记录用户提供的Motion／Recovery实机观察，字段包括类型、版本／拍摄日期、新增功能、存在问题、电控Git哈希、效果视频、数据效果.csv和备注。拍摄日期与Git日期分开，用户观察、原因假设、仿真成绩和主机测试分别标识；未提供的固件身份、视频或CSV保持UNKNOWN／未提供，不由最新分支反推。

该文档是领域证据入口，不是模型注册表、执行配置或硬件放行开关。原始附件沿用统一数据根与已有资产引用机制；ModelIndex仍负责模型引用，能力矩阵仍负责目标和验收，执行口径仍负责V4／实机合同。正式源码不读取反馈文档来改变策略、评分或控制，新增反馈不创建训练入口或生命周期。

## 历史实现与保护

`command_v6/`、`students/`、`recovery/`、`world_model/` 是冻结的历史实现，按原身份只读复用。新支撑中心Motion通过 `simulation/isaac/motion_backend.py` 使用统一worker、账本和checkpoint；物理环境只读借用r4视图，修正奖励与更新后KL位于 `tasks/motion/scale_corrections.py`、`learning/ppo/supported.py`。不启动旧supervisor。

祖先 `isolated/` 视图中以下四个文件仍软链接到仓库源码，继续作为冻结依赖保护：

- `src/native_stand/students/motion_supported_output.py`
- `src/native_stand/students/motion_centered_output.py`
- `src/native_stand/students/motion_kinematic_output.py`
- `src/native_stand/command_v6/tools/validate_cpu.py`

这些文件可能被新作业复用的环境直接读取，不能在运行时修改。

## 扩展位置与完成边界

在现有组件内接线，不设计插件发现系统，不要求每个功能新建类。配置可表达的差异先用配置；未知或未实现的操作/任务/后端组合由dispatch在引擎前拒绝，不用静默fallback或补零伪造支持。

| 变化 | 落点与复用方式 | 正式消费者/接线 |
|---|---|---|
| 超参、网络宽度、实验配方 | `configs/jobs`、`experiments/config.py`，复用网络构造器 | CLI解析与dry-run消费同一JobConfig |
| 新技能、奖励、课程、终止 | `tasks`；任务声明在`tasks/registry.py`，任务内课程/统计 | 接任务定义、观测/奖励/结束摘要及实际adapter |
| 网络、损失、算法 | `learning`；`learning/policies/factory.py`与PPO装配 | PPO/BC数学循环不同，复用owner/worker/driver/预算与恢复 |
| 后端、场景/地形、时序/执行 | `simulation`；`dispatch.py`能力选择、backend factory、`scenes.py` | 当前任务环境实际消费并读回，不只注册名称 |
| 多Teacher、聚合、补教 | `experiments/supervision_flow.py`、`iterative_supervision.py`、`learning/distillation/routing.py`、`artifacts/dataset.py` | 原collect/label/fit流程、数据/episode/split身份；配置选择自动跨块编排，不另建监督worker |
| 播放、sim2sim、部署 | `learning/inference.py`公共推理factory，`simulation/playback.py`与`simulation/sim2sim.py` | 任务合同/执行适配，复用唯一GUI/headless循环与部署golden |
| 模型/数据、恢复与保留 | `artifacts`；`ModelIndex`、`RuntimePaths`、LoadedSource/checkpoint/handoff | 唯一引用权威与加载边界；预算不随路径搬迁重置 |

PPO 后台保存沿用同一 `simulation/driver` 和 `experiments/worker`。周期到点时，训练线程取已计费更新的完整 CPU 快照；一个写入线程串行落盘、登记 ModelIndex、写 inventory、发布对应候选，再按保护规则清理。训练线程继续采样，在更新边界接收最新模型和候选，不由写入线程改训练状态或课程。首更与终态仍同步验收；最多积压一份快照，停止或出错前收齐在途写入，保存失败保留最后可用点并记录错误。不同任务仍按各自既有模式工作，当前仅允许 Jump Isaac PPO 显式开启。

实现前说明所属模块、复用能力和新增必要性。完成必须同时具有实现、正式入口/注册、必要配置/合同、实际消费者测试及当前文档。helper/独立演示不是正式接通证据。替换旧实现须审阅剩余消费者：无用途分支退役，冻结历史依赖保持原身份；不因抽象一致而合并不同控制语义。

新增配方在`configs/jobs`使用preset加显式覆盖，入口严格拒绝未知字段；执行`wheel-leg train --config ... --dry-run`检查计划，不复制旧spec或日期trainer。公开CLI/任务/后端支持变化必须一起审阅help、配置示例或当前说明，内部bug不要求机械修改README。

## 工具与脚本边界

一次性定位、打印、复现和微基准先放临时目录；有用证据持久化到run/artifacts，不把/tmp当长期依赖。长期训练、蒸馏、播放、导出、数据处理进入正式模块与统一CLI，不新增另一套launcher或训练循环。已有历史工具不批量整改；判断实际职责，不按文件名一刀切。

`scripts`允许离线分析、编译/打包、契约验证、受控测试和可复用微基准。工具调用正式模块，正式模块不导入scripts。新增工具需在此简述职责及与已有工具的区别，无需另建README/报告。例如现有`benchmark_recovery_reset_cpu.py`只测脚本I/O下reset组件与调用数；`prepare_recovery_continuation.py`只读核对来源/预算并派生准备材料，不提交worker；`test_portable_cpu.py`选择明确PORTABLE测试并启用物理/CUDA保护。

`scripts/build_rm_mujoco.py`只为完整RM地图编译独立MuJoCo库。它验证上游归档SHA，应用 `scripts/patches/` 中的限定版本补丁，并发布库、许可证及身份清单。它不安装或修改环境，也不创建仿真或播放器。

`check_architecture.py`为纯标准库静态检查，不执行目标脚本：无参数维持全量正式源码依赖/入口/全局替换检查；`--base refactor-migration-v1`额外审查tag之后的Python/shell脚本（含已提交、暂存、工作树和未忽略新增文件）。Git使用NUL列表，删除跳过、重命名检查目标。无效/缺失基点退出2；确定违规退出1；动态命令/进程target及未支持脚本语言输出REVIEW供人工核对，不声称理解任意动态行为、跨文件间接调用或所有代码重复。编译器、pytest和打包subprocess不是一律违规。公开入口/声明变化输出PUBLIC-REVIEW，不因任意文档被修改就自动认证内容正确。

`calibrate_stair_firmware.py` 是固定配对权重的有界 Isaac 测量工具，调用已有 Stair 环境和 C 执行链，仅为诊断注入配对场景、固定策略和原始记录；不调用训练入口或更新账本。`score_stair_calibration.py` 从 PhysX 接触对和 C/包序号重建事件，`replay_stair_calibration.py` 复用同一 Git blob 构建的 host/CUDA C 检查反馈、包与采用；控制权分叉后的反馈不用于预测闭环成绩。

`wheel-leg sim2sim` 的 `stair_mujoco_capability_probe_v2` 复用 MotionPlayer/V4，在冻结 vM1 上装入版本化 0.80 m 两级实体场景或 20 cm 宽单阶。明确绑定两份权重和 C host 库；同种子可分别运行实际 C 与真值 50 ms 承重回切。场景与接触读回在 `simulation`，ST01–ST07 的物理判据在 `tasks.stair.capability_v2`。1 ms 数据保存已解算接触、位姿与实际采用包，同时保留 C 的 5 ms 估算载荷。短闪断修正只用于离线评分；柔顺接触仅为显式诊断副本，不改变 vM1 基线或默认 0.50 m 手动播放。 此入口另可用 `flat_negative: stair_c_flat_negative_v1`（`owners: ["c"]`、`overlay: null`）在同一冻结平面测实际 C 误触发，记录高姿具备准入的样本和完整外扰暴露。A/B 的速度准入阈值绑定已验证的 host 回执；检测和换主仍由 C 执行。

## 已提交源码发布边界

正式新run路径：CLI解析与只读plan → owner原任务preflight → `artifacts.source_release.prepare` → 内容寻址发布 → create_run与唯一ModelIndex登记 → worker。PPO与BC复用同一次准备，不增加launcher。`RuntimeConfig`的发布根、挂载点和可选UUID属于执行配置；缺失或设备不符拒绝实际写入，plan只报告状态。

发布清单列出Git收录的src、configs、小型deployment_protocol和pyproject的相对路径、大小、执行位与SHA；Python/C/H/JSON/package data共同参与摘要。Git commit是来源，`source_identity.modules_sha256`仍仅表示Python摘要。运行树dirty/未跟踪实现拒绝；无关文档不阻塞。拒绝软链接和大型资产，外部冻结源码、资产、模型仍按原依赖清单及RuntimePaths加载，不复制整个旧仓。

发布使用私有临时目录、逐文件核验与原子rename，同内容复用；worker cwd和唯一PYTHONPATH指向发布树，禁止bytecode，Torch扩展/Numba缓存写run。run/source identity与完整checkpoint记录该manifest；ModelIndex以初始化消费者保护它及输出依赖。`RuntimePaths`只添加清单内的逐文件映射，不映射整个home，不改原spec/证据。诊断子进程继承相同运行视图，显式外部冻结依赖仍由领域加载边界核验。

已有run不经过新发布，resume沿原run记录；新发布run恢复验证其完整清单，不默认跟main。旧目录只有完成原字节发布、映射和实际CPU恢复后才能解除消费者。本轮不为活动run补写记录。模型能力、GPU、PhysX现场恢复及机械盘吞吐需各自工程证据，CPU源码隔离不授予这些结论。

## 集成门槛

按`.github/PULL_REQUEST_TEMPLATE.md`回答问题、扩展位置/消费者、复用/新增理由、替代路径、文档影响、验证与限制。合入main前审阅正式调用链、唯一生命周期、支持说明、相关测试/架构/Ruff，以及模型/数据/预算/控制合同未意外改变。CI获取完整历史和tag，执行增量检查；remote以当前Git配置为准，required checks须核验托管设置。CI文件及本地检查通过不代表平台已强制阻止不合规合并；推送须在用户授权范围内执行。

迁移已按`refactor-migration-v1`冻结范围结项；模型能力、持续提速、Recovery新配方、Jump新后端均为后续普通任务，不重启迁移项目。各领域长期复用 `dev/core`、`dev/motion`、`dev/jump`、`dev/recovery`、`dev/deployment`、`dev/playback`、`dev/sim2sim`，标准工作区为 `/home/kellen/wheel_leg_worktrees/<领域>/`。新任务和新会话先找领域负责人及已有工作区，在原分支同步main后继续；同一工作区单一主写入者。每个可验收交付由唯一公共负责人保留原提交串行merge到main，领域分支再优先快进main，不因一次交付删除固定分支。只有相互阻塞的真实并行工作或冻结版本隔离才另建临时目录，并明确负责人、用途和退出条件；无消费者的临时/中间分支正常remove/-d。活动及恢复冻结目录保持原位，不因整理Git改写。

## 生产路径与公共驱动器

`motion_backend.run()` 用 `_Adapter` 把生产步骤函数接进 `driver.run_stage`：

- `run()` 负责构造 V4 环境与受控PPO、按 `_resolve_source()` 恢复；
- `_Adapter.update_once()` 执行一次 rollout + 受控PPO 更新并返回指标；
- 阶段额度、计费、停止/样本/墙钟/空间边界、周期与终态保存、`close()` 全部由驱动器执行；
- 生产算法（KL 约束、辅助损失、控制 mask、奖励修正、课程）保持原样，未被替换为通用PPO。

`worker._execute_stage()` 按 `dispatch.execution_service()` 选适配器；评估用
`dispatch.backend_for_evaluation()` 走同一个服务选择，因此生产配置不会落到要求
`legacy_spec_path` 的通用Isaac适配器。

## 恢复来源

`motion_backend._resolve_source()` 与 `engine.initialization_payload()` 遵循同一优先级：
显式 resume → 阶段接续 → 配置声明的初始化。三种来源都只解析一次，后续适配器消费该结果。


## 架构约束（2026-11-08 起，由 scripts/check_architecture.py 执行）

| 模块 | 职责 | 不得依赖 |
|---|---|---|
| cli.py | 唯一正式入口（train/distill/resume/inspect/stop/evaluate） | — |
| experiments | owner/worker/状态/停止/预算/结算，唯一的训练进程创建点 | scripts |
| learning | PPO/BC 数学循环、蒸馏、网络与优化 | cli |
| tasks | 观测/动作/奖励/终止的任务语义与单位契约 | cli、owner、report |
| simulation | 后端、驱动器、环境交互；执行判定收敛于 dispatch.execution_service | integrations |
| artifacts | checkpoint/评估/保留的身份与原子写入 | tasks |

新增能力接入：配置可表达→只加配置；新组件→落在所属模块并由配置选择；显式 factory 参数注入，禁止跨模块改写模块全局对象。模型形状变化用配置表达；物理语义变化（列序/归一化/单位/包络/时序）必须有来源与目标契约。检查：`python scripts/check_architecture.py`（违规退出1，参数错误退出2）。

## Motion／Spin领域组合

Motion目标与能力证据的共同入口为[Motion能力矩阵](docs/MOTION_CAPABILITY_MATRIX.md)。0.34m基础优先，直线覆盖低速至±3.6m/s、斜坡速度指令和航向微调下的抗横滚，原地±2rad/s自转检查平面漂移速度≤1m/s。只有平地站立/直线要求双腿对称；水平转弯允许腿长差，按真实速度/yaw实测上限。地形和其他高度各自评分，单级20cm台阶由独立Stair策略评分。矩阵区分目标、已接通的合同及证据等级。

配方复用`configs/jobs`，课程/统计/候选复用`tasks/motion`，执行复用生产adapter，逐模型成绩和引用复用`artifacts`及ModelIndex；不新增平行训练、评估或模型索引。目标按配方及实际消费者逐项接线，不回写冻结训练；当前实现缺口见矩阵，下述v3准备配方保留其历史身份。

`tasks/motion/execution_statistics.py`累计Student有效样本的六通道执行诊断；生产adapter仅在每100更新的报告更新采集，并写入同一`diagnostics/update_*.json`的`cohort_execution_statistics`。cohort_index与同文件onpolicy.rows/阶段cohort顺序一致，用于区分命令、DR和方向。统计覆盖该更新rollout的策略步末reset前快照，非100更新窗口、非1ms积分；设备端固定形状归约，导出时统一读回。不接课程/候选评分，不改变PPO、执行缓存或保存恢复状态；原physical_control保留为最后策略步的全环境读回。

`motion48_turn_focus_branch_v3`复用SplitCourse，增加显式focus权重、初始档位、基础保留晋级门槛；stage将75%行进转弯响应门槛传给同一maneuver_statistics，原地自转和旧课程默认不变。未实现全矩阵自动调度或高度前置门槛。u1500的`full_motion_course_preparation_v1`由既有artifacts.branch_initialization读取真实run/state/budget快照及SHA，在完整来源边界只重建课程证据，保留学习状态和独立模型进度；生产adapter复用同一依赖登记、课程、保存恢复，不增加owner或worker。该记录仅支持零额度准备，require_allocated始终拒绝，不能替代终态结算与正式接续。

`full_motion_course_allocated_v2`沿同一边界接真实终态和新授权，只允许已终止旧任务、原消耗保留、旧余额退役及SHA绑定的唯一新分配。它允许完整881D/现有高度合同继续，不重复877→881或高度扩展；新目标仅重建课程证据，不重建Actor/Critic/双Adam/RNG。准备版仍拒绝训练。GPU由用户通知后走一次正式CLI提交，不增加后台监测、资源抢占、owner预处理hook或另一套launcher。

两者保持task=motion，由不同配置选择`CourseStrategy`中的`SplitCourse`、统计目标与独立候选比较域；同用生产adapter、环境工厂、受控PPO和公共保存/引用。分支初始化在LoadedSource边界显式消费公共选中模型契约，领域层只重建目标/窗口/确认，不重建Actor、Critic、Adam、std、RNG或已完成warmup，也不放宽同run恢复。

课程确认绑定实际方向/目标/高度/DR和执行合同，不能跨条件累计，不因无关revision丢失其他方向确认。Spin只生成有限且可表示的机体yaw端点；轮±80rad/s包络是独立动作合同。候选资格、任务成绩与独立认证分开，输出交给公共ModelIndex；领域模块不删除产物。

## 公共监督与推理消费者（2026-11-12）

`experiments/supervision.py`只声明本轮使用的类型和顺序约束；`supervision_flow.py`由现有distillation_job/worker执行有序流程。流程位置phase_cursor与领域课程revision分开。一个BC循环负责优化，公共Budget分别记录round、优化步和物理子步；已发生但无法安全恢复的消耗不回滚。

`artifacts/dataset.py`保存collection及物理episode身份、持久split和数据视图。label阶段组合累计collection与受信rehearsal，按sample_id去重。Teacher路由及各自动作合同在`learning/distillation/routing.py`，不能平均不同raw空间。Recovery physical Actor的forward即物理标签空间；BC、播放器与导出都使用它，不能再次cubic解码。

可选局部响应监督由`learning/distillation/sensitivity.py`实现纯数学：实际Teacher owner在真实观测处求方向导数，Student中心差分损失复用BC循环。`supervision_flow`负责绑定标签/方向/合同及IO，旧准入、完整episode分区和完整BC恢复保持；不新增仿真、Teacher路由、worker或部署控制器。

显式`motion_local_response_gravity_tangent_v2`复用同一模块及provenance，增加两个正交重力切向与Student球面回缩，保持观测重力长度、命令和模式位；v1冻结消费者不变。方向构造与损失属于learning，不把诊断或自适应编排放入数学模块。自动补教仍由现有iteration配置选择，不能根据最终反馈重新选模或调门槛。

`learning/inference.py`构造无Critic/Adam的显式Actor；Teacher、标签、播放器、sim2sim与部署导出复用。模型加载绑定同一打开文件的SHA/权重。推理对象的`mean()`负责将输入送往Actor设备并返回调用方设备，Teacher路由只依赖该接口并有界分块，不读取Actor内部结构。语义身份仅忽略有内容SHA的存储引用路径，不递归删除任意path键。RuntimePaths在读取边界映射，旧记录只读。

`simulation/collection.py`按实际环境行数分配、设备端有界缓存与分块落盘，要求真实owner/路由条件和实际子步。采样工厂与评估工厂分开。partial reset不拼接其他环境，fresh-reset不拼旧未完成episode。正常资源/停止边界仍由公共worker管理。

`simulation/scenes.py`显式提供平地高度、摩擦、合法初态；Recovery环境和MuJoCo播放器消费，未知/不支持场景拒绝。Motion／Spin非默认场景需领域factory支持，不宣称rough已实现。

`artifacts/deployment.py`临时目录构造、校验后原子发布；一致的既有包可恢复提交，身份冲突拒绝覆盖。sim2sim复用collection factory及create_player，以显式live协议顺序采集后调用同一recorded诊断；后端必须提供实际条件和信号，未实现即拒绝。共享C保留各ABI身份，电控仓库不写入。

监督跨目录导入使用现有handoff边界，保留BC Adam、RNG、数据/Teacher身份、轮数和原预算；目标阶段状态也必须是SHA核验依赖。活动run不得导入并行消费。云端依赖闭包只打包显式消费者和当前源码，不打包整个Conda或历史runs。

PPO 跨目录恢复须迁移并核验仍在候选池或已选中的模型。最后一次候选审阅中的 checkpoint 若已退役，可保留原路径和 SHA 作为历史记录；若提供了该路径的映射，仍须验证映射文件的 SHA。

## 故障保存边界与诊断编排

低高度补教复用`ActionLabels(kind="motion_support_teacher")`：原Teacher仍以自身推理/输出合同加载，`tasks/motion/support_teacher.py`只对其解码后的四腿物理目标施加显式、镜像、按命令高度分段线性的示范偏移。`support_shift`包含版本、0.20～0.40m节点、四腿rad偏移及研究证据SHA；不改变轮目标、输入或执行缓存，不能作为Student逆解合同。监督preflight在提交前构造标签codec并校验声明；Teacher SHA与偏移共同进入既有supervision语义身份，恢复时拒绝变化。

诊断协议的`teacher_support_shift`使用同一纯计算模块的NumPy版本，供明确干预的Teacher采集；Torch监督与NumPy采集有数值对照。Student训练/播放不带该示范偏移，使用自身Motion动作合同直接输出。新数据通过原dataset/supervision累计，保留真实physical_episode_keys与角色，Student补教只增加训练回合，不将开发/留出变为训练。BC轮数、完整状态、停止恢复仍由公共owner/worker管理。

`wheel-leg diagnose --config`识别显式`motion_support_probe_v1`协议，调用`simulation/motion_support_probe.py`，复用`playback.plan/create_player`和MotionPlayer的共享C/V4执行。逐case只注入实例级物理目标变换，保留原Actor、原始解码目标和实际采用目标，不改冻结合同。支持15～40秒case、总墙钟及输出边界；中心候选仅来自完整、稳态、双支撑的静止片段并校验平地对称目标。±0.30/±0.50仅表示旧raw的显式诊断干预，不代表正式新动作合同、蒸馏完成或能力认证；不接owner/PPO、不消费在线更新。

Motion新增显式`motion_multiheight020_support_center_050_80_v1`，腿±0.50rad、轮±80rad/s，沿用0.20～0.40m分段中心与1.5rad/100rad/s输入尺度。与旧015合同各自校验；共享C结构ABI不变，新增center_kind=5只接受0.50/80表中心，旧kind拒绝0.50。源码manifest另记扩展摘要，不修改冻结副本。`ActionLabels.motion_contract`经Teacher物理目标反解Student标签，越包络拒绝；BC候选及完整BC状态保存Student输出与时序，统一推理/播放器/部署直接消费。监督蒸馏、播放/导出沿既有入口。Isaac PPO通过`artifacts/motion_actor_admission.py`在来源边界核验新授权、旧结算、唯一分配、BC Actor/合同和课程；`actor_initialization`新建Critic/双Adam/RNG/课程，生产adapter登记依赖、使用真实050解码与扩展高度质量。来源bank绑定同一050合同，物理误差诊断按声明尺度换算；不改变固定来源KL归约或PPO采样分布。同run完整恢复保留原Actor准入身份、warmup与bank游标，不重复初始化；不得拿BC状态冒充完整PPO恢复。

有界诊断扩展至最多64case，可显式`terrain_map=true`并为case声明`spawn`，复用既有平地＋四H1地图及合法reset。轨迹保留实际前动作31D observation供离线监督，原始与采用目标分开；未知或未启用地图的地形拒绝。完整episode划分、Teacher标签与BC训练仍交给公共supervision/dataset/owner，诊断本身不训练。

低高度探查可通过case的`center_delta_start_height_m`声明按命令高度渐进施加的中心偏移；原始C目标和干预后采用目标分别记录，初始高站姿无偏移。它只扩展诊断实例参数，不进入训练/部署或覆盖正式中心。研究可在产物中另行声明受载筛选门槛，不能覆盖原严格中心候选标记，未达目标高度的数据不能标定为目标高度平衡。

driver只对优化、计费、任务后处理全部完成的边界补存。优化完成收据只证明应计费，不证明当前课程/执行现场可恢复；半完成rollout不得用旧update号发布新物理现场。保存失败保留上一有效引用，cleanup错误附注在primary异常上供worker结算。普通resume不放宽计数一致校验。

sim2sim不是训练课程或另一套worker：显式协议经CLI直接顺序拥有两个后端会话，不创建子进程。collection adapter复用make_environment和公共推理factory；MuJoCo adapter复用playback.create_player、同一控制循环与模型合同。实际条件/积分接触定义、原始信号及真实子步形成统一trace后调用已有diagnose。故障保留partial数据与原因；不更改评分口径，不做隐式独立能力评估。

`simulation/sim2sim.py`在dry-run复用Motion collection的纯准入检查及公共playback.plan，双后端`sim2sim_live_protocol_v1`仅支持单环境Motion Critic877/881采集和绑定平地的Motion播放；Recovery/Jump诊断适配缺失时明确拒绝，不影响普通采集/播放/推理及recorded诊断。独立`recovery_motion_handoff_v1`继续分派到既有同世界交接消费者及其显式协议。实际加载Actor在同一次采集与最终重放间传递，模型/协议/源码身份在执行前落盘，资产/求解器及原生信号语义由实际消费者读回。trace保留真实owner、有效区间、采用目标及已有请求/PD信号，Student计分时间与物理活动时间分列；非Student raw和缺失信号标UNKNOWN。部分结束不填满窗口，工程错误不变成任务失败；结果不承担领域阈值、跨坐标转换或能力认证。支持矩阵及策略步末采样限制见README的sim2sim说明。

`jump_relay_flat_sim2sim_v1` 经 `simulation/jump_relay_sim2sim.py` 复用公共 `playback.plan/create_player/run_loop`。该模块负责平地命令时序、限额、逐档计步和产物写入。播放器只在真正支持时于 plan 声明 `relay_diagnostic_readback=jump_relay_flat_readback_v1`，提供已加载 Motion SHA、实际场景合同与碰撞读回、`scene.actual_ticks` 和 `trace()`。轨迹以 reset 初帧和实际 1 ms 区间结束帧记录状态、接触和 owner；每个策略的 `policy_tick/observation/mean` 独立保存 31D 或 115D 推理，tick 指采用该次推理的第一个区间起点。执行目标、motor、NET 和等效弹簧差量为独立信号。回合故障保留实际步数及部分证据；任务评分由来源对应的 Jump 合同负责，不复制训练阈值、不引入另一套播放或训练循环。

公共 RelayPlayer 按显式协议启用 `relay_diagnostic.RelayTrace`；普通播放继续用原采集路径。MuJoCo 的 `MujocoWorld` 从同源几何和同一次 `mj_step` 读取轮/导轮与外部触地、闭链、弹簧和膝止挡；接触力是上一 1 ms 求解区间的读回，位姿是该步结束态。平地对照配置属于 MuJoCo，Isaac 继续原生 Plane TGS128/8。物理门触发记 `PHYSICAL_FAULT`；墙钟截断保留部分轨迹，不将其记为任务失败。

`play --relay-capture-protocol` 从单速度平地协议选择一个引擎，复用 `FlatControls` 与同一个播放器执行有界重放。录制显式打开 `RelayTrace` 的逐物理步位姿，连同故障帧一起供离线 `record --trace` 使用；普通播放的位姿采样方式不变。把重放的整车几何用于正式成绩时，先对照原采集的状态、接触、控制与实际步数。

`RelayPlayer` 从执行器读出当前 owner，从同一接力状态读出历史齐备、接管倒计时和回切插值。网页线程只持有输入和读回快照，由播放线程发布触发门；按钮和键盘边沿经同一请求通道进入策略周期。暂停、接管和回切的请求不延后执行，物理积分、目标运输和接触诊断仍走原链。

RM 手动选模通过 `relay_manual_models` 绑定 Stair pin、Motion 导出来源与 Recovery checkpoint。核对来源机械资产、V4、观测、动作和名义时序后，Stair／Recovery 将同一 22D 本体帧与各自 9D 任务字段组成输入，输出物理目标直接进入 `RelayDrive`。Stair Actor 读取 0.25 m；C op5 使用 0.34 m 校验 Motion 元数据，PD 只读实际采用目标与关节反馈。同一 `RelayPlayer` 以已采用包的来源 tick 更新模型标志。选模不重建世界或运输队列；平地接力和两级 Stair 仍用各自入口。

## 公共性能观测接口

复用`learning/ppo/performance.py::Measurement`。driver在adapter.build前注入同一`context.measurement`和`adapter.measurement`，GenericPPO再传给ControlledPPO与环境的`set_measurement`。需覆盖构造/reset的后端可声明`Backend.make_measured_env(job, measurement)`，原单参数factory仍有效。计时不参与预算、模型状态、RNG或课程决策。

`section(name, parent=None, synchronize=None)`记录inclusive墙钟；嵌套默认不CUDA同步，hotpath显式False。`count(name, amount=1, reason=None)`累计已知主机计数；`reset()`只在update边界清空窗口，启动摘要另存。域内记录reset行数/full/partial、材质与mass/COM/inertia调用、整池/使用行数、已知传输字节、重建原因、编译和缓存失效；不得为计数新增设备同步。环境重建保持先关闭旧环境，再构造/读回，不能以缓存请求值代替实际后端核验。

## 公共播放器网页与H1碰撞地图

手动 Stair 从 `play --stair-pin` 经 `playback.plan/create_player` 加载两份已验证的 Actor，复用 `MotionPlayer/PlaybackExecution/run_loop`。实体两级碰撞在 `stair_scene` 中装入原 vM1，使用已积分状态的几何和刚解算的 1 ms 接触力。任务层 `tasks.stair.manual_playback` 用接触和飞手输入判定换主，不把接触、台阶距离或内部阶段写入 Actor 观测。V4 目标环携带包身份，接管和网页、GUI 的模型标志都按实际采用更新。自动回切待采用包在承重门失效时丢弃；飞手直切绕过自动门和插值，用路由代次淘汰旧模式未采用的包，保留实际目标和物理状态。网页复用原输入归属；交回增加杆量代次，拒绝在途旧命令。明确指定的事件和 50 Hz 实时样本经 `artifacts.playback_telemetry` 保存，训练与原诊断均不用该入口。

`cli play`通过`playback.plan`读取原run及可选只读RuntimePaths视图，核对模型/资产/动作合同；
`create_player`复用`learning.inference.from_source`，`run_loop`仍是唯一GUI/headless物理循环。
`cli record`通过`simulation.playback_recording`编排录像。既有轨迹直接走`artifacts.pose_recording`的位姿/资产身份检查、`simulation.usd_pose_video`的CPU绘制及`artifacts.video`的MP4编码，不接播放器或推进引擎。固定Isaac Jump checkpoint 时，`jump_video_capture`在绑定的发布源码内复用原Isaac环境的`step`，用现有`Measurement`注入物理采样，保留reset前真终态；完成采集后由同一离线链编码。Motion／Stair仍从各自原播放/采集链提供位姿，均不经训练owner或PPO。
`playback_panel`仅适配既有`students.motion_panel`的锁/HTTP handler到Controls，网页拥有命令、GUI键盘不竞争；
`playback_panel.html`只展示此适配器实际提供的信号。网页会话强制不保存，普通批量播放可显式`--no-save`。
`playback_terrain`属于场景/后端适配，加载SHA绑定的实际USD碰撞网格与匹配高度数组，构造单一有限MuJoCo高度场，
碰撞射线是反馈高度唯一来源；不将旧NPZ vertices副本或平面当作rough。
选择出生区域显式reset，平地与四块H1仍在同一model；不另建场景切换循环。
4.8 N·m为Motion/Recovery播放器的明确轮限矩边界；求解器profile复用已有实现并显式展示非等价范围。

`downhill10` 由 `motion_downhill_playback` 装入 Motion 来源的场景合同，仍使用同一个 `MotionPlayer`。
`motion_downhill_geometry` 提供 Isaac 和 MuJoCo 共用的三角几何；MuJoCo 用固定 flex 取代原平面，显示网格取自相同三角面，反馈高度查询实际碰撞。
场景沿用 vM1 机器人与求解器配置，并核对来源 V4 的 SHA。只执行指定的 Motion Actor，不启用训练 Teacher 或下阶评分。

网页监听由同一播放器`--panel-host/--panel-port`显式配置，默认loopback；无需新增代理或控制循环。
本机路径映射留数据根，不提交机器运行配置；源码示例只指向已核验的数据材料。

网页展示与键盘适配位于`simulation/playback_panel.html/.js`，由现有`start()`内联加载为同一页面；
JS作为package data打包。键盘、数值和按钮经同一个串行队列接既有HTTP owner；方向更新可合并，相对高度与暂停边沿逐条处理。清杆、切模和重生会递增命令版本，作废旧输入。
仅键盘和页面方向按钮发送 `keyboard_drive` 目标，`WebControls` 按仿真 tick 在策略输入前做双轴线性斜坡。指令清杆时废弃斜坡；数值和控杆保持直接写入。物理、策略、V4 及 sim2sim 的时序不受影响。


Motion少量高度配方`configs/jobs/motion_height_small_dose_prepared.json`复用SplitCourse v3的targets/focus_weights与既有height-first时序，不新增课程版本、执行器或训练入口。10%高度、28%转弯、7%rough、55%基础；职责和语义见能力矩阵末节。`artifacts.branch_initialization.CONTINUED_COURSE`在现有完整来源/分配校验中支持真实终态后的剩余额度接续，复用生产adapter依赖登记和公共预算；不更改同run恢复合同，不热改活动冻结源码。

独立 Motion 接回配方仍用 SplitCourse 和完整 881D 恢复。`tasks/motion/relay_receive.py`消费真实轮载、姿态和位移，拥有接重／抬升／加速的奖励与窗口定义；Isaac 工厂在 V4 reset 前使用 SHA 绑定的闭链姿态库。分拆时 `artifacts/motion_relay_transfer.py` 读取共享末段终态和两侧记录，只把 Motion 剩额绑定到一个独立 run；学习状态从单独登记的同合同 Motion 检查点读取。共享旧记录保持原样，标准 resume 检查已结算的分拆记录。正常训练候选和固定权重接回证据分别登记。

统一水平与抗跌落 `Motion050 v3`（`motion040_relay_brake_drop_level_branch_v3`／`motion_flat_relay_brake_drop_level_v3`）复用同一 SplitCourse、V4 生产 adapter、881D Critic 和完整恢复边界，不改 31D 输入或 050/80 动作合同。`tasks/motion/unified_level.py`、`unified_progress.py` 与 `unified_reward.py` 定义五条平地重点轴（`relay_brake025`、`relay_brake_rise_launch`、`drop_catch`、`level_turn`、`straight_micro_yaw`）、零横滚参考、350 ms 跌落缓冲窗及因果统计；`simulation/isaac/motion_unified_{assets,poses,runtime}.py` 绑定离线闭链 `receive/drop` 姿态库、1 kHz 主轮触地与非轮体接触采样、可选 `TGS128` 求解器读回及零 PPO 25–35 cm 物理过门证据校验（`require_physical_evidence`）。`experiments/owner.py` 允许显式 `assets.model_index`，使机械盘新 run 继续复用本机唯一 `models.json`。

### 只读看板扩展

`cli.dashboard → integrations.dashboard → artifacts.dashboard.Catalog`。HTTP服务仅绑定loopback，固定路由和opaque证据ID，不暴露文件目录、命令执行或训练控制。标准库读取不导入训练或物理依赖。领域通过纯计算展示适配器消费既有诊断，不重新评分；首个适配为 `tasks.motion.dashboard.training_windows`。新增领域提供目标说明、条件身份和已有判定；未提供的列保持UNKNOWN。不得从key猜测DR/地形或由部分指标推导已掌握。训练、固定模型和实机证据不得混排；后台采集/独立评估不属于看板。

看板远端源由 `integrations.remote_dashboard.RemoteSource` 管理一次显式OpenSSH读取，固定 `remote_probe.collect` 只读探针由远端系统Python执行，不是训练入口或远端agent。传输校验后在私有临时目录形成派生视图，继续经 `artifacts.dashboard.Catalog` 和领域适配解析；原远端文件不改。连接身份由运行参数提供，密码仅后端内存，known_hosts加显式指纹双校验。HTTP只允许显式刷新与连接元数据修改，不提供shell/任意文件接口；无watcher、自动重连或训练控制。

训练发现复用既有run与startup_handshake作为唯一登记事实，不新增registry：CLI提交结果附带看板产物根和身份记录提示。远端probe仅发现授权runs根的直接子目录（或单个run），汇总后仍交给同一Catalog/领域适配；资源单次读取、总传输有界。显示或采集失败不重提训练、不改预算。

## 存储边界

`artifacts/runtime_paths.py::resolve_runs_root`在写入边界解析显式runs-root或WHEEL_LEG_DATA_ROOT，不在模块导入时绑定源码目录。owner创建run并记录同一根目录的models.json，PPO与监督均复用；resume遵循原run记录。export默认使用数据根，不回写源码run。显式导出/诊断/导入目标由调用者选择已确认数据盘，测试可用/tmp。

`integrations/cloud_bundle.py::adopt_local_dependencies`接收明确保留集合，逐文件核验来源/目标、拒绝冲突，复用已有内容；只对显式不可变文件硬链接，可变文件复制。ModelIndex保护先于派生映射发布，故障重试重新核SHA；该接口不扫描历史、不删除原件。回执不是第二套资产保护索引，删除仍以唯一ModelIndex及实际消费者为准。RuntimePaths读取派生映射，原配置/spec和模型不改写。

### 固定Motion复刻诊断

后续Motion蒸馏固定使用`motion_vm1_mujoco_v1`。`simulation.motion_vm1_plant`只构造vM1原MJCF机械模型并恢复已核验的历史运行时覆盖；仍由公共`MotionPlayer.step`/`PlaybackExecution`执行唯一物理循环、共享C编码解码/PD、完整V4和运输时序。轮电机保留原传动比，ctrl/forcerange按gear换算，不能把关节Nm直接当电机ctrl。原几何、惯量、关节身份和网格有SHA，不从网络维度猜兼容。

参考必须同时绑定原MJCF（SHA `663e121ef9aed4bfab09ff0d3d98321b7ce77d80b63584235e4da691bd3aebf3`）、全部网格、原来源实现和实际编译读回。原XML为implicitfast/Newton、2mm margin；历史`build_model`随后运行`apply_current_plant`及`closure_contact_tight_v1`，所以最终闭链solref=.002/1、solimp=.9999/.9999/.001/.5/2，轮地solref=.002/1、solimp=.999/.9999/.0001/.5/2，300/100迭代、容差1e-12/1e-8；滑动摩擦.5，扭转/滚动摩擦0。不能只读取原XML的.008柔顺值就称vM1实际配置。当前腿40/轮4.8Nm是既定部署合同，历史轮2.44695Nm另列，不静默复原或提高限矩。

新正式协议`motion_replication_probe_v2`强制显式`plant.motion_vm1_contract={path,sha256}`，输出实际model、gear、solver与时序身份。Teacher与Student同一配置，31D输入/previous语义、各自输出decoder及050原u2200中心不受物理参考选择影响。验收目标是保留MuJoCo中Teacher合格能力，无需超越Teacher；双轮各>2N的1kHz承重比例严格>0.60，跟踪、扰后恢复、HF和漂移逐项报告。Isaac和实机证据分别记录，不以该参考宣称跨引擎或硬件等价。

`iterative_supervision`的可选`continuation`仍由原owner/worker驱动。任务域的资格/评分继续在`tasks.motion`；该编排层负责绑定旧开发证据、保存选中Actor与训练候选、完整矩阵比较及停滞后的显式补教配置。公共`supervision_flow`把源引用中的train episode质量写成有provenance的行采样质量；唯一BC数学循环仅对固定train划分加权抽样，验证与holdout保持独立。原完整BC恢复、诊断计费和停止边界复用，不创建第二个trainer、索引或进程管理器。物理/评分消费者SHA变化时拒绝复用旧Teacher结果，最终反馈不得转入续教。

### 独立Stair装配

Stair由任务注册表声明`stair/ppo/isaac`及独立动作版本。`dispatch`选择`simulation.isaac.stair_backend`，通过`Backend.stage_adapter_factory`将任务读回交给公共`GenericPPOAdapter`和`driver`，沿用唯一CLI、owner/worker、预算、完整保存与ModelIndex。共享V4环境接收实例级任务绑定，复用物理、PD、延迟与1ms轮阶接触，独立使用Stair评分。`stair_skill`在同一个物理世界从冻结Motion切到独立Stair，只有接管后的动作进入Stair Actor/Critic优化。各阶段统计只消费正常结束回合；训练模式暂不提供独立评估、播放或部署入口。合同见[Motion执行口径](docs/MOTION_EXECUTION_ALIGNMENT.md#独立stair接触后交接与站稳)。

Stair与Recovery的合并补教复用`wheel-leg distill`、原owner/worker、`supervision_flow`和物理目标BC。`tasks.stair.autonomous_supervision`定义49D因果本体观测和两个仅用于训练的Teacher输入视图；`learning.distillation.stair_autonomous`从冻结Stair入阶动作初始化同一个Actor，在Recovery三次解码坐标中学习一条连续修正。已落盘的闭环回合按整回合划分，Student自己的失败轨迹可追加到train，接触证据只用于标签准入和评分。该入口不开PPO或发布实机控制器。历史`bridge_supervision`的26D恢复请求协议只用于解释旧权重。

新 Stair 的`stair_new_continuous_physical_v1`通过同一任务注册表装配公共受控PPO。`TrainingEnvironment`在每个实际策略步组装49D本体历史，`StairSkill`只在真实撞阶后交接一次并保护实际物理目标。`learning.ppo.stair_continuous`从固定闭环通过的BC Actor初始化连续均值和可学习过渡；`tasks.stair.continuous_support`在1ms物理时钟结算过棱、主轮承重、起身和水平度。初始化身份与旧PPO余额分别验证；后续以新run的完整checkpoint恢复。

Stair 31D 电控蒸馏复用现有监督阶段和完整 BC 保存。固定权重 Isaac 重放通过 `diagnose` 和 owner 的有界诊断子进程引用原不可变物理源码，采集只读观测和首个终态。Stair 适配器向公共标签和 BC 提供分区与物理证据，闭环选优及冻结后留出使用同一重放协议。仅此来源允许从公共 `export` 生成 Stair 物理目标包；其他 Stair 的训练与导出限制保留。MuJoCo 交接工程验证用原播放器注入外部所有权选择，复用 V4、共享 C 和真实碰撞采样。

`stair_atomic_physical025_v1`复用同一 `StairSkill` 与受控PPO。任务层沿用MCU 31D布局，单个 `StairAtomicActor` 根据本体和固定台面指令输出物理目标，不使用历史帧或阶段状态。台面真实支撑只用于课程、统计与奖励，Motion撞阶交接是唯一外部控制权变化。Actor-only初始化可复用公共监督流程的SHA绑定预计算物理标签，形成一份独立权重；完整PPO恢复仍由原owner链校验。`tasks.stair.motion_receive` 在原物理采样内分别计算训练承重和严格接回；v9 用已有机身系读数评估接重后的对称和末态 EMA。`StairSkill` 用现有 V4 包来源核对首次采用。窗口直方图和启动学习检查随课程保存，适配器用 driver 的更新边界结算提前结束。固定权重的有界对照可以注入同一个环境，不创建训练生命周期、不消费额度。

2A 因果 Teacher 使用独立的 `stair_phase2a_physical022_v1`，从零初始化。任务层 `phase2*` 定义 47D／84D、双曲柄目标包络、奖励和上阶保稳窗；`StairPhase2Skill` 复用 V4 实际采用与 1 ms 接触采样，按传感源时间授权本次已撞棱边。首次原始实载 50 ms 加后缘门只锁存，继续数完 350–450 ms；结算是训练成功，不是 Motion 交回。策略复用公共受控 PPO 的可选 KL 回退，仍由 `StairAdapter`、owner 和 ModelIndex 保存与恢复。准备配方 `configs/jobs/stair_phase2a_teacher_prepared.json` 只能走零更新 dry-run；独立物理和低姿接回尚需验收。见 [Stair 二阶段矩阵](docs/STAIR_PHASE2_CAPABILITY_MATRIX.md)。

`stair020_phase2a_productive_lift_v2` 按已实测收腿和前翻幅度给提轮分，增加接近棱边时的向前落轮分。非主轮负担按支撑占比和线性冲击项计费，伸腿代价要求目标和实腿共同伸长；前冲代价在首次 50 ms 实载进展中逐步达到全额。随机初始化只按实测候选设置输出偏置，不加载旧权重、也不增加运行时控制器。动作、观测、保护和回报顺序门保持原合同；准备配方为 `configs/jobs/stair_phase2a_productive_lift_prepared.json`，写入新 run 前由 `stair_phase2_admission` 绑定原正常结算的账本和精确余额。

2A 同配方完整接续可显式使用 `stair_phase2a_advisory_reviews_v1`，承接已停存的修订版 u3 与原账本余额。Actor、Critic、Adam、RNG、课程和重置计数完整载入；新 run 计费与模型累计步分列。工程回报和阶段复核仅记录，课程晋级标准与物理保护不变。正式 `train --wait-first-update` 与 `resume --wait-first-update` 使用同一有界的 owner 握手等待实际更新。

`stair020_phase2a_support_priority_v3` 固定越棱后三项前冲代价的比例，将高额奖励留给双主轮实载和段尾站稳，并连续惩罚非主轮托重与断载。它沿用 2A 的观测、动作、课程和 350–450 ms 保稳窗。准备配方 `configs/jobs/stair_phase2a_support_priority_prepared.json` 为零额度；新授权由 `stair_phase2_admission` 绑定单个 run 与冻结的物理轨迹回报重算收据。从零初始化，工程试跑后在同一账本完整恢复，窗口复核只记录。

短踏面合同由 `tasks.stair.firmware_relay` 声明几何档位、计分和外部抬升放行，复用 `tasks.stair.course.Course` 的结束回合窗口。`simulation.stair_firmware` 按固定提交取固件 C 及适配源生成主机和设备构建；每环境隔离 C 控制、IMU/轮速估算及因果包状态，接口不接受接触力、世界速度或台阶距离。正式 `FirmwareStairSkill` 将 CUDA C 实际采用的动作接到原 V4 动力学。`learning.ppo.paired.PairedRollout` 将同一次物理步送入两套既有受控 PPO，按动作包采用记录保留各自样本。原 `driver` 按真实完成的 learner 记录预算；两套完整状态写进同一 checkpoint。地形晋级只在同步保存后重建原应用的场景。见[单世界 Motion 与 Stair 双策略训练](docs/MOTION_EXECUTION_ALIGNMENT.md#单世界-motion-与-stair-双策略训练)。

`simulation.stair_cuda_control` 提供同一 C ABI 的设备张量视图；`simulation.isaac.stair_relay_feedback` 将现有 V4 编码器、理想安装位置 IMU 和电机报告代理转换为该 ABI。`FirmwareStairProbe` 只用于最多四环境的零 PPO 工程验证，仍经原环境和物理时钟。独立 Motion 的抬升和起步档位沿 `SplitCourse`、`maneuver_program`、原 Motion 装配和普通 PPO 窗口消费，不建立第二个生命周期。两条任务使用同一指令斜坡定义，Motion 的独立平地课程没有 Stair 接管。

### Motion连续下台阶

`motion050_runout_downhill_matrix_branch_v7` 复用 `SplitCourse`、同一个 Motion050 Actor 和受控 PPO。`simulation.isaac.motion_downhill_scene` 按行装配单体水密台阶网格、原平面与H1表面；闭链复位、V4和目标队列沿用原链路。`motion_downhill_contacts` 按1 ms读取实际 PhysX 接触，`tasks.motion.downhill` 区分中间踏面诊断和底部跑出平台的真实双轮承重。Actor不读地形真值。`tasks.motion.dynamic_response` 复用实际命令时钟，单列动态速度各阶段的跟踪误差、响应时间和超调；课程继续消费正常PPO回合。v7覆盖文件为 `configs/jobs/motion050_runout_downhill_v7_overrides.json`，旧配方保留原合同。v6到v7仅从原run终态完整checkpoint接续学习状态，绑定实际剩额；新版零PPO物理收据使用同一来源run的固定权重，单独验证碰撞和求解。指标见[Motion能力矩阵](docs/MOTION_CAPABILITY_MATRIX.md#m10连续下台阶)。

`motion050_full_matrix_branch_v8` 在相同适配器上增加 `tasks.motion.complete_matrix` 的配额、定高变体与双向自转晋级。`simulation.isaac.motion_matrix_scene` 构建坡面和小坎网格并查询同源三角形；`motion_matrix_runtime` 使用本车道真实接触、V4 机体外力与原来的执行时钟，供 PPO 评分和保护使用。`wheel-leg train` 仍经统一 owner、不可变源码发布和原有 `full_motion_course_allocated_v2` 新授权协议；先结算旧 Motion 消耗和退役余额，再分配新额度。详情见[全面版接线](docs/MOTION_CAPABILITY_MATRIX.md#全面版-v8-的接线范围)。

### 历史Motion单Actor台阶

单阶开发协议`motion_stair_probe_v1/v2`复用上述CLI与唯一MotionPlayer物理循环。`simulation.stair_scene`核验SHA绑定的水平实体盒、构造MuJoCo场景叠加和读取真实几何/接触；`tasks.motion.stair_curriculum`保留开发诊断的冻结评分，真值不进入31D Actor。v2聚焦0.40m、实际2m/s接近单级20cm，旧v1保留低速语义。MuJoCo场景身份为`motion_vm1_stair020_overlay_v1`，不与历史平地参考或PhysX混同。

Isaac合格接近 v2 沿用原Motion适配器与全状态接续：`stair_learning`输出合格触阶、几何推进、终止奖励，`stair_runtime`在原物理时钟汇总并和既有安全终止合并，再进入公共PPO；`stair_course`消费按原协议落盘的结束回合。显式接续记录绑定旧新奖励身份，只允许台阶奖励块和顶层版本变化。该切换不迁移旧课程统计或修改原运行记录，操作说明见[Motion执行口径](docs/MOTION_EXECUTION_ALIGNMENT.md#合格接近与分段过棱v2)。

固定20cm v3 在相同链路增加`simulation.isaac.stair_contacts`：按环境读取台阶接触对，以接触点和法线在GPU归约立面力、导轮/底盘承重及双主轮台面承重。`stair_course`按支撑转换阶段推进，`stair_learning`消费归约信号；阶段通过与完整单阶通过分开记录。接触真值不进入Actor，旧高度梯度继续按原合同恢复。

全程跟速v5仍使用同一链路。`stair_runtime`在真实触阶前保留普通Motion奖励，触阶后复用速度函数按实际世界前向速度和承重阶段计分。`stair_learning`提供250ms再巡航和完整1秒门，`stair_course`用同命令平地巡航保护前进能力；新增指标随原结束回合窗口输出。配置和阶段定义见[Motion执行口径](docs/MOTION_EXECUTION_ALIGNMENT.md#全程跟速与台面再加速v5)。

接触收腿v6由`stair_runtime`在原物理时钟读取实际轮心、髋锚点与接触对，`stair_learning.ContactTuckProgress`维护触阶前几何基线并计分，`stair_course`只在真实收腿、后摆和前部承重同时达标后推进第一档。几何与接触不写入控制链，统计沿原训练窗口。见[接触收腿配方](docs/MOTION_EXECUTION_ALIGNMENT.md#触阶收腿后摆与换回承重v6)。

Isaac在线配方`motion040_stair020_cloud10000_prepared.json`经原`train → owner/worker → MotionProductionAdapter → environment/fullchain`装配。`tasks.motion.stair_course`扩展原SplitCourse的正常PPO确认与复习，`stair_learning`只做Torch物理状态到奖励/结束信号的纯计算，`stair_candidates`给原训练候选增加完整20cm门。`simulation.isaac.stair_scene`构造逐环境竖直盒与有限下层地面、真实高度查询和合法reset；`stair_runtime`接唯一1ms物理循环、命令时序、奖励与结束回合统计，不接管动作。31D Actor/881D Critic、解码和完整V4链保持原合同；GPU驻留累积、低频CPU摘要和同run串行smoke/恢复均复用现有机制，无新增训练器、worker或例行独立PPO评估。参数及验证边界见[Motion执行口径](docs/MOTION_EXECUTION_ALIGNMENT.md#同一actor的isaac台阶ppo)。

050完整课程准备通过`tasks.motion.spec`的full来源声明，再由既有`artifacts.branch_initialization.validate_source`严格核验原Actor/Critic/双Adam/std/RNG、物理合同、课程SHA和实际预算；Actor-only仍须原wide准入。准备配置不能直接分配更新，也不能将未保存消耗退还。

`artifacts.branch_initialization.ALLOCATED_STAIR_COURSE`只在上述完整来源边界接受显式新授权及奖励SHA接续，不放宽其余合同。`integrations.cloud_bundle.inventory`用RuntimePaths解析嵌套依赖并拒绝冲突映射；课程记录不依赖旧selection schema。已结算source_run/state/budget保留原SHA证据，不递归复活已清理的历史模型；当前完整来源、Teacher、bank、输出合同等真实执行引用仍须逐文件SHA闭合。原记录不改写，原有活跃run依赖规则不变。

v1诊断与USD生成模型保留供既有冻结消费者和明确标注的诊断对照；`motion_vm1_contact_20261109_v1`是曾仅复制原XML局部参数的探索配置，未复现完整vM1调用链，不能用于后续正式蒸馏。新配方不得继续选它。数据、模型和全部原始证据仍进统一数据根及同一ModelIndex，无第二套索引。

提速复用同一BC循环的显式runtime.device：CPU MuJoCo按独立物理回合并行；大Teacher批量标注与BC可在已核验的本机CUDA设备上运行。保存额外包含CUDA RNG和optimization_device，同run恢复禁止偷偷换设备，Adam/RNG/rounds仍由原owner/worker结算。单回合策略推理可留CPU，避免小batch设备往返；基准报告实测吞吐。portable测试保持CPU且不调用CUDA或物理积分。

多Teacher标签不能依赖Student看不到的整回合未来场景。`TeacherConfig.observation_domain`显式`motion_observable_teacher_domain_v1`→`tasks.motion.teacher_domain`，只从当前31D的命令、gyro/gravity、真实dq判定互斥角色：0.34m零命令且安静才用C0；其余0.34m直行≤1m/s用vM1；其他已准入的高度/高速/转弯命令用u2200。具体阈值由新配方冻结。推扰后的瞬时速度/dq不能把零命令误切为高速Teacher。相同31D输入必须选同一个完整六通道Teacher，不传未来case标签，不按关节拼动作，不在部署增加路由。原静态conditions保留供语义确实不同的既有消费者；当前多Teacher配方不再以隐藏episode身份路由。

`cli diagnose`显式`motion_replication_probe_v1`→`simulation.motion_replication_probe`→公共`playback.plan`/`learning.inference`/`MotionPlayer.step`。与旧承重中心探查不同，此协议保留每个Actor自身decoder、不做raw重标或中心干预；共同物理执行条件绑定，允许命令时间序列、显式root速度增量、单位四腿模态外扰。外扰在公共step中与NET分路相加，力矩上限不变。逐1ms真实接触力、q/dq、命令/previous/目标/PD/motor/NET/外扰进入数据根，`tasks.motion.replication_metrics`只算离线窗口/带通/恢复指标。诊断没有训练生命周期；状态及完整episode身份交给现有dataset/supervision，多Teacher与BC继续由原owner/worker管理。不同于sim2sim双后端对照，不构造第二套物理积分器或模型索引。

DAgger来源引用可显式携带`observation_envelope`（`teacher_observation_box_v1`、完整输入的有限lower/upper）。`artifacts.dataset.read_source`在采样前合并原transition_valid和范围准入；`supervision_flow`把准入mask传给既有`routing.label`。不合格行保留样本/回合身份，owner=-1、标签NaN，不查询Teacher、不做物理逆变换、不训练。观测box是已声明的保守适用域，不能当作Teacher在所有box内状态成功的证明；来源轨迹与固定余量由配方/证据绑定。该机制不增加Student输入、部署路由或控制器。

监督新增可选`loss=motion_physical_huber`，仍由同一BC循环优化/开发比较；mean差乘Student自身腿/轮包络后按显式rad/rad/s标尺归一化，不重复解码。默认MSE配方不变。公共dataset引用可声明有时间列与eligible列的互不重叠窗口配额，按每个物理episode取原样本、保留角色/原sample_id；静态condition_values仅为有来源的场景标签，不能覆盖实测condition列。采样和损失进入原监督身份，不新建训练或数据生命周期。

## 自动迭代蒸馏

`supervision.iteration=motion_iterative_distillation_v1` 由 `wheel-leg distill` 接入现有owner/worker与 `distillation_job`。`experiments/iterative_supervision.py` 仅组织跨块采集、原 `supervision_flow`、配对开发选优、停滞停止及冻结最终；不实现另一套BC或生命周期。每块fresh Adam与同块完整恢复明确分开，累计global rounds写原Budget，null蒸馏额度只用于显式迭代作业。

有界MuJoCo并行池只在 `experiments/owner.py` 创建，由同一worker持有；通过future完成事件推进，无run状态watcher。`diagnostic_batch.py` 保存诊断attempt、部分结果及绝对物理计数回执，Budget原锁内幂等结算，停止恢复不重跑完整回合。硬杀计数不确定时拒绝静默重算。

配对判定在纯计算 `tasks/motion/replication_selection.py`，同时核对初态/实际执行读回、核心任务不丢、固定核心优先rank及严格>60%评分窗/整回合承重；最终集只在候选冻结后消费。最终结果写公共evaluation索引、report及唯一ModelIndex，不新增registry。

导出沿 `artifacts.deployment.export_package`；`artifacts/c_weights.py` 仅序列化明确256网络并生成C模板副本，`simulation/deployment_golden.py` 复用共享C和任务decoder做真实状态PT/ONNX/C/PD/配置头数值核对。正式模块不依赖日期脚本或电控工具脚本，源模板及电控代码不改。新工具脚本为0。用户入口和能力边界见[自动蒸馏工作流](docs/MOTION_DISTILLATION_WORKFLOW.md)。

`playback.resolve_model_run`为播放入口的来源解析边界：祖先run或部署manifest来源，复用既有SHA与模型加载器。
Motion、Recovery、Jump均在任务分流前绑定checkpoint SHA并校验部署manifest；`create_player`加载时复核同一身份，拒绝计划后被替换的模型。
不创建新registry/播放器，不反序列化模型做dry-run。部署载荷缺少的顶层标签只在内存视图中由已核验manifest提供，推理/执行合同仍严格比对。

`assets.value_files`可将具名JSON值写成 `{name: {path, sha256}}`，由 `experiments.config.load_job_config` 经 `artifacts.runtime_paths.asset_values` 在配置边界验SHA、读取一次并展开为具名asset；拒绝覆盖inline值和不完整引用。SHA引用路径相对所属配置／JSON解析，再应用显式RuntimePaths；普通字符串与USD prim路径不充当文件引用。已解析值及原path/SHA同时进入run记录和原有依赖闭包；worker／resume用 `job_from_record` 还原冻结值，不重读后来被修改的JSON。此接口不递归执行include、创建registry或改写原文档。

## Jump执行、物理与学习边界

定时接力合同由 registry 分派至 `jump_relay_backend`，再经公共 driver 和 GenericPPOAdapter 装配。`tasks.jump.relay` 定义绝对动作目标、接稳后结算的奖励、课程与 33D/580D 布局。Isaac 后端复用 Jump 的 PhysX 场景、硬止挡、CUDA 候选 C 和 V4；两次交接从采用目标插值 30 ms，不重置传感、目标或力矩历史。Actor 与定时路由均无接触输入。训练从实际关节及重力姿态读回算双腿对称与水平质量，其因果峰值只进 Critic。冻结 Motion 接稳步不进存储；其结果进入末个 Jump 策略步。适配器把每次正常 PPO 的结果和课程交给公共 MetricsWriter，JSONL 保留结构，TensorBoard 提取标量。仅支持该合同的 Isaac 训练。旧接力和原地 Jump 按各自冻结合同运行。

可选的 Jump 收腿配方起点复用由 `IsaacRelay` 调度：同一环境池复用最后一个 Motion 控制帧前的运动学状态及 V4 环形队列，`IsaacScene` 通过原 reset 写入边界复位，随后推进一个 10 ms Motion 帧再交棒。物理 tick 保持累计；V4 恢复缓存帧的逻辑时钟。缓存与 DR 同期、仅存在进程 GPU 内；课程只消费完整新逼近回合，学习状态保存仍只记录课程和 RNG，不宣称恢复 PhysX 接触流形。

Jump 接力训练在现有 10 ms 非有限值保护触发时，将第一个观测到的异常字段、环境行、物理与控制时钟写入该 attempt 的 `runtime_fault_detail.json`。正常执行只暂留本区间的设备读回引用，不新增主机同步。先出现的异常字段有助于定位来源，不等于已确认根因。

Jump 接力 v9.1 经原 relay adapter 使用完整 learner 初始化：加载前绑定已结算 v9 的保存点和剩余额度，由通用 PPO 层恢复网络、Adam 与 RNG，环境只重置新配方的 C 档统计及物理帧。新 run 的计费从零开始，完成的 warmup 不重做；后续同 run 恢复保留新课程窗口。训练中的接触和横向状态不进入 Actor 或接力路由。

热接力用上一回合的真实 Motion 接稳结果划分保留与复位行。接稳行的 PhysX 和 V4 历史连续推进；仅需复位的行以同批实测 Motion 帧初始化，并按全池设备时钟重定位其传输和传感队列。物理积分和两项硬门每毫秒都执行；批量力矩保留原通道顺序，Motion 段省略只在 Jump 奖励及策略边界使用的几何列。

正式链为 `wheel-leg` → `dispatch.execution_service()`／任务registry → 原owner/worker → `simulation.driver` → `JumpAdapter` → `jump_backend.make_env`。动作合同显式选择MuJoCo CPU或Isaac；Isaac策略factory只包装共享raw37 PPO数学，不新增训练循环。独立常规evaluate不开放，课程和三类候选只消费正常PPO结束回合。播放复用公共player和同一C、动作解码、V4及任务边界；Isaac训练通过不授予MuJoCo或实机能力。

`jump_isaac_scene`拥有场景及物理读回，当前配方选择原Cylinder＋native Plane，不改源USD。net法向力只在无self/cross-env碰撞、无其他props的显式场景中作为地面接触，不做filtered matrix失败后的fallback。原薄盒、authored凸包与新的`wheel_convex30_cooked_v1`各自绑定独立物理身份；后者通过`jump_collision_readback`读取实际顶点/面/变换，不能将authored误差界或GPU dynamics标签当成窄相设备证明。旧凸包合同语义不变，cooked校验不进入native Plane默认。

`jump_isaac`在每个实际1ms子步检查轮穿入1mm和闭链2mm，异常保留原始拒绝包；普通跌倒、非轮接触与技能未成功仍是任务事件。TickDerivatives以真实tick缓存，partial reset不step、不污染未reset行。首次terminal帧的Actor/Critic先冻结在设备，再于10ms边界批量导出小型元数据、结算/reset；不能用reset后观测bootstrap。CUDA固件C、Warp逆模型、device奖励及BatchCritic均由显式compute合同选择，CPU参考保留；课程、持久化及部分安全同步仍在host。

共享C源码与controller revision由`jump_control_source/manifest.json`绑定，CPU/CUDA/部署复用。正式preflight同时核对当前构建器/Response实际源码SHA与作业绑定，外部文件自身SHA正确不能替代实际消费者身份；同内容搬迁仍允许。motor、被动力、NET分路，raw动作、实际采用目标及限矩分别保存。`tasks.jump.outcome`定义持续请求及三种新控制profile，`job_controller_config`给Isaac与MuJoCo播放器同一配置；不能按37D形状猜控制版本。`tasks.jump.skill_course`定义首次离地→落稳→完整跳跃，scalar/device共用奖励；正常技能终态和速度越界保留有效Actor失败样本，C故障沿原无效规则。实际配置和限制见[Jump首次离地配方](docs/JUMP_FIRST_TAKEOFF_RECIPE.md)。

显式 `v4_pd_only_v1` 仅在实测接触 Isaac PPO 选择。相同 CUDA C 帧提供目标采用及已限矩 PD；`jump_cuda_execution` 选择补偿前的 `limited_nm` 进入 V4，已发布旧配方继续使用 `final_model_nm`。该选择进入训练、执行和候选身份，完整恢复不能跨用；C 源码、V4 响应和部署定义与旧合同共享。

Isaac v6 的 `tasks.jump.launch_shape` 定义有效蹬地与空中轮底奖励，复用原 C、V4 和 40／4.8 N·m 电机合同。场景用实际轮姿态算圆柱支撑高度，双腿压缩、蹬地、腾空、对称及落地只由任务奖励消费。正常回合的物理指标由原 JumpAdapter 汇总，录制沿同一冻结源码。

完整checkpoint保留双Adam、std、RNG、warmup、课程及候选游标。MuJoCo6370D/235字段、旧Isaac5591D/226字段、技能5593D/228字段和v6的5602D/237字段独立校验。学习完整恢复与PhysX fresh-reset分开，不能恢复隐藏solver/manifold。相同Critic的跨物理/控制/奖励接续须显式绑定两端和新cohort。v6更换Critic与奖励记忆，旧ABI4只可作为Actor-only初始化；模型回退不退款。`JumpAdapter`的`cohort_sufficient_statistics_v1`按plant/DR/level/generation保留精确分母、成功/故障和balance贡献，每组最多3示例；每100更新发布三池候选，checkpoint/ModelIndex引用保护复用公共生命周期。

Jump补教复用`simulation.collection`及`experiments.supervision_flow`；`jump_teaching`只声明专用命令、有效域及C补偿条件。TeacherConfig显式adapter把Jump37共享物理列映射到Motion31，并将Motion物理目标匹配Jump实际C执行器；条件、来源和变换进入恢复身份。Student执行仍是独立raw37 direct，不加入运行时Teacher或Motion切换。BC数学设备可由`assets.distillation_device`选择，未声明时沿原runtime.device；不是自动选择CPU。

Jump 33D 接力的离线补教使用独立的 `precomputed_jump_relay_labels_v1` 资料合同。`tasks.jump.relay_supervision` 校验 Actor、计时路由、目标包络、轨迹划分和示范来源；`experiments.supervision` 从任务注册表解析校验器，提交和实际拟合分别验证。仍用公共 `distill`、owner/worker、BC 预算、模型引用与保存，不在 Isaac 环境内训练 BC，也不把落地或接触状态编码进 Actor。

接力收腿配方沿用 33D Actor 动作与定时控制。`learning.ppo.jump_relay` 通过已有策略工厂校验并只复制同合同的均值网络。585D 与 586D 特权 Critic 各自绑定奖励版本；后者多一列飞行时实际采集的对齐净空纪录，原课程合同继续复用。`tasks.jump.relay` 计算真实性能和晋级，`simulation.jump_relay_isaac` 收集 1 ms 设备读回与 GPU 结果统计。`IsaacScene` 的接力读回在设备合并锚点变换，保留所有物理门禁；`recovery_isaac.Execution` 默认保留原诊断和同步校验，接力显式选择设备故障行掩码。保存与异步写盘继续由公共 driver 管理。

五帧接力通过 registry 的独立 Actor 合同复用同一 `RelayAdapter`、`IsaacRelay`、V4 和公共 PPO。`tasks.jump.relay_history` 保存 10 ms 的部署可读帧，与 `relay_supervision` 的完整轨迹重叠校验共用编码；`MotionFrameBank` 恢复同一批物理随机化和 V4 历史，课程仍只消费完全新逼近。115D Actor 和 675D Critic 不与 33D 旧接力做全状态恢复。`jump_cuda_build` 读取选中设备能力和编译器目标列表，拒绝隐式跨架构回退。监督热启及轻量 Student 复用同一 `distill`，部署前仍需独立验收。

v7 继续使用五帧 Actor、通用 PPO 与帧池。`tasks.jump.relay_height` 定义支撑电机作功、短／长接稳窗和高度晋级；`IsaacRelay` 把逐毫秒实际读回和接稳结果送入评分，687D Critic 增加蓄力记忆及接稳窗。`learning.ppo.jump_relay` 校验 v6 Actor 来源并换算归一化时钟权重；`GenericPPOAdapter` 区分完整文件供 Actor 初始化与同 run 完整恢复。短窗只用于复用更，完整逼近的同轨迹短窗用于诊断，晋级只看完整窗。详见 [v7 高跳课程](docs/JUMP_FIRST_TAKEOFF_RECIPE.md#v7-带速高跳课程)。

v8 沿用同一 adapter、场景与完整恢复。设备上的 `simulation.jump_body_clearance` 用碰撞体支撑函数和预处理的 CAD 凸包顶点计算全车最低点，接稳段只在首飞未结束时追加读回。任务层维护双高度、30 ms 带入偏差、冲击软罚和短窗回退，694D Critic 使用新布局。前序 v7 u400 均值、v7 最终计费和冻结 Motion v3 u2900 对照证据分别绑定。部署、回放从 Actor 输出合同读取 850 ms 时钟与 Motion 引用。

v9 复用 v8 Actor 接口、同世界接力和全车净空。 `tasks.jump.relay_robust` 持有连续承重、航向、首次着地的训练信号与按档课程；`IsaacRelay` 追加 36D 特权记忆并在正式 10 ms 奖励边界结清失败折扣。公共 adapter 在 PPO 计费后消费新鲜批。整车 DR 经显式质量／惯量倍率走原 PhysX reset 与真实读回；`jump_relay_robust_binding` 校验配对闸门、冻结 v8 u1100 均值与前序预算切分。详见 [v9 配方](docs/JUMP_FIRST_TAKEOFF_RECIPE.md#v9-蓄力承重航向和柔顺落地)。

同一五帧合同的主机预验通过 `wheel-leg export` 和 `artifacts.deployment` 发布。`simulation.jump_relay_deployment` 绑定 Motion050、验证以 SHA 指定的时序 golden，复用 `control_core` 编码、Motion 解码与 C 构建，以及共享 ELU／Tanh 网络生成器。专用 `rl_jump_relay` 维护历史、按键上升沿和两次定时插值，只返回采用前的请求，不进入旧 37D C/FSM 或板端发送链。接口和时序证据限度见 [Jump 配方](docs/JUMP_FIRST_TAKEOFF_RECIPE.md#五帧-teacher-与小模型部署路线)。

离线工具`scripts/audit_jump_execution_boundary.py`仅对真实C做同输入motor单元调用，比较原PD与C补偿后的瞬时边界，不step、不训练、不替代queued V4或能力验收。其作用不同于完整物理诊断。带日期的既有Jump审查文档保持历史身份，当前支持及正式合同以本节和配方文档为入口；运行日志和逐次验收进入数据根。

`scripts/build_jump_mechanical_stops.py`仅离线生成绑定原USD与实测弹簧锚点的派生USD及同一关节范围的FK描述；不改源资产，不启动引擎。有限步长的止挡响应须另经`jump_isaac_scene`实际位姿、接触及硬限位读回验收。

## 文档与交付归属

AGENTS维护稳定规则，本文维护职责/依赖和扩展位置；README维护环境/用法/支持范围，help维护参数，领域docs维护长期合同和原理。STATUS只保留简短当前负责人、阻塞及证据入口；实验过程、性能原始数据、故障栈和测试输出进入对应run或统一数据根，临时探查在/tmp。技术文档可引用稳定测量结论，不粘贴逐轮日志；已结项MIGRATION不再接收普通功能日志。新增技术文档须说明独立主题及维护位置，内部bug无公开变化时无需机械改文档。

集成审阅还需记录任务分支/实际基点、提交交付范围、公共接口负责人和语义冲突、文档归属、合入后清理安排及冻结目录消费者。补丁等价不以提交SHA不同判定缺失；有独有领域实现时等待对应消费者验收，不为降低分支数盲目合入。静态检查不能自动理解同一任务、文档质量或全部活动依赖。

## Recovery训练支持

`tasks/recovery/leg_driven.py`负责可配置的顺序/重叠阶段、1ms真实运动成本、942D因果Critic与窗口课程；`legacy_reward.py`保留v7及v9接稳数学。`recovery_isaac`适配实际PhysX、V4与执行读回，`RecoveryAdapter`组合公共PhysicalPPO/driver与领域候选，不复制生命周期。v8/v9的10秒保持与腿主导接稳0.5秒目标独立；完整合同见[Recovery训练合同](docs/RECOVERY_LEG_DRIVEN.md)。

新run完整初始化保留学习状态而从新物理世界/新证据窗口开始；跨配方比较域需显式SHA迁移记录。同run恢复保留未发布窗口、课程/DR RNG、游标、CUDA RNG与warmup，v9独立Critic适应不重复；PhysX隐藏现场不承诺逐位恢复。

`recovery_isaac.bindings.training_dependencies`集中声明Recovery实际资产、初态、runtime源码与结算依赖；worker沿ModelIndex登记，adapter沿同一声明写required_dependencies，公共save保留领域声明。任务特有的依赖与奖励条件不扩散成公共生命周期分支。构造异常先保存首因，owned Kit延至worker结算后关闭；HAPI可选sender失败不改训练结果。

## Recovery监督与部署支持

Recovery监督扩展：`learning/distillation/objective.py`负责显式物理Huber和回合/阶段采样质量；`tasks/recovery/distillation_metrics.py`只计算真实首回合指标。`supervision_flow`复用collector、现有Recovery环境和owner预算，显式选择教师/学生行为策略、固定更新数fit与有界闭环compare；环境在worker内复用并在finally关闭。compare不向数据聚合回灌。部署模块接收带SHA和行号的真实golden来源，复用C核心核对三次decoder。未新增scripts工具或训练进程创建点。

Recovery collector通过显式collection/validation cases区分采集与评分；case只覆盖原有reset参数与具名队列时序，不新增延迟阶段。PhysicalActor.decode_mean复用同一三次解码，collector记录归一化network mean与原始物理动作、执行目标及力矩；训练/播放/导出仍调用原PhysicalActor前向。

Recovery原XML MuJoCo采集由`simulation/recovery_mujoco.py`实现，通过`execution_service`和公共collection进入既有监督worker。只支持显式Recovery distillation合同，不开放MuJoCo PPO；执行器/生命周期用factory注入，禁止全局替换。原XML二进制模型、版本和源SHA属于外部构建产物；正式源码不导入旧scripts/isolated工具。源物理快照构建是一次性准备，不构成新训练入口。

`artifacts/c_actor.py`仅在部署边界生成FP32 ELU/Tanh Actor C源码，复用`simulation.control_core.build(additional_sources=...)`和原`RLPolicyDecode`。生成模型不另建编译launcher或控制实现，golden核对包括完整C网络及一次解码，主机时延与MCU认证分开。

Recovery逐条件保留指标在`tasks/recovery/distillation_metrics.paired_retention`，匹配显式environment/case身份，教师失败不计入必须保留分母；候选选择可配置此指标。部署真实golden由CLI `export --golden`声明，源码/数据SHA在边界核验；显式六通道stack修复当前ONNX导出器对高级索引回填的非法空输入图，不改变decoder物理定义。

原生Recovery软件链诊断通过同一sim2sim handoff协议的native_firmware显式配置进入；simulation/native_recovery_firmware.py加载SHA绑定的原生C编码/解码/PD/电流限幅，factory注入RecoveryMuJoCoCollection，复用冻结V4 motor响应与NET。只支持Recovery-only、不叠加软件补偿，Actor观测年龄0/20ms显式扫描。0ms不是实机无延迟认证，物理弹簧和总线/推理耗时不由源码确定。没有新增训练/播放launcher或脚本。

## Motion全能力验收与分阶段补教

`tasks/motion/capability_matrix.py`是纯物理样本评分，给原replication_metrics和replication_selection使用；现有评分保留各冻结合同，包括历史内倾转弯。新水平转弯与航向微调需在此链路显式接入版本。`teacher_domain.py`显式v2仅以当前可见31D选择保留/扩展Teacher。`experiments/iterative_supervision.py`读取SHA绑定cases里的累计stages，复用原采集、BC、选优、预算和最终导出；不新增worker/脚本入口。未覆盖阶段和来源失败不能得到accepted。

H1验证复用`playback_terrain`资产SHA/实际mj_ray高度查询和原MotionPlayer，只把原vM1机器人的ground替换为声明的H1 atlas。机器人、V4、wheel接触参数和solver保持；这是明确地形扩展，非原平地证据继承。rough输入相同不能靠隐藏场景改变Teacher。

`learning/distillation/routing.RoutedReference`复用原label的逐行Teacher选择及物理合同，注入同一MotionPlayer作为诊断Teacher。原始权重和运行previous只读，不平均六通道、不增加部署输入、不导出路由控制器。分阶段矩阵在每轮引用中绑定路由Teacher完整身份，参考命令序列与Student完全一致。

可选`iteration.teacher_selection`仍由原owner/worker及DiagnosticPool执行：单Teacher同条件开发对照→显式路由候选闭环→纯Teacher评分选定→既有BC/DAgger。任务层`teacher_domain`的v3域组合安静C0、低速/纯自转vM1与扩展u2200，只读取当前31D；候选域必须互补。任务层`replication_selection`显式支持`teacher_qualified_only_v1`：所有矩阵行保留，来源失败不进入Student义务，覆盖下限和合格项保真共同决定阶段/最终通过。原全矩阵默认语义保持；资格回执、选择身份和物理消耗沿用原产物/预算协议，部署包绑定有限验收范围与原始证据，不新增trainer、进程管理器或索引。

播放器的默认RM场景由 `cli play` 传入 `playback.plan`，`rmuc_scene` 负责SHA绑定资产、三角flex场景拼接、出生点和同源几何高度查询。播放时只在原场地矩形外拼接四块实体平地；接触分别用原flex或外围geom标识，测高从同一场景发射射线。网页选择出生点走原reset，Jump接力在MuJoCo初态中应用坐标并重建执行历史，场景几何保持不变。Motion／Recovery复用原terrain接口；Jump通过原make_plant与模型factory的可选terrain参数接入，同一run_loop、推理与C/V4时钟不变。公共plan默认仍沿来源，诊断与sim2sim不暗换参考地图；交互CLI明确显示有效scene。USD为Isaac原生资产，不在MuJoCo中用视觉凸包代替碰撞。

`--rm-collision static-cache` 仅给经核对的固定三角 flex 打标。专用 MuJoCo 库在每个 `mjData` 中复用静态顶点、逐面 AABB 和 BVH，reset 后从原几何重算。rm3 在同一原始碰撞树中复用运动包围盒投影，保持相交判定、遍历顺序和三角窄相；缓存场景关闭 BVH 节点调试着色。场内仅原场地网格能命中时直接调用 `mj_rayMesh`；边界和外围使用 `mj_ray` 查询可见的实际表面。原生库自 rm2 起复用射线的局部坐标与方向倒数。RM 接力在 `mj_step` 后读取同一步的主轮解算力，随后刷新已积分状态的运动学；下一步照常完整求解。GUI 使用原 passive viewer 的 `sync(state_only=True)`，同步频率与 `run_loop` 的物理步进分开。训练、sim2sim 参考和求解器 profile 均不随该选项切换。

RM 的 `--relay-models` 经 `relay_manual_models` 核验分别绑定在线 Motion 与 Stair，保留 Jump 配对中的冻结来源、资源和执行合同。`stair_live_firmware` 在同一 RelayPlayer 中用现有 Stair host ABI 适配 MuJoCo 的反馈；有绑定时网页默认选择该路径，C 负责自动检测、首包采用、插值、回切和保护。C 模式使用一次 5 ms 发布运输；V4 继续执行同一实际物理目标、传感历史与电机运输。C 自动交回使用固定零杆低姿。手动退出 C 或 C 报告姿态保护退出时由普通 Motion 接管，零杆首包的高度来自同一碰撞面测量，限制在冻结合同内；保留最后采用的目标和 V4 队列。只有 C 的明确姿态退出转成通知，其余错误继续走原故障入口。网页以实际采用读回标注归属。定时 Jump、训练与独立两级验证不使用此网页默认模式。

RM 的 Motion 高度进入 31D 命令和同一 Actor 输出中心；网页按 V4 实际采用的包读回高度。旧 C op5 仅以名义高度通过快照检查，其 PD 消费实际物理目标。Jump 保留冻结的输入高度和动作中心，按 J 时从当前实际目标交棒，Motion 接回继续用原命令。

115D实时接力消费者由`playback.plan`按显式handoff与`jump_motion22_history5_time115_v1`接入`simulation.relay_playback`，经公共InferenceSpec/load_model、原IsaacRelay/IsaacScene/RelayDrive创建单一世界，再回到公共run_loop；不创建owner、PPO或第二播放循环。`tasks.jump.relay_playback.Handover`只持有真实历史、按键边沿和绑定合同的接管／过渡时钟，复用relay/relay_history数学，不读取接触。GUI及网页各用原控制归属，ScheduledControls在同一物理时钟注入有界回归的单次J。RuntimePaths/source_release构造只读本机依赖视图，不改原远端run。record只渲染本次显式capture的真实位姿，不作为实时策略的替代。MuJoCo115D接力经`mujoco_relay.MujocoWorld`复用USD模型工厂、几何止挡和求解器profile；`MujocoPlayer`与IsaacPlayer共用RelayPlayer.step，只替换测量／effort I/O。RelayDrive以显式control_factory接HostControl（同一C op5），Isaac默认仍为CudaControl；电机与等效弹簧分别运输和施加，不额外叠补偿。普通Motion/Recovery/ABI4播放保留现有适配。

接力700／800／850ms来自绑定输出schedule并与原run的jump_relay核对，不按维度猜版本。MuJoCo的`relay_contact_stop_guard_v1`为显式原型物理增量：主轮／导轮margin=4mm、膝止挡solref=(.002,1)，不影响其他场景默认profile。GUI有界结束等待原MuJoCo render线程完成，避免进程退出的GLFW清理竞态；不新增GUI或物理线程管理器。
