# 项目协作规则

## 执行原则

- 开始先核对cwd、Git根目录、分支/基点、本文件和STATUS；沿正式入口核实已有实现及实际消费者，确认不触及活动任务或冻结依赖。每个领域长期复用固定dev分支与工作区；新会话先找已有负责人，不因新对话、新功能、bug、审阅或main更新另建工作区。已有训练继续使用冻结版本，不因Git整理rebase、覆盖或热改。
- 使用中文，结论在前。用户当前指令优先；授权内的实现、CPU测试和可逆修复直接完成。
- 保留无关修改；不使用 `git reset`/`clean`；不停止、不重启、不热改他人正在运行的任务。
- 不编造路径、命令、数据或测试结果。文档与代码不一致时，以实际运行的冻结源码与spec为准。

## 阅读入口

| 要做什么 | 入口 |
|---|---|
| 查找 Codex 会话 ID、职责与可复制引用 | `CODEX_SESSIONS.md` |
| 命令、参数、退出码 | `wheel-leg --help`、`README.md` |
| 当前任务、负责人、证据 | `STATUS.md` |
| 模块职责、扩展位置与集成门槛 | `ARCHITECTURE.md` |
| Motion目标、场景约束、课程解锁与能力证据 | `docs/MOTION_CAPABILITY_MATRIX.md` |
| Jump目标、Motion接力前置门、能力验收与部署证据 | [Jump能力矩阵](docs/JUMP_CAPABILITY_MATRIX.md) |
| Motion的Isaac／MuJoCo／实机执行、V4与弹簧补偿口径 | `docs/MOTION_EXECUTION_ALIGNMENT.md` |
| Motion自动迭代蒸馏、最佳学生选优、停止恢复与部署候选 | `docs/MOTION_DISTILLATION_WORKFLOW.md` |
| 已结项重构范围与冻结证据 | `docs/MIGRATION_20261105.md` |

原始历史报告与数据根证据按需读取；未提交或缺失材料不能成为干净检出的必需入口。迁移已结项，模型能力、提速和新后端按普通领域任务推进。

## 架构规则（稳定，改动需评审）

1. 统一入口：正式训练/蒸馏只经 `wheel-leg` CLI（`cli.py`）；训练进程创建只允许 `experiments/owner.py`。新增并行入口或绕过 owner 的 worker 创建由 `python scripts/check_architecture.py --base refactor-migration-v1` 静态检查。
2. 生命周期复用：PPO 与 BC 共用 owner、worker、状态、停止恢复与预算机制（`experiments/`）；各算法只保留自己的数学训练循环。BC 只写 `rounds_used`，不写 PPO `updates_used`。
3. 扩展位置：网络宽度/层数/超参→配置；新网络/损失/算法→`learning`；观测/动作/奖励/终止→`tasks`；后端与时序→`simulation`；checkpoint/评估读写→`artifacts`；一次性探查→临时目录；可复用离线/构建/验证工具→`scripts`。
4. 依赖方向：tasks↛cli/owner/report；learning↛cli；simulation↛integrations；artifacts↛tasks；正式源码↛scripts。配置数据类型（`experiments.config`）允许被各层导入。执行判定收敛在 `dispatch.execution_service()`。
5. 禁止跨模块改写实现对象：不得 `module.Implementation = Other` 替换已导入模块的全局对象；用显式参数注入 factory。
6. 模型形状 ≠ 物理语义：相同输入维度不证明兼容；观测列序、归一化、动作中心/单位/包络、控制时序变化必须有明确来源与目标契约（以冻结 spec 为准）。
7. 初始化边界清楚：完整恢复（LoadedSource）、Actor 初始化、部署导出使用各自接口；完整恢复不得退化为 Actor 初始化或裁剪 checkpoint。
8. 校验在必要边界：配置入口、外部产物加载、恢复入口；内部已建立的约束不逐函数重复核验。
9. 新能力先问"能否只用配置"：能用配置组合表达的实验不新增 launcher/训练循环；替换旧实现时删除失去用途的分支，不保留两套有效入口。
10. 必跑检查：`python scripts/check_architecture.py --base refactor-migration-v1`；实际消费者相关CPU回归与CI portable、固定版本Ruff。检查只辅助静态识别，动态行为和文档内容仍须审阅。

## 核心契约

- Motion负责站立、前后运动与转向；Recovery负责从合法Swing自主起身并连续保持10秒。两者来源、预算与能力结果分别记录。用户另行授权的腿主导低轮速Recovery新任务允许收短与转腿重叠，再抬升、接稳0.5秒，不将其结果标为旧10秒保持accepted。
- 六通道顺序：模型 left hip/active/wheel、right hip/active/wheel。模型 left 对应几何右；电控所说左右指站车尾朝车头看的几何左右。不要交换网络数组。
- 输入与输出尺度分开：31D 输入中四腿位置与上一实际腿目标按 1.5 rad 归一化、上一轮速目标按 100 rad/s 归一化；输出按显式动作合同选择腿包络及轮 ±40／±80 rad/s等版本，不得固定为单一默认；输出变化不得带动输入尺度。
- previous 保存实际采用的物理目标；影子推理不能写入执行缓存。原始动作、网络mean、执行目标与力矩分别保存。
- 多Teacher监督只按Student实际可见的当前输入选择Teacher；相同31D输入不得因隐藏的未来回合场景得到不同Teacher身份。推扰后的瞬时速度不能代替命令判定高速来源。每行使用一个完整六通道Teacher，路由只用于训练，不增加部署输入或控制器。
- 默认物理/PD/策略周期 1/5/10 ms；具体 PD、限矩、动作尺度、USD 与地面以冻结 spec 为准。
- 不暗加滤波、限速、补偿、静态偏置或替代控制器。新增设计必须同时更新训练、评估、播放与部署定义。
- 区分观测年龄、目标运输、PD后力矩运输与电机响应，不重复叠加同一延迟。
- Motion后续蒸馏的MuJoCo参考固定为`motion_vm1_mujoco_v1`：绑定vM1原MJCF与网格SHA、历史运行时`closure_contact_tight_v1`、implicitfast及2mm margin。Teacher与Student共用同一物理配置，目标是复刻同条件Teacher；1kHz双轮各>2N承重比例须严格>60%。正式诊断使用`motion_replication_probe_v2`和显式合同引用，不以裸XML、局部参数复制或Isaac表现替代。当前轮4.8Nm与历史2.44695Nm差异须明记；更换参考须用户明确授权并新版本留证，旧配置与结果只读。

## 实验与预算

- 每个任务只有一个训练负责人；先核对现有提交与真实身份，不接管其他会话的任务。
- 仿真、GUI、PPO、硬件与外部通知按用户明确范围执行；文档或CPU测试授权不扩展成这些操作。
- 新配方用 `configs/jobs/` 下的配置（preset 加显式覆盖），不复制旧spec逐层删改。
- 任务级不限额写 `null`；执行块仍需保存、墙钟、空间和停止安排。累计消耗记录在预算账本，不能重置。
- 旧run、模型、原始评估、spec、账本与运行中的冻结代码保持只读。需要修复时用新版本，保留原失败证据。
- 提交前核验session、物理GPU与UUID、CUDA映射、共享资源、磁盘和负责人；不自动换GPU、提高限矩或停止其他进程。

## 分支与集成收尾

- 固定分支为 `dev/core`、`dev/motion`、`dev/jump`、`dev/recovery`、`dev/deployment`、`dev/playback`、`dev/sim2sim`，工作区依次位于 `/home/kellen/wheel_leg_worktrees/<领域>/`；main保留在主仓。不要求预建空工作区；已有冻结消费者的旧路径暂留。
- 流程为同步main→原领域分支开发→提交可验收单元→唯一公共负责人串行merge进入main→原分支优先 `git merge --ff-only main`→继续开发。不等待全部模型能力达标；不能快进时先核额外提交，不强制reset，不反复squash或重放领域历史。
- 同一工作区只有一个主要写入负责人；新任务在已同步main的领域分支继续。真正并行且相互阻塞或活动源码必须隔离时才建临时工作区，进度说明用途、负责人和退出条件，无额外审批系统。
- 固定领域分支不因单次交付删除。临时/中间分支合入后，核对dirty、ignored产物、活动/恢复/部署消费者及历史保留，再正常worktree remove、branch -d，不批量建立archive分支。活动冻结目录不得rebase、移动或热改。

## 实现与验证

- 实现前在正常进度说明中简述：修改哪个现有模块、复用什么、为什么需要新文件或接口。这不是额外审批；证据充分的常规工作直接完成。
- 正式功能交付 = 所属模块实现 + 正式入口/注册接线 + 必要配置与语义合同 + 实际消费者测试 + 对应当前文档。只有helper、脚本或独立演示不算完成，测试数量不代替调用链证据。
- 配置优先；复用已有factory、registry和协议，不复制owner、worker、预算、停止恢复、播放器、Teacher路由或模型索引。替代旧路径时处理失去用途的分支；冻结消费者仍依赖的代码保留。语义不同的合同/后端不强行合并。
- 一次性定位、打印、微基准与复现放临时目录；有长期用途的证据进入run/artifacts。正式训练/蒸馏/播放/导出/数据处理接统一入口，不能新增日期trainer、train_new/play_v2或复制生命周期的launcher。判断实际职责，不只看文件名。
- 新工具确需进入scripts时，在ARCHITECTURE工具说明写清职责与已有工具的区别；工具调用正式模块，正式源码不能反向依赖工具。

- 新代码进 `src/native_stand/{cli,experiments,tasks,learning,simulation,artifacts,integrations}`；依赖方向见 `ARCHITECTURE.md`，禁止任务模块导入CLI或报告器。
- 复用公共准备器、物理环境与受控PPO；不另建日期型trainer，不整树复制源码。
- 纯计算模块只接收明确数据；文件读写与身份检查放在入口。`AppLauncher` 必须先于 Isaac runtime 导入。
- 先跑相关CPU测试与 `--dry-run` 计划检查，再走正式提交。smoke检查真实控制归属、非零奖励、有效优化、结束/reset与保存加载。
- 预算计数以运行状态为准，不从稀疏曲线反推；`COMPLETED` 不等于能力 accepted，`submitted` 不等于训练已开始。
- 后台提交只做一次有界启动握手；随后由owner与worker负责训练、保存、评估、终态与结算。不新增watcher，不反复轮询。
- 通知需明确授权与目标会话；通知失败不改变训练终态。
- 旧入口 `command_v6.supervisor` 的多轮提交流程已退役；不要为了兼容重新加回 `--write/--check-submission/--launch` 链。

## 资产与输出

- 源码、C/H、构建/测试/CI、配方和小型契约进Git；checkpoint、数据、USD/网格、部署二进制、冻结依赖和证据进数据根，不使用Git LFS或第二套registry。
- 新run复用`--runs-root`，未提供则读`WHEEL_LEG_DATA_ROOT`；两者缺失时真实写入拒绝，dry-run/help不创建目录。本机统一`/home/kellen/wheel_leg_training_data`与其`models.json`；远端显式确认持久盘。不要按worktree建立引用权威。
- resume遵循原run与handoff，模型进度和预算已耗分别保留。搬迁复用RuntimePaths逐文件SHA映射和ModelIndex，原始spec/checkpoint/证据不改写；活动依赖不移动。硬链接仅用于确认不可变文件，不是备份。未完成消费者切换的旧路径不得删除。

- 新train/distill由owner发布已提交的运行源码，从内容寻址发布目录启动，开发目录不再作为新任务冻结根；发布根、挂载点与可选UUID使用runtime或WHEEL_LEG_SOURCE_RELEASE_*，不硬编码本机路径。必要源码/运行配置dirty先提交，STATUS/研究草稿不自动提交也不阻塞。dry-run不写发布。已有run原恢复协议不改；旧冻结目录未解除消费者前保留。
- 代码/worktree留SSD；冷模型/轨迹/证据/不可变发布使用已确认机械盘，活动run及高频工作集仍按原位置。迁移软链接不是重复副本，不重搬data；唯一models.json与锁保持现位。发布树不写缓存、编译输出或日志，外部冻结依赖继续显式SHA绑定。

## 训练看板接入

- 经授权正式提交训练后，交付CLI返回的 `dashboard.artifact_root/run/identity_record`，复用run与startup_handshake，不另建登记表。看板只发现已授权产物根；远端runs根必须明确配置，不猜其他owner目录。
- 看板显示失败不影响训练结算，不因未显示而重新提交/重启训练。只修复只读接线；连接凭据仅后端私密配置，不进入Git、run、报告或浏览器。开启下一次平台时显式更新连接与主机身份，不沿用旧资源核验。

## 文档维护

- `README`：用途、环境与统一CLI；`AGENTS`：稳定规则与契约；`CODEX_SESSIONS`：会话身份、职责与协作引用；`STATUS`：当前任务卡；`ARCHITECTURE`：模块与依赖；命令参数由 `--help` 维护。
- 技术文档维护当前设计，不累计逐轮修复、聊天交接或测试日志；STATUS只留简短当前任务，结束过程及性能原始输出/故障栈进入对应run或数据根。必要稳定测量结论可以保留证据链接。
- 新技术文档须有独立长期主题、明确维护位置并说明现有文档为何容纳不了；已有历史文档不批量改写。普通内部bug不必改全部文档；公开用法、配置、职责或支持范围变化时原地更新对应说明和必要help/示例。判断文档影响，不以随便改一行文档代替审阅。
- 完成时说明正式入口/调用链、复用与新增、测试和实际验证边界、文档变更（无需时说明原因）、替代路径及保留理由；合入main前按PR模板检查。remote以当前Git配置为准；未核验托管设置时，不宣称required checks已强制生效。
- 逐次实验进度写进对应run/artifacts，不追加回AGENTS；新功能和普通修复不再续写已结项迁移报告，不要求每bug新增REPORT或每模块新增AGENTS。
- 迁移前未跟踪历史原文归档到数据根`history/docs_pre_refactor/`，按manifest中的原路径/SHA查阅；Git已收录的历史说明保持原身份。不因归档或清理导航宣称旧证据重新可复核，也不忽略整个docs。

## 中文输出规则

先给结论再给证据；一句一个意思；同一事物只用一个名称；删除套话与无信息修饰。

- 已知时间、大小和成本写明数字；未知时写明缺什么证据。
- 缺陷与待确认项写四件事：标题、实际表现、代码根因（含文件与行号）、处理建议。尚未定位时写“根因待确认”，不编造行号。
- 报告正文不重复免责声明；审计范围在开头说明一次。
- 内部编号、路径和行号放在括号或表格定位列，标题优先用功能名称。
