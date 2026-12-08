# Native 闭链轮腿机器人训练

统一入口为 `wheel-leg`，源码在 `src/native_stand`。公共重构迁移已按本地tag `refactor-migration-v1`（`1cc65e1`）验收结项；任务分支与worktree按AGENTS复用和收尾。统一链包含Motion／Spin、Recovery v8/v9及显式腿主导低轮速配方，以及Jump ABI4 MuJoCo CPU和显式Isaac PhysX后端。后端与生命周期支持不等于模型能力通过，物理证据只覆盖其绑定的平台和源码。

## 统一资产存储

源码主仓只保存源码、自研C/H、构建、测试、CI、配方和小型契约。模型、数据、部署包、USD/网格、冻结依赖和证据保存在数据根。旧仓是历史来源，不清空、不重写原始spec或checkpoint。

新run输出优先级为 `--runs-root` > `WHEEL_LEG_DATA_ROOT`；两者都没有时真实提交拒绝，dry-run仍只读。环境变量在调用时解析，不受worktree或cwd影响。本机使用现有数据根及其中的`models.json`，不要为每个worktree另建索引；远端显式指定已确认的持久盘，不默认写系统盘。resume继续使用原run记录，不因环境变量改变而搬迁或刷新预算。

```bash
export WHEEL_LEG_DATA_ROOT=/home/kellen/wheel_leg_training_data
PYTHONPATH=src /home/kellen/anaconda3/envs/issaclab/bin/python -B -m native_stand train --config CONFIG.json --dry-run
# 正式提交仍须由唯一owner在原授权范围内执行；不要因迁移自行去掉dry-run。
```

train和distill共用此规则；监督数据、labels和完整恢复点位于该run。export默认输出`$WHEEL_LEG_DATA_ROOT/exports/<run>/<checkpoint>`，也可显式指定数据盘上的`--output`；sim2sim、部署和导入等显式输出应同样选数据盘，测试使用/tmp。历史run中的原有输出不自动搬迁。

本批逐文件接管、ModelIndex消费者登记、错误SHA/冲突拒绝和派生映射复用`cloud_bundle.adopt_local_dependencies`及RuntimePaths，不新增registry。回执在数据根`history/asset_storage_20261115/`：`receipt.json`、`runtime_paths.json`、`source_history.json`和`cpu_model_load.json`。派生运行配置引用映射文件及其SHA；不修改原配置。硬链接不是独立备份；只有确认不可变文件可使用，可变记录逐文件复制。原路径仍有消费者或身份不明时保留，不执行真实清理。

## 固定领域开发与源码发布

开发长期复用 `dev/core`、`dev/motion`、`dev/jump`、`dev/recovery`、`dev/deployment`、`dev/playback`、`dev/sim2sim`，标准目录为 `/home/kellen/wheel_leg_worktrees/<领域>/`；新会话先查[会话职责](CODEX_SESSIONS.md)。可验收提交及时合入main，原领域分支同步main继续开发，不因单次交付删除。已有活动或恢复冻结目录暂留原位。

后续新 `train` 和 `distill` 提交由同一owner发布已提交源码到内容寻址目录，再从该目录运行worker。发布包含Git收录的 `src/`（含C/H和package data）、`configs/`、小型 `deployment_protocol/` 与构建声明，不复制模型、USD、Git或历史产物。运行源码／配置dirty会在建run前拒绝；STATUS和研究草稿不阻塞。原配置及Git提交用于追溯，完整文件清单SHA才是发布内容身份；旧Python `modules_sha256` 含义不变。

本机使用已核实机械盘挂载，**仅准备后续运行环境，不启动任务**：

```bash
export WHEEL_LEG_DATA_ROOT=/home/kellen/wheel_leg_training_data
export WHEEL_LEG_SOURCE_RELEASE_ROOT=/mnt/training-hdd/kellen-training/source_releases
export WHEEL_LEG_SOURCE_RELEASE_MOUNT=/mnt/training-hdd
export WHEEL_LEG_SOURCE_RELEASE_UUID=ad7f4261-7b27-4ccc-9df0-509b5c7fc8e4
PYTHONPATH=src /home/kellen/anaconda3/envs/issaclab/bin/python -B -m native_stand train --config CONFIG.json --dry-run
```

也可在 `runtime.source_release_root/source_release_mount/source_release_mount_uuid` 显式配置；配置优先于环境变量，远端必须填写其真实持久盘，不能沿用本机UUID。未配置、未挂载、设备不符或目标越界时实际提交拒绝，不回落系统盘；dry-run报告原因且不创建目录。CPU fixture可显式使用 `/tmp/...` 和挂载点 `/`。

发布按内容复用，临时构建后原子完成；worker不继承开发目录PYTHONPATH，cwd为发布目录，bytecode禁写，扩展/JIT缓存进入run。唯一models.json保护发布manifest引用。已有run恢复继续使用原冻结来源，不跟随main；本功能不会切换活动训练或自动迁移旧恢复目录。发布文件不得手工修改或在其中编译；输出、日志和依赖继续用data及RuntimePaths。

## 主仓与本地依赖

Motion后续配方、评分、选模和交互测试先读[Motion能力矩阵](docs/MOTION_CAPABILITY_MATRIX.md)：优先0.34m站立、低速至±3.6m/s直线跟随及斜坡速度指令验收，加入云台跟随的小幅yaw输入下直线抗横滚；原地±2rad/s自转的平面漂移速度≤1m/s。平地站立/直线要求水平和双腿对称；平地行进转弯以roll=0为参考，逐级实测速度/yaw上限。保留四H1和0.20～0.40m高度目标；单级20cm台阶由[独立Stair](docs/MOTION_EXECUTION_ALIGNMENT.md#独立stair接触后交接与站稳)负责。训练窗口、固定checkpoint验证与实机成绩分开，运行支持以各自实际配方为准。

高速双向纯自转另见[Spin能力矩阵](docs/SPIN_CAPABILITY_MATRIX.md)：0.34m平地优先，正反方向独立探索有限端点，不预设最终yaw上限。现有Spin准备起点是015合同的共同u3000，区别于Motion050 Student；矩阵区分目标、拟议门槛及当前配方，不分配新额度或启动训练。

独立 Stair 的蒸馏、补教与验收使用 [Stair 能力矩阵](docs/STAIR_CAPABILITY_MATRIX.md)。宽单阶验宽速、快提轮和少后摆；Stair 双主轮连续承重 50 ms 后尽快交回。系统必达目标是两级各高 20 cm、中间踏面 0.80 m，末阶由 Motion 低姿停稳。0.50 m 保留为挑战项；各格分别记录 Teacher 资格、数据覆盖和独立验收。

Stair 的长期越障与防顶翻方案见 [二阶段能力矩阵](docs/STAIR_PHASE2_CAPABILITY_MATRIX.md)；当前为独立规划，一阶段仍按 v2 验收。

Jump 的平地跳高、柔顺接回和高速扩展见 [Jump 能力矩阵](docs/JUMP_CAPABILITY_MATRIX.md)。目前 v9 在 0.34 m、0–2.0 m/s 上训练首跳保底能力；后续才扩到 3.6 m/s 和多站高。目标、在跑训练和固定权重验收分开记录。

训练、sim2sim、播放与部署共同遵循[Motion执行口径](docs/MOTION_EXECUTION_ALIGNMENT.md)：Isaac和MuJoCo使用同源完整V4，不额外叠加旧弹簧／C补偿；已有015实机保留原补偿。V4表示等效响应，采集力矩扣除补偿不消除实测q／dq中的补偿影响；当前共享C播放不等于完整电控补偿链验证。采集版本绑定和新050部署边界见该说明。

第二轮第一块的准备配置为`configs/jobs/motion_u1500_turn_focus_v3_prepared.json`：约36%转弯、9%地形和55%基础复习，0.34m固定高度，细化yaw阶梯并检查基础保留。完整u1500来源和准备记录通过数据根SHA引用，缺材料不能直接运行。正式CLI计划检查：`PYTHONPATH=src /home/kellen/anaconda3/envs/issaclab/bin/python -B -m native_stand train --config configs/jobs/motion_u1500_turn_focus_v3_prepared.json --dry-run --json`。配置为零额度，正式提交仍被拒绝；不代表已有GPU或能力验证。具体设计和接续边界见矩阵末节。

后续已获用户新10000次/不限训练墙钟授权，正式配置为`configs/jobs/motion_u1500_turn_focus_v3_cloud10000.json`；旧8429余额退役，历史消耗保留，允许共享GPU。授权及结算依赖在数据根`motion_authorization_20261113/`，旧终态快照在`motion_cloud10000_20261113/round2_handoff_20261113/`。远端冻结源码及启动说明部署到`/root/gpufree-data/wheel_leg_motion/candidate_revisions/motion_turn_focus_v3_10000`与`round2_handoff_20261113/START.txt`。GPU由用户手动开启并通知后再核实UUID/资源、沿正式CLI唯一提交；本配置不监测、不自动启动。材料缺失或资源不符时拒绝；已存在run不得重复train。

后续源码开发以 `/home/kellen/wheel_leg_refactor_ws` 为主仓，Git独立于旧生产仓。旧仓 `/home/kellen/wheel_leg_native_train` 原路径保留，保存历史模型、账本和冻结依赖；不交换目录、不建立旧路径转发软链接。

本地依赖根为 `/home/kellen/wheel_leg_training_data`。`manifest.json`记录来源SHA、实际位置和消费者，`runtime_paths.json`为现有RuntimePaths逐文件映射，`models.json`沿用ModelIndex。它不是独立备份；同内容只在数据根内部硬链接，未链接可变原run文件。旧142份缺失数据与失效候选继续UNAVAILABLE。

复用已有已验证包，不为Git重新制作大型包：

```bash
PYTHONPATH=src /home/kellen/anaconda3/envs/issaclab/bin/python -B -m native_stand cloud-plan \
  --manifest /home/kellen/wheel_leg_training_data/bundle_manifest.json \
  --dependency-archive /home/kellen/wheel_leg_training_data/archives/motion_recovery_prepare.tar \
  --restore-dependencies /home/kellen/wheel_leg_training_data --dry-run
```

确认manifest与包身份后去掉dry-run只恢复依赖，不建run、预留额度或训练。原始spec/checkpoint不改；派生配置显式加入assets.path_mapping的path/SHA，source_root指向本次检出的src。新领域增量所需但旧包未含的依赖仍需其独立SHA清单，不能冒充已全部脱离旧目录。干净clone使用自己的PYTHONPATH=src，不借旧仓editable install；不要重装共享训练环境。

## 实机版本反馈

[Motion／Recovery实机版本反馈](docs/HARDWARE_FEEDBACK.md)记录vM0、vM1、vM2和vR0的拍摄日期、功能、问题、Git版本及视频／CSV证据状态。记录包含用户实测反馈与尚未确认的原因；仿真、CPU测试和实机成绩分别保留，缺失的烧录身份不按日期猜测。其职责和已有模型／资产机制的关系见[架构说明](ARCHITECTURE.md#实机反馈与版本追溯)。

## 迁移前历史文档

迁移时保留的192份未跟踪文档及附件已归档到数据根 `history/docs_pre_refactor/`，正文保留原`docs/...`结构。`manifest.json`逐项记录原绝对路径、归档路径、SHA、大小及与旧仓的比较；`difference_review.json`和`review/`保留5份差异，`references.json`保留历史引用位置。归档原文不是当前用法；正式入口仍以本README、ARCHITECTURE和`--help`为准。

5份差异没有候选独有的新功能说明：4份为缺少旧仓后续追加段落，1份仅多空行；不将旧监督/播放入口重新提升为正式能力。两份历史design配置的`documentation`及旧脚本报告字符串保持原身份；需要查阅时按manifest的`original_path`／`relative_path`查到`archived_path`，不能将已移出的路径当现有输入。旧仓同名资料保持只读。后续新文档正常进入Git审阅，不忽略整个docs，也不以`git add .`收录历史材料。

## 环境与入口

Python3.12。安装使用已有环境，或从仓库设置 `PYTHONPATH=src` 后使用 `python -m native_stand`，与wheel-leg同一解析器。离线BC不要求Isaac运行环境。`scripts/test_portable_cpu.py`启用执行保护，真实mj_step、CUDA初始化或AppLauncher调用会失败而非静默跳过；历史物理用例不得借portable名称自动执行。

```bash
wheel-leg train --config CONFIG.json --dry-run
wheel-leg distill --config CONFIG.json --dry-run
wheel-leg resume --run RUN --dry-run
wheel-leg stop --run RUN --dry-run
wheel-leg inspect --run RUN
wheel-leg play --run RUN --checkpoint CHECKPOINT --headless --steps 100 --dry-run
wheel-leg sim2sim --config PROTOCOL.json --output RESULT.json --dry-run
wheel-leg export --run RUN --checkpoint CHECKPOINT --output PACKAGE --dry-run
wheel-leg import-checkpoint --manifest HANDOFF.json --mapping PATHS.json --destination CHECKPOINT --run-id LOGICAL_ID --dry-run
wheel-leg cloud-plan --config CONFIG.json --manifest MANIFEST.json --dry-run
```

执行命令的dry-run不创建run、预算、worker、引擎或通知，不反序列化模型。真正提交需要显式正额度、来源与资源前检。Motion／Spin原prepared配方额度为0；后续smoke/远端授权、实际消耗和结转以各owner绑定的分配及结算为准，不得沿用历史4889余额。用户未授权前不得去掉dry-run启动真实训练。

`train` 和 `resume` 可加 `--wait-first-update`，在同一次有界启动握手中确认首个实际更新。`--wait-seconds` 只限制握手等待，超时不终止 worker。

## 实际流程与边界

| 流程 | 正式消费者与限制 |
|---|---|
| PPO | CLI→dispatch→owner/worker→公共driver→任务adapter；Motion／Spin领域组件由对应负责人维护；Recovery按显式v8/v9（909D、10秒保持）或腿主导配方（942D、接稳0.5秒）选择，不混能力目标。Motion已有其owner绑定的Isaac远端工程运行收据；Recovery真实接续由其owner安排，不能将Motion结果外推其他任务 |
| BC／DAgger／补教 | `SupervisionConfig`声明Teacher集合和collect/label/fit/compare/export顺序及有界重复；同一owner/worker和BC数学循环。累计数据视图保留来源、episode划分、实际Teacher路由；holdout不回灌。`--max-rounds N`可作监督轮边界停止，resume不刷新额度 |
| 采集 | 显式make_collection_env，按真实观测行数、owner和实际子步计费，分块持久化；未实现采样工厂的后端拒绝，不能借evaluation.envs包装器代替 |
| 播放 | 一个GUI/headless循环，公共推理factory与模型执行合同；暂停不推进tick，Recovery physical输出不重复cubic解码 |
| sim2sim | recorded或live显式协议→顺序打开后端→统一轨迹→既有诊断；live核对实际条件/子步/终止/覆盖，复用采集factory及播放器。未提供诊断读回的后端拒绝，不自动加入PPO或课程 |
| export | 原子发布完整部署目录：Actor、可选ONNX、推理架构、合同、执行参数、共享C身份、golden、来源与依赖。可搬迁读回；完整续训checkpoint另行保留 |
| Jump | ABI4、37D raw Normal；MuJoCo CPU Critic6370D/235字段，Isaac旧5591D/226字段、首次离地5593D/228字段、蹬地和轮底配方5602D/237字段。通过同一owner/worker/driver执行，正常PPO回合推进课程与三类候选；尚无稳定主动跳跃能力认证。见[Jump配方](docs/JUMP_FIRST_TAKEOFF_RECIPE.md) |

原地Jump使用原Cylinder＋native Plane，实际水平COM速度≤1m/s、机体角速度范数≤1rad/s；4096×64、每100更新保存，训练墙钟null。有效腿电机蹬地与上升纪录配方为零额度 `configs/jobs/jump_effective_push_isaac_prepared.json`，命令检查使用 `wheel-leg train --config configs/jobs/jump_effective_push_isaac_prepared.json --dry-run --json`；正式接续须绑定终态完整checkpoint与原授权剩额。原 `jump_stationary_local4096.json` 保留其v2奖励和冻结来源，不代表可重复分配额度；已有run用 `wheel-leg inspect --run RUN` 查看，续训用原 `resume`。首次离地及学习率零额度设计配置保留，旧物理／奖励版本仅供对应冻结消费者。

Jump v6 可在已绑定的 v5 Isaac 配方上应用 `configs/jobs/jump_launch_shape_isaac_overrides.json`。沿用四路腿各 40 N·m、轮 4.8 N·m 的执行合同，增加有效蹬地、双腿对称及空中轮底奖励。可用旧 ABI4 Actor 均值初始化，使用新 Critic 和优化器；同版本已有运行仍走完整恢复。此配方仅支持 Isaac 训练与冻结回放。

带速 Jump 接力是独立合同：冻结 Motion050 同世界逼近 → 33D Jump 定时接管 → Motion050 接稳并继续巡航。Jump 输出带站立中心和巡航前馈的绝对目标，跳高与净空在接稳后按全程对称和水平质量计分。580D Critic 包含已观测的姿态峰值；腿电机 40 N·m、轮 4.8 N·m 与硬止挡保留，等效弹簧偏差贯穿两段控制。零额度计划见 `configs/jobs/jump_relay_isaac_prepared.json` 与 [接力配方](docs/JUMP_FIRST_TAKEOFF_RECIPE.md#定时-motion050--jump-接力)。当前支持 Isaac 训练和同合同完整恢复，旧接力需使用原发布源码。

33D 接力另支持 `wheel-leg distill --config CONFIG --dry-run` 检查有界 CPU 补教配方。实跑须绑定 Motion050 和新版物理轨迹中的预计算标签，输出独立的 BC Actor；起跳、接稳和速度仍以同世界闭环实测为准。

接力收腿 PPO 使用 `configs/jobs/jump_relay_tuck_isaac_prepared.json`。真实运行只继承已绑定 BC Actor 的均值网络，新建 585D Critic 和 PPO 状态；课程按正常回合先学收腿、净空和接稳，再扩速和随机化。用 `wheel-leg train --config CONFIG --dry-run --json` 核对预算、动作和来源。

五帧接力 v7 的零额度配方为 `configs/jobs/jump_relay_height_v7_isaac_prepared.json`。它从停存的 v6 Actor 开始，配合新 687D Critic 先练带速高跳，再逐档开放更强的域随机化。接管窗口、接稳评分及旧额度移交见 [v7 带速高跳课程](docs/JUMP_FIRST_TAKEOFF_RECIPE.md#v7-带速高跳课程)。

平地双高度 v8 的零额度配方为 `configs/jobs/jump_relay_whole_height_v8_isaac_prepared.json`。它绑定通过同源 Isaac 对照的 Motion v3 u2900，从 v7 u400 初始化五帧 Actor，采用 850 ms 接管及独立 694D Critic。接稳后按质心增高和首飞的整车最低点峰值结算。配置、门槛及验证范围见 [v8 平地双高度课程](docs/JUMP_FIRST_TAKEOFF_RECIPE.md#v8-平地双高度课程)。

与 Motion／Recovery 对齐的 V4 等效执行可应用 `configs/jobs/jump_v4_pd_only_isaac_overrides.json`：沿实测接触 Isaac 配方使用原 C/FSM、V4 和限矩，送入 V4 的电机请求取补偿前的 PD。此覆盖项不分配更新，旧补偿执行版本的完整 checkpoint 不跨用。

PPO更新、监督round、实际监督优化步和物理子步分别记账。compare未配置物理步数时只读已有开发数据；显式闭环配方按实际物理子步记账。训练候选使用正常PPO窗口，不需要独立评估。历史evaluate入口和证据保留，不构成训练或选模依赖。

最新完整恢复点、各目标候选、selected/pin及真实来源依赖取并集保护。项目级ModelIndex为唯一权威，多消费者分别登记；本轮不清理真实文件。BC latest与selected用途不同。数据域变化时重新计算incumbent开发损失基线，旧best作为历史保留。

`configs/jobs/dual_teacher_offline_import.json`是可审阅配方，真实提交仍因旧142条数据索引中的NPZ缺失而拒绝；dry-run成功不等于数据齐全。换目录必须使用SHA绑定RuntimePaths及显式handoff，不改旧文件。

Stair 单网络电控蒸馏使用 `wheel-leg distill --config configs/jobs/stair_mcu31_distill_local.json --dry-run --json` 核对已绑定的 Teacher、数据和预算。固定权重闭环走同一冻结 Isaac 植物；Student 冻结后用独立留出验证，再用 `wheel-leg export` 发布 PT、ONNX 和 C99 候选。运行、评分和边界见[Stair 电控 Actor](docs/MOTION_DISTILLATION_WORKFLOW.md#stair-电控-actor)。

## 性能观测

显式配置 `diagnostics.performance_measurement=true` 才启用分段计时和计数。公共driver、GenericPPO、ControlledPPO与任务环境共用一次运行的 `Measurement`；默认关闭不触发CUDA或引擎。`performance_seconds`及`performance.jsonl`保留每轮数据，保存轮用`saved_this_update`区分；启动构造单列`initialization_measurement`，不藏入下一轮rollout。

计时是包含子项的墙钟：`performance_parents`／`parents`声明层次，父子不能相加。CUDA外层边界可同步，嵌套子项默认仅`cpu_wall`，不是GPU kernel耗时。`after_save_total`包含候选与必要重建，不能当成候选登记耗时；领域分别记录候选、关闭、构造、首次reset/readback和编译。`count(name, amount, reason=...)`只收已知主机数字，不为统计回读设备张量；按update输出小摘要。真实GPU细分与吞吐由任务owner在后续安全窗口验证。

## 目录

| 路径 | 内容 |
|---|---|
| `src/native_stand/` | 新架构：`cli`、`experiments`、`tasks`、`learning`、`simulation`、`artifacts`、`integrations` |
| `src/native_stand/command_v6`、`students`、`recovery`、`world_model` | 冻结的历史实现；活动训练与历史证据按其运行，不作为新入口 |
| `configs/jobs/` | 新配方（preset加显式覆盖） |
| `configs/experiments/` | 历史实验spec与预算账本，只读 |
| `scripts/` | 离线分析与确有用途的一次性工具 |
| `tests/` | CPU契约与工程行为测试 |
| `runs/`、`isolated/`、`artifacts/` | 运行、隔离实验与评估证据，原路径保留 |
| `deployment_protocol/` | 按模型身份组织的协议与导出包 |

## 接下来读什么

- 当前任务、负责人与证据入口：`STATUS.md`
- 模块职责与依赖方向：`ARCHITECTURE.md`
- 协作规则与物理约定：`AGENTS.md`
- 已结项迁移的冻结范围与历史证据：`docs/MIGRATION_20261105.md`

## 验证与云端

冻结验收命令、源码SHA与结果在 `artifacts/integration_final/performance_delivery.json`，数据根归档为 `integration/performance_observability/b60f0d7`；运行证据不随Git clone提供。新开发按AGENTS、ARCHITECTURE与PR模板交付：`python scripts/check_architecture.py --base refactor-migration-v1`；无参数仍只检查正式源码。CI使用Ruff0.8.4并取得完整历史/tag，范围见 `.github/workflows/cpu.yml`。当前没有remote或required checks，不能声称平台已强制阻止合并。

云端包与运行收据绑定各自源码版本；Motion已有owner管理的远端运行，不能继续以旧“尚未启动”快照代表当前事实，也不能将其结果外推Recovery/Jump。新任务按实际持久盘、镜像、GPU映射和授权准备；保留PhysX与镜像LD_LIBRARY_PATH。ORT、ARM、实机及各后端能力以对应证据为准；ONNX reference evaluator不能替代它们。本轮治理不连接远端或操作训练。

## 实时跨引擎诊断协议

`wheel-leg sim2sim --config PROTOCOL.json --output RESULT.json --dry-run`只列计划。实际运行必须另有明确物理步预算；本次集成只使用脚本I/O。`version=sim2sim_live_protocol_v1`声明model(path/SHA/inference_spec)、input_contract、output_contract、scene、command、initial_state、timing(physics_ms/policy_ms)、V4、motor_caps、scoring_window_s、steps与两个backends。每端点声明adapter(collection或mujoco_playback)、engine、integration、contact_sampling；collection用config，播放器用run/checkpoint。当前顺序单环境，拒绝资源/条件不符；可显式设wall_s与max_output_bytes。collection配置若用worker_atexit延迟关闭则拒绝，避免下一引擎与旧App重叠。

采集factory必须实现configure_diagnostic(protocol)实际条件读回及step.extras.diagnostic的q/dq/motor/NET/state。每步terminated/truncated、actual_physics_steps与故障如实保留；短步故障不按10ms计费。输出包含有SHA的统一NPZ、实际读回及诊断JSON，不宣称PhysX/MuJoCo等价。timing采用physics_ms／PD_ms／policy_ms、actor_packet_ms／actor_leg_packet_ms、target_ms、wheel_transport_ms／wheel_tau_ms；初态声明kind=model_bound_reset和seed，实际初态另记录。MuJoCo侧只支持已声明平地，rough拒绝；V4逐端核对同一SHA。两引擎严格先close再创建下一引擎，没有Popen或独立监督生命周期。未知后端或未提供实际读回时在执行前拒绝；支持范围以实际adapter为准。

`sim2sim_live_protocol_v1`的诊断支持范围如下。播放器或训练后端可用，不等于该任务已提供该双后端协议的诊断适配。此门禁不限制普通collection、普通播放、确定性推理或合法recorded信号诊断。独立的`recovery_motion_handoff_v1`沿本页Recovery→015 Motion说明执行自己的有界同世界交接协议，不据此授予双后端资格。

| 任务 | collection端点 | MuJoCo playback端点 |
| --- | --- | --- |
| Motion | production Motion，单环境，Critic877/881；其他版本在dry-run拒绝 | 单环境、绑定平地；转发显式`path_mapping`及`solver_profile`，保留资产/求解器身份 |
| Recovery | 尚无诊断条件及状态读回适配，拒绝 | 尚无sim2sim任务结束与状态适配，拒绝 |
| Jump | 尚无诊断条件及状态读回适配，拒绝 | 尚无sim2sim任务结束与状态适配，拒绝 |

live结果绑定开始时实际加载的Actor与源码/协议身份，结束重放复用该Actor；不重新加载可能被替换的模型路径。NPZ保留实际子步、区间起止、control_owner、Student mean、采用目标、命令和终止标记，已提供的请求目标/PD/previous同时保留，缺项显式列出。owner=0为Student、1为Teacher、2为初始化；非Student的实际raw未提供时记UNKNOWN，不用影子mean冒充执行动作。指标仅统计Student有效区间，实际活动时间与Student评分时间分别报告；提前终止、短步和工程错误保留部分轨迹，不补足请求窗口。历史recorded轨迹缺owner时只可读回原始统计，覆盖结论为UNKNOWN。`COMPLETE`只表示诊断窗口覆盖，不授予任务能力；MuJoCo播放器无领域成功/失败判定时明确UNKNOWN。两后端原生state布局在actual_conditions中分别说明，不直接宣称坐标、接触或物理等价。当前采样为策略步末，不能作为1kHz承重或10–40Hz振荡认证。`steps`、`wall_s`及`max_output_bytes`沿既有协议逐端点约束；诊断不参与PPO课程晋级。

115D Jump 平地接力使用独立的 `jump_relay_flat_sim2sim_v1`。配置声明 `relay_inputs={path,sha256}`，引用两套 Actor 的 `playback_inputs.json`；`engines` 选一端或按 `mujoco, isaac` 顺序选择两端，`speeds_m_s` 最多三档（0–2 m/s），固定 yaw=0、高度命令 0.34 m。`ramp_ms`、`trigger_ms`、`steps_per_case` 按 10 ms 对齐；例如 v7 可用 250、1800、3900，在按冻结合同回交后保留至少 1200 ms。`limits` 明确 `integration_steps`、`wall_s` 和 `storage_bytes`。`--output` 指向数据盘新目录，`--dry-run` 不创建目录或启动引擎。

该协议要求播放器为所选后端、场景和求解器声明 `jump_relay_flat_readback_v1`，无读回的组合在 dry-run 拒绝。MuJoCo 默认 `closure_contact_tight_v1`；`mujoco_solver=relay_flat_contact_halfmm_v1` 为显式平地对照，采用 0.5 mm 主轮/导轮接触预留、椭圆摩擦锥和 2 ms 膝止挡约束，不改原膝角限位。旧 `relay_contact_stop_guard_v1` 保留 4 mm 对照。平地诊断关闭 MuJoCo 额外自碰撞配对，按原生几何净空、闭链残差和弹簧行程守门，并记录生效参数。输出保留逐档的实际步数、控制权和部分 NPZ；1 ms 轨迹含接触、几何、采用目标、力矩和外载，10 ms 轨迹分开保存 Motion/Jump 实际推理的观测与 raw mean。`COMPLETE` 表示采集完整，`task_outcome` 仍为 `UNKNOWN`，能力须用模型来源对应的 Jump 判据评分。各端声明实际接触和净空定义；该对照不代表 Isaac TGS 与 MuJoCo 求解等价。

高速下蹲后重新接地可显式对照 `mujoco_solver=relay_flat_recontact_damped_2mm_v1`：仅主轮使用 2 mm 接触预留，地面与主轮 `solref=(0.002, 1.2)`，膝止挡时间常数 2 ms。导轮几何与预留、原摩擦锥、1/5/10 ms 时钟、关节行程和 1 mm 穿透门槛保持。该配置只适用于源平地，不作为 RM 地图、默认播放或实机物理配置。

## 故障与恢复操作

完整优化成功先按真实更新计费；任务后处理完成后才是可补存完整状态边界。rollout/后处理失败不发布当前半完成状态；保存失败不重试覆盖最后有效点。清理异常不得掩盖原始工程故障。若最新有效模型早于已耗额度，普通resume继续拒绝计数不符，需显式的新attempt/分支交接记录模型进度与已耗差异，不退款、不补造缺失更新。旧失败run和账本只读保留。

## 可搬迁包与云端操作

先冻结当前源码SHA并完成对应CPU回归，再执行`wheel-leg cloud-plan --config CONFIG.json --manifest MANIFEST.json --archive BUNDLE.tar`。依赖只沿SHA引用有限展开；缺失/冲突拒绝打包，内容去重，失败保留旧包。Recovery已在旧owner空间边界自然停止，准备包仍不构成正式handoff或接续授权。显式有效依赖可用`--reference PATH SHA256 ROLE`逐条加入；失效旧候选保留为UNAVAILABLE证据，不得改SHA冒充原候选。

在已确认持久盘解包后，按manifest逐条生成`runtime_path_mapping_v1.files`，将每个原path映射到解包根/archive_path；候选源码旧根可用prefixes映射。派生配置只加入assets.path_mapping(path/SHA)、实际source_root和执行资源，不改原始文件。GPU UUID、CUDA映射、输出runs-root与缓存必须按新机器实际填写，不照抄本机授权。保留指定IsaacSim6.2/IsaacLab3镜像、PhysX、uv及LD_LIBRARY_PATH。顺序为环境身份→持久盘/依赖SHA→dry-run→单链有界工程运行→保存恢复→分段计时；本侧不连接、上传或启动。

## Motion原Student050 PPO接续

新作业复用`wheel-leg train`→owner/worker→生产Motion adapter→受控PPO。原Student SHA `258aae9d904fc3718ddc7938a556c523ff75228a0a7f2707f72b2162d9930d98`是唯一Actor来源；其原支撑中心原样绑定，不采用短补教实验Student或新0.24m中心。正式配方`configs/jobs/motion_original_student050_ppo10000.json`使用preset加显式覆盖。

`wide_actor_admission`与`branch_initialization`引用同一内容绑定记录，明确Actor/输出合同、课程、新授权、旧结算和唯一run分配；不复制生命周期。Actor-only不导入旧Critic、BC Adam、旧RNG或旧课程确认；新建881D Critic、双Adam和课程，先50次Critic-only warmup并计入在线额度。输入不变，探索腿.02rad/轮2rad/s对应raw std .04/.025。来源KL使用同合同冻结Actor和train-only bank，bank不进入PPO rollout/GAE；rough、新DR、事件和新转弯不套旧名义标签。完整PPO保存含双Adam、RNG、warmup、冻结Teacher、bank游标和课程；同run恢复不再执行Actor初始化或重复warmup。

新授权10000次在线更新、训练墙钟不限，旧累计9519次与BC104轮保留、旧7219余额退役。smoke和formal共用该授权分配；真实消耗以run预算为准。GPU由用户开启并通知后核对实际UUID/显存/共享资源，再使用数据根`motion_wide050_ppo_ready_20261115/START.txt`中的唯一正式命令。先`wheel-leg train --config CONFIG --dry-run --json`审阅；必须显式`--run-id`匹配分配，不能因看板未显示重新train。已有run改用公共inspect/resume；不新增watcher或自动GPU探测。

## 录制视频与位姿回放

`wheel-leg record` 输出 H.264 MP4 和同名 `.mp4.json` 收据。离线渲染使用原 USD 的刚体网格和真实位姿，不启动仿真或 GPU；需要 Mesa EGL、带 libx264 的 FFmpeg 和 Python 的 `video` 依赖（`pip install -e '.[video]'`）。已有 Isaac SDK 环境可使用其 `pxr`，无需再安装 USD。

```bash
# 将已有采集重新编码；默认使用 trace.npz 同目录的 capture.json。
wheel-leg record --trace CAPTURE/trace.npz --output VIDEO.mp4 --speed 0.5

# 固定 Isaac Jump 模型，新建一个环境录一个回合，最多 600 个策略步。
wheel-leg record --run RUN --checkpoint checkpoints/model_update_375.pt \
  --course-level 2 --steps 500 --output JUMP.mp4
```

checkpoint 入口需要已发布的 Isaac CUDA Jump 运行、对应 SDK 和原 GPU 资源门；默认用 Actor 均值及原最低完整档，`--sample-seed` 可复现原 Normal 分布采样。`--checkpoint-sha256` 可显式锁定模型。实际采集由该 run 的冻结源码和原 Isaac 工厂执行，位姿和终止信息保存在 `JUMP.capture/`。指定 `--dry-run --json` 只核对计划，既不写目录也不开引擎。路径搬迁使用原 RuntimePaths（`--path-mapping`），录像写到训练 run 外的新路径。

Motion／Stair 的录制可复用 `--trace`；由各自的 MuJoCo／Isaac 后端提供实际位姿。NPZ 包含递增的物理 `ticks[N]`、刚体名 `body_names[B]`、世界坐标 `body_position_m[N,B,3]`、`body_quaternion_xyzw[N,B,4]`；`capture.json` 声明 `version="wheel_leg_pose_capture_v1"`、`task`、`trace_sha256`、`pose_quaternion_order="xyzw"`、`physics_dt_s`、`original_usd={path,sha256}`。默认根名 `robot`、地面高度 0；可用 `root_body`、`ground_z_m`，并以同坐标系 `scene_boxes=[{center_m,size_m},...]` 表达实际台阶。支持三角化刚体视觉网格和已有 Jump 轨迹格式。输出 `--fps`、`--speed`、`--camera side|follow` 只改变显示；保留采集的最后一帧。录像不作为模型能力认证。

## Stair 手动两级台阶播放

`wheel-leg play --stair-pin PIN.json --panel-port 8765 --telemetry-dir NEW_DIR` 以暂停、零杆启动 MuJoCo。使用 `WHEEL_LEG_DATA_ROOT` 下已验证的 vM1 模型和原 V4，并从 `pin.json` 只读核对 Stair v10 u4200 与 Motion v3 u2900 的 SHA、run 和 Actor 合同。场景为两个真实 20 cm 碰撞台阶，首踏面 0.50 m；不需要指定 `--checkpoint` 或 `--run`。`--dry-run` 可查看解析结果，不开端口、不写遥测。

网页点「继续」，拖动控杆或启用键盘后用 W/S 前后、A/D 转向（方向键同义）。松杆归零；空格暂停／继续，Esc 清杆并暂停，R 重生。首次主轮触到第一立面才接管。撞到第二立面会记录，仍须满足原 50 ms 双主轮承重门才交回 Motion。交回首包为 `[0,0,0.25]`，旧杆量清零。

网页顶部和 MuJoCo 画面显示 V4 最后实际采用的模型。「直接切到 Motion」与「直接切到 Stair」会锁定所选模型，下一策略包按原 5 ms 目标运输采用，不等待触阶或承重，也不执行自动交棒的 30 ms 插值。切回 Motion 的首包仍为 `[0,0,0.25]`。直切不 reset、不计台阶完成；暂停时可以排队，继续后才采用。「恢复自动」从当前模型重新按自动门工作；R 重置为自动模式。

交回后手动倒离第二立面并对正。后轮最小余量进入 5–8 cm、杆量回中且低姿双轮站稳后，点击「抬升到 0.40 m」或按 H。500 ms 指令斜坡结束后，重新前推，下一次真实主轮触第二立面才触发第二阶 Stair。页面显示实际采用的策略、速度、机体高度、相对台阶法线的航向及距首棱后轮最小余量。使用新的 `--telemetry-dir` 时保存 `session.json`、碰撞/交棒 `events.jsonl` 和 50 Hz `telemetry.jsonl`；关闭播放器时写 `closed.json`。其余网页模式仍默认不写盘。

## Motion MuJoCo网页交互播放

固定Actor承重与腿包络对照使用`wheel-leg diagnose --config PROTOCOL.json --dry-run --json`检查，再去掉`--dry-run`执行有界headless诊断。协议版本为`motion_support_probe_v1`，必须显式声明`run`、`checkpoint`、`checkpoint_sha256`、`path_mapping`、`solver_profile`、新建`output`、`wall_s`（最多1800秒）、`max_output_bytes`（最多512MiB）及`cases`。每个case给出唯一`name`、`height_m`（0.20～0.40）、`vx_mps`、`yaw_rad_s`、`leg_scale_rad`（0.15/0.30/0.50）、`duration_s`（15～40）及`mapping=rescale_source_raw`；可选`center_delta_rad`是四腿偏移。复用原播放器物理循环及高度优先命令，输出原始目标、实际目标和承重统计。放大旧Actor raw是诊断干预，不可当作兼容迁移或已通过的新模型；MuJoCo结果不等同PhysX能力。

最多64个case；`terrain_map=true`允许case声明`spawn=flat`或四种H1名称，使用既有单地图reset。轨迹含每个策略动作真正采用的前动作`observation`，可按完整回合进入公共蒸馏数据流程。

低高度中心研究可显式给`center_delta_start_height_m`（高于该case目标且不超过0.40m）：四腿`center_delta_rad`从该命令高度开始线性增至目标高度处的完整偏移，初始高站姿不施加偏移。这是声明的开环诊断干预，不是自动补偿或已训练能力；省略该字段仍是全程固定偏移。

Motion的`motion_multiheight020_support_center_050_80_v1`是独立±0.50rad/±80rad/s输出合同，输入归一化和原分段支撑中心保持。经`wheel-leg distill --config CONFIG --dry-run`审阅、去掉`--dry-run`提交公共监督配方；配方的Teacher/Student分别声明自身`motion_contract`标签变换，先还原物理目标再反解Student标签。越包络拒绝，不能直接放大旧raw。BC候选可通过同一`wheel-leg play`及部署导出消费；完整BC恢复使用原run的`resume`。050合同的Isaac PPO仅接受显式`wide_actor_admission`绑定的BC Actor初始化，或同run完整PPO恢复；不能将Actor候选或BC状态当成完整PPO恢复点。模仿误差与闭环能力必须分别验证。

低高度受载补教可显式声明Teacher标签`kind=motion_support_teacher`、原`contract`和`support_shift`。后者字段为`version=motion_height_support_teacher_v1`、递增`height_m`（覆盖0.20～0.40m）、每节点四腿`offset_rad`（镜像、绝对值≤0.35rad）和`evidence_sha256`。Teacher先按原合同解码，再加偏移；Student仍使用`motion_contract`反解。采集Teacher时，在有界诊断协议声明同一`teacher_support_shift`，轮目标不变；Student播放/采集必须省略此字段，避免重复施加。受载示范与真实模型能力分别记录，不把工程偏移当作Student已学会。

可复用配方为`configs/jobs/motion_low_support_reteach_bc16.json`（preset加显式覆盖）：绑定本机数据根中的Teacher、完整episode划分数据、上一块Actor及输出合同SHA，每块16轮BC、新Adam；先`wheel-leg distill --config configs/jobs/motion_low_support_reteach_bc16.json --dry-run --json`审阅。它是已完成第3块的复现实验配方，不是继续执行指令，也不刷新PPO额度。后续补教须使用新的训练数据/版本；开发及留出不能回流本候选训练。

转弯支撑与0.24m短补教配方为`configs/jobs/motion_turn_height_short_bc12.json`，复用同一监督入口及已有conditions路由。各冻结Teacher按自身输出合同生成物理标签；Teacher选择依据仅来自训练条件，路由不进入Student执行。该配方绑定既有数据与Actor SHA，是单块12轮BC复现配置，不自动开启PPO或刷新额度；新数据补教需新run，既有开发/留出保持独立。

正式链为 `wheel-leg play` → `simulation.playback.plan/create_player/run_loop` →
`MotionPlayer` → 公共推理factory、共享C编码/解码/PD及`PlaybackExecution`完整V4。
网页仅复用已有`students.motion_panel.Plan`锁与HTTP命令/遥测服务，不创建第二个物理循环。
Motion／Recovery播放器只接受轮限矩4.8 N·m，旧轮限矩合同明确拒绝，不静默覆盖。

Motion 下阶模型（例如 r2 u800）可显式选择 `--scene downhill10`：

```bash
wheel-leg play --checkpoint CHECKPOINT --scene downhill10 --panel-port 8765 --no-save
```

从 checkpoint 的来源 run 核对下阶场景、Actor、动作和 V4 合同；使用数据根中的 vM1。
每级落差 0.20 m、踏面 0.30 m，出生时车头朝向首棱，距首棱 1.10 m。
使用网页时默认暂停、零杆；点击「继续」后用控杆或启用键盘，R 回到顶部。
网页是唯一命令来源，断开可能保持最后命令，退出前请暂停。
`--headless --steps 20 --no-save` 可替换网页参数做有界启动检查；MuJoCo 手动播放不构成 Isaac 或实机能力验证。

Jump v7 u400 使用 `history/jump_relay_v7_u400_sim2sim_handoff_20261128/playback_inputs.json`，模型SHA为 `413d1062…`，不同于v6 u400的`4d1f72a7…`。v7从冻结合同读取800ms接管时间；不能按同115D沿用v6的700ms。平地可视化选择 `--scene source`；显式 `--solver-profile relay_contact_stop_guard_v1`复用sim2sim原型的主轮／导轮4mm margin与膝止挡2ms solref，其余沿closure_contact_tight_v1，不声称与Isaac等价或模型通过全部门槛。名义profile保留，guard不默认启用。

115D Jump 接力通过同一 `play` 入口，显式提供 `--relay-inputs HANDOFF/playback_inputs.json`，默认同样使用MuJoCo及RM地图；`--scene source`改用平地，`--engine isaac --scene source`选择原生Isaac参考。它消费已核验的 Jump Actor 与冻结 Motion050，按显式输入／动作合同派发，不使用37D ABI4 JumpPlayer，不恢复Critic、优化器、课程或训练预算。Isaac参考为同源原生Plane、机械止挡和TGS128/8；MuJoCo适配复用USD几何、止挡、惯量、完整V4和C电机算式，默认`closure_contact_tight_v1`。MuJoCo闭链与接触求解不能等价为PhysX TGS，两者结果分别记录。

接力每10 ms采集一帧22D实际传感器及已采用目标；五帧齐备后，J上升沿触发Jump。Jump按清单中的700／800／850 ms回切Motion，两次交棒从当时实际目标插值30 ms。物理世界、V4和历史队列不中断；接触力不参与交棒。GUI上下键调整前进命令、左右键调整yaw，空格暂停、R重置。

加 `--panel-port 8765` 后，网页独占输入，启动时暂停。点「继续」，等待读回显示「可触发」，可直接点「跳跃 · J」，或启用网页键盘后按 J。按住不连跳；暂停、Jump 接管或回切插值中的请求不排队。顶部显示当前执行模型，接力提示显示真实历史、剩余接管时间和回切插值时间；计时使用仿真时钟。网页断开可能保持最后运动指令，退出前先停止或暂停。

Jump v8 u1100 与 Motion v3 u2900 平地配对用各自 SHA 绑定的交接清单：

```bash
wheel-leg play --checkpoint CHECKPOINT --relay-inputs PLAYBACK_INPUTS.json \
  --engine mujoco --scene source --solver-profile relay_flat_recontact_damped_2mm_v1 \
  --panel-port 8765 --no-save
```

平地接触配置须显式指定，交互和录制都保留 1 mm 主轮穿透门。默认接触配置和 RM 地图选择保持原样。网页数值速度指令直接采用；需要复现 2 m/s 对照的 250 ms 斜坡时使用 `--relay-capture-protocol`。

```bash
cd /home/kellen/wheel_leg_worktrees/playback
PYTHONPATH=src /home/kellen/anaconda3/envs/issaclab/bin/python -B -m native_stand play \
  --checkpoint /home/kellen/wheel_leg_training_data/history/jump_relay_u400_playback_handoff_20261127/checkpoints/model_update_400.pt \
  --relay-inputs /home/kellen/wheel_leg_training_data/history/jump_relay_u400_playback_handoff_20261127/playback_inputs.json \
  --vx 2.00 --yaw 0 --no-save \
  --headless --steps 60000 --panel-port 8765
```

网页访问`http://127.0.0.1:8765/`，先继续，再启用键盘并按J；保持初始2m/s命令不需要按W。跨机访问须显式指定`--panel-host 本机IP`。MuJoCo GUI去掉headless/steps/panel参数，在实际可用X11会话启动。物理桌面已确认`DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority`；不自动创建显示会话。MuJoCo回调只提供按下事件，原生J的松键沿通过同一X11会话读取，焦点离开后需松键重新按下；Wayland可使用网页键盘。Isaac原生GUI须另加`--engine isaac --scene source`。

平地有界自动回归去掉网页参数，使用`--scene source --steps 4000 --jump-at-ms 1770`；dry-run再追加`--dry-run --json`，不开引擎或端口。`--vx`直接设置命令，不暗加ramp。显式`--capture-dir NEW_DIR`保存该次真实播放的信号和位姿，之后沿原`record --trace NEW_DIR/trace.npz --capture NEW_DIR/capture.json --speed 1 --output VIDEO.mp4`生成1×视频。无capture参数不保存这些数据，网页会话拒绝capture。暂停不推进物理、历史或接力时钟；只有reset重建初态。

要录制平地 sim2sim 的同条件回放，使用 `wheel-leg play --checkpoint CHECKPOINT --relay-capture-protocol PROTOCOL.json --engine isaac|mujoco --scene source --headless --capture-dir NEW_DIR`。协议须为单速度；它绑定斜坡、触发、时序和步数，不能另给 `--vx` 或 `--jump-at-ms`。这是一次独立重放，保存 1 ms 实际刚体位姿与故障前的部分轨迹；`record --trace` 随后只渲染这些位姿。

MuJoCo接力默认 `--robot-visuals collision`，使用轻量机器人外形；`--robot-visuals cad` 才加载绑定 SHA 的 USD 网格和基础色。场地始终显示完整 OBJ，隐藏重复的三角 flex。GPU 用于 OpenGL 渲染，物理碰撞和闭链求解仍在 CPU。MuJoCo GUI 可用 `--viewer-fps 20` 减少画面同步；静态缓存 RM 默认 30 Hz，其余默认 60 Hz。同步短暂卡顿后最多追赶 30 ms，暂停或重置后重新计时；物理、PD 和策略时钟不变。网页「执行与反馈」显示最近活动时间窗的实时倍率（1× = 实时，暂停及重置后暂不显示数字）。结束时 JSON 的 `real_time_factor` 包含所有暂停时间，不含模型构建和窗口初始化。

播放器默认 `--scene rmuc2027`，使用数据根 `assets/terrains/RM/flat_base_v4/` 的 `rmuc_2027.usdc`、`rmuc_2027.mjcf.xml` 和同目录 `rmuc_2027.obj`，三者均按SHA核验。数据根读取 `WHEEL_LEG_DATA_ROOT`，未设置时使用用户目录下 `wheel_leg_training_data`。显式 `--map-assets-dir` 可指向原始几何 `verified_triangle_v2` 或搬迁后的任一版本目录；按已登记的资产指纹识别版本，三个文件须来自同一版本。

MuJoCo保留原始固定三角flex碰撞与几何，替换默认地面，不叠加无限平面；使用原XY坐标，出生高度依据同源三角面射线计算。全RM的115D Jump接力默认从「平台下坡」（13.66, 9.20）m、台面Z约0.720m出生，车头沿场地+Y，向前即可下坡。网页可选择「平地」（1.0, 3.5）m并点击「重置到此区域」回到原起点。其余RM播放器仍从平地出生。机器人与控制时钟沿原合同，不采用地图XML中的2ms时钟。Isaac USD供原生Isaac场景加载；两引擎接触求解不宣称等价，摩擦0.5为地图原占位值。机器人全场通行与跳跃能力尚未验收。

MuJoCo 的两种 RM 地图从原 XY 包围矩形的四边各向外增加 3 m 实体平地，表面为 Z=0.110 m。每块地面同时用于显示、碰撞和高度查询；场内原三角面及高差保留。超过新外缘会暂停，按 R 回到当前出生点，再按空格继续。

两种 RM 地图都可加 `--rm-collision static-cache`。它保留全部三角面和碰撞参数（水平版 376,996 面、原始版 378,634 面）；GUI 只同步积分状态。此模式只支持 MuJoCo 的 RM 场景。Linux 使用 3.8.0 Python 绑定和专用原生库 `3.8.0+wheelleg.rm3`，复用固定场地碰撞树中的机器人包围盒投影。旧库 rm1／rm2 仍可用于相同命令。缺库时启动会报错；dry-run 只检查计划。

本机 rm3 路径为 `$WHEEL_LEG_DATA_ROOT/assets/runtimes/mujoco-3.8.0-rm-static-v3/lib`（数据根未设时用 `$HOME/wheel_leg_training_data`）。把对应目录作为本次命令的 `LD_LIBRARY_PATH`，并加 `--rm-collision static-cache`。网页会话初始暂停，点击「继续」后计时和控制才推进。可将路径切回 `mujoco-3.8.0-rm-static-v2/lib` 使用旧缓存库；完全关闭缓存时去掉专用库环境参数并使用 `--rm-collision original`。

本机用单车小模型时，可在同一启动命令中设置 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`，避免小批量推理与物理线程争抢 CPU。保留 30 Hz 优先保障流速；连接带宽和 CPU 有余量时可用 `--viewer-fps 60` 让物理状态更频繁更新到窗口。用网页实时倍率比较：平台或密集几何附近可能比平地区域慢，NoMachine 的实际帧率还取决于连接。

在同一张 RM 全场地图手动选模，可在 Jump／Motion 配对后加 `--stair-pin` 和 `--recovery-checkpoint`：

```bash
wheel-leg play --checkpoint JUMP.pt --relay-inputs HANDOFF.json --scene rmuc2027 \
  --stair-pin PIN.json --recovery-checkpoint RECOVERY.pt --recovery-sha256 SHA256 \
  --panel-port 8765 --no-save
```

Stair pin 复用固定 v10 u4200，并核对配对中的 Motion 导出源和 pin 中的 v3 u2900 相同。Recovery 使用原 1 ms 完整来源 checkpoint 的 Actor，例如 Recovery u2100；不加载 0.5 ms 的监督部署包。网页「模型切换」可直接选 Motion、Stair 或 Recovery。切换保持姿态、接触和 V4 队列，清空前进和转向指令。Stair 用固定 0.25 m，Recovery 用固定 0.34 m；切回 Motion 后再发运动指令。暂停时可以先选，继续后采用；面板按实际采用的 V4 包显示模型。

Jump 从 Motion 发起，需五帧历史；点击「Jump · J」或启用网页键盘按 J。可在任意合法 Motion 高度指令下发起，不预抬高；Jump 仍使用自身冻结的 0.34 m 输入与动作基准，从实际采用目标开始插值。保留合同接管时间和双向 30 ms 插值，接管和回切期间锁定高度和直切，回切后保留跳前 Motion 高度指令。RM 版 Stair 与 Recovery 共用 Jump 的机器人、膝止挡和场地，不开启两级 Stair 自动门或 Recovery 自动起身后的交回判定。这个入口用于手动测试；原两级场景仍然单独使用 `--stair-pin`。

要改用显式的小模型组合，可将旧 `--stair-pin` 换为 `--relay-models LOCAL_MODELS.json`；Jump 权重和原配对仍由 `--checkpoint`、`--relay-inputs` 指定。清单版本为 `rm_mujoco_relay_models_v1`，`motion` 和 `stair` 各含 `path`、完整 `sha256`、`run: {path, sha256}`，Stair 另填整数 `update`。Motion 必须是相同 31D / 050 解码和 V4 时序的 Actor；dry-run 同时列出实际 Motion 和 Jump 冻结时的 Motion。两者行为不同，原配对成绩不能转给新组合。

清单若含 `stair_c: {path, sha256, variant}`，网页启动和 R 重生默认选「Stair C 自动」，启动时仍暂停。平时由同一个 Motion Actor 驾驶；高度设 0.40 m 并主动给超过 1.20 m/s 的前进指令后，C 可用 IMU、编码器和 V4 电机反馈检测触阶。Stair 接管后，C 自动交回仍用原 160/150 ms 支撑窗，保持 `[0, 0, 0.25]` 清杆首包。场景接触只用于显示。可选 `bstar`、`b2-low`、`b2-combined`，归档候选清单由 `path` 指定。

点击「纯 Motion · M」可随时退出 Stair C，包括 Stair 正在接管或回切时。手动回切的首个 Motion 命令为零前速、零转速，目标高度取切换当刻的机体离地高度；超出 Actor 合同则取最近的合法高度，页面并列显示两者。C 因姿态退出时自动走同样的回切，仿真继续，需再点「Stair C 自动」才能重新启用触阶切换。非有限状态、执行故障与越出地图仍会保护。C 自动与 Jump 互斥；切回纯 Motion 后积累五帧再按 J。此入口用于人工播放；两级 vM1 的 B*／B2 评分属于独立 sim2sim 验证。

仅验证组合的定时 Jump 时，可去掉网页参数，使用 `--headless --steps 1500 --jump-at-ms 300 --no-save`；此命令不启动 Stair C 自动。

需要在其他机器重建时，在源码根执行 `PYTHONPATH=src python -B scripts/build_rm_mujoco.py --output NEW_RUNTIME_DIR`（Python 3.12、C 编译器、CMake、Ninja）。工具验证对应上游源码SHA，输出独立库、依赖许可证及清单；已有压缩包可用 `--archives` 离线构建。不要将该库安装到训练环境。

显式 `--scene source` 使用原run场景；`--terrain-map` 改用原H1地图。诊断、sim2sim和训练不继承此交互CLI默认，不改冻结spec或历史执行条件。以下u1500命令显式选择H1：

本机u1500示例（保留数据只读，不导入远端SDK或执行远端环境脚本）：

```bash
cd /home/kellen/wheel_leg_refactor_ws
DISPLAY=:2 XAUTHORITY=/home/kellen/.Xauthority \
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/kellen/anaconda3/envs/issaclab/bin/python -B -m native_stand play \
  --run /home/kellen/wheel_leg_training_data/motion_preservation/20261113_r15_u1500/wheel_leg_motion/runs/2026_11_12__motion_contact_grid_cloud10000_r15_speed \
  --checkpoint checkpoints/model_update_1500.pt \
  --checkpoint-sha256 6f84a7f66f64e7a30ca4cf0b4d5a1f78acaf9f3c9e96fbe12c03756624a543d2 \
  --path-mapping /home/kellen/wheel_leg_training_data/playback/motion_u1500/runtime_paths.json \
  --terrain-map --solver-profile closure_tight_v1 --panel-port 8765 --no-save
```

追加`--dry-run`只做文件身份、合同和计划检查，不开引擎/端口。
`--path-mapping`覆盖的是本次只读执行视图，原run/config/spec及已有RuntimePaths不改。
示例映射是本机材料，其他机器必须重新核验路径/SHA。远端SDK绝对链接不作为MuJoCo依赖。

打开 `http://127.0.0.1:8765`，初始暂停，点击“继续”开始积分。可发送正负vx/yaw和0.20～0.40m高度，查看待采用与策略实际采用命令、
FLU前进/yaw速度、root距实际碰撞面高度、FLU roll/pitch、几何左右双轮接触、关节、raw、执行目标、motor与NET。
接触表示MuJoCo轮—地接触距离≤0，不冒充实机接触传感器或承重认证。缺少的信号显示“不可用”，不补零。
网页数值输入和控杆直接写入；键盘使用下述加减速斜坡。高度越合同拒绝。网页独占运动控制，GUI方向键/切模键无效。
关闭网页不会停止仿真，最后命令保持；先按“停止命令”或“暂停”。“关闭播放器”、关闭MuJoCo窗口或启动终端Ctrl+C均可退出。
网页“停止命令”是vx/yaw归零，并非关闭电机或固定机体位置。

`--terrain-map`是一张16×15m有限碰撞地图，四块原始6×3m H1网格各一块：
平地初始(0,0)，测试带Y=3～9m，四种地形依配置顺序中心X=-6/-2/+2/+6m。
网页“重置到此区域”会将运动命令归零、清空控制历史并reset到该地形入口Y=3.1m；
普通高度/速度修改不reset，手动跨区域不reset。相机跟随机器人，可用MuJoCo鼠标操作旋转和缩放。
地形外周相邻2cm单元接周围平地，原测试网格顶点不改；这是人工测试布局，不是训练时150×9m重复道路。
离开地图或闭链残差>5mm会暂停并显示故障，用户重置后继续，不投影状态、不自动补地面。

四种USD与NPZ分别核验冻结配置SHA。周期化NPZ的`vertices_m`为旧副本；加载实际USD碰撞points/faces与
`height_m`核对后构造MuJoCo高度场。可视几何与碰撞共用此高度场，反馈高度通过该碰撞体的实际垂直射线获得。
MuJoCo高度场三角划分、接触求解和PhysX静态三角网格不宣称等价。
`closure_tight_v1`复用已有显式profile：1ms步长不变，闭链solref=0.002/1、solimp=0.9999/0.9999/0.001/0.5/2，
Newton迭代300；它改变约束柔度，不是硬件标定，接触材质/PD/电机参数不据播放效果拟合。
原默认profile在u1500短步中触发闭链残差门，不能将其失败隐藏为策略认证。

网页播放始终不保存轨迹、视频、数据集、评估结果、模型或文件日志；实时状态仅在进程与网页内存。
`--no-save`也可单独用于headless/键盘播放；临时C编译产物仅在`/dev/shm`并在退出时清理。
不加载训练用Critic/Adam执行优化，不启动训练worker，不写原预算/统计。
本工具为人工交互测试，不因能播放、短步通过或训练窗口统计授予能力认证。

网页默认仅监听127.0.0.1。显式追加`--panel-host 192.168.250.1`可直接供该网段浏览器控制；
`--panel-host 0.0.0.0`同时监听本机与所有IPv4接口，使用前确认访问范围。所有客户端共享一个命令通道，最后命令生效。
本机3006承载HAPI，不占用或替换它；当前已运行的8765转发可继续用，新的直监听实例不能与它同时占用同一地址。
`DISPLAY=:2 XAUTHORITY=/home/kellen/.Xauthority`指独立Openbox X11会话，不是GNOME虚拟工作区。

### 网页键盘与实时曲线

点击“启用键盘控制”，将焦点移出输入框后：W/S或↑/↓前后，A/D或←/→转向，支持组合。
页面设置的是键盘目标速度。按键和网页方向按钮的前进指令按 4 m/s²、转向指令按 4 rad/s² 随仿真时间线性变化。松键逐渐归零，反向经过零；同轴正反同时按下的目标为零。反馈表分别显示目标、斜坡后指令和策略实际采用值。
空格切换暂停／继续，Esc 清杆并暂停，「停止命令」只清杆。R 清杆并回到当前出生点，保留暂停状态；暂停、重生和手动切模都会取消旧斜坡。
Q 降低、E 升高，每按一次变更 1 cm，触及模型的高度范围即停止增减。RM 的 050 Motion 合同支持 0.20–0.40 m；Stair／Recovery 直切用各自固定高度。页面分别显示高度目标、V4 实际采用的指令和机体反馈。M 切 Motion、T 切 Stair、J 请求一次定时 Jump；需加载对应 Actor，连续按住不会重复触发。
输入框、下拉框及Ctrl/Alt/Meta组合不被运动按键抢占；点击“继续”等按钮后可直接使用运动按键。
失焦、切换标签页或关闭键盘控制会释放本页正在按住的方向并尝试发出渐进归零请求；
彻底断网时浏览器无法保证送达，服务器仍保持最后收到的命令，不伪称断网自动停车。
数值/按钮与键盘复用同一串行`/command`请求队列。浏览器只发送目标变化，播放器在现有控制循环中计算斜坡。
曲线最多300点、最近30秒，reset清空；缺失信号留空，不补零，不写浏览器存储或文件。


少量高度训练准备配置：`configs/jobs/motion_height_small_dose_prepared.json`。使用原v3课程将10%总样本分给0.20～0.40m六个离散高度的站立与±0.25m/s平地运动，先变高再运动，55%基础复习保留。准备配置零额度，实际切换需最终完整停止点及剩余额度SHA分配；详情见Motion能力矩阵“少量变高度并行训练”。不新增授权，不把准备配置或高度输出范围称为已掌握能力。

### 训练故障通知

作业可声明 `notifications.enabled=true`、明确的 HAPI Session ID（`target`）和 `when="failed"`。worker 写入 `FAILED` 后发送一次，正常停止及完成不发送。HAPI CLI 由运行机器配置；如使用 `HAPI_CLI_EXECUTABLE`，该程序应支持同一 `ping-peer TARGET --message-file -` 调用。结果记录在对应 attempt 的 `terminal_notification.json`，投递失败不改变训练结果。没有进入 worker 结算的主机关机或强杀不会生成此类通知。

如需在完整保存后通知，可另设 `notifications.checkpoint_updates`（例如 `[200]`），每个更新点也须在 `storage.milestones` 中。公共 driver 在 checkpoint 发布后异步投递一次，结果记入 run 的 `checkpoint_notification_u200.json`；无额外监控进程。

### 只读训练与能力看板

```bash
PYTHONPATH=src python -m native_stand dashboard --root /path/to/runs --dry-run
PYTHONPATH=src python -m native_stand dashboard --root /path/to/runs --port 8765
```

打开 `http://127.0.0.1:8765`。`--root` 可重复，指定单个 run 或直接包含 run 的目录；不是任意文件浏览器。远端可在远端运行同一命令，再自行 SSH 端口转发；本命令不连接远端。默认手动刷新，可显式开启页面内30秒刷新。没有训练控制、评估或删除接口，也不启动 TensorBoard。

状态和消耗读取 run/state/budget；曲线直接读取 JSONL，不要求 events。RUNNING 不代表进程已核验。训练窗口、固定模型评估、实机证据分别显示；缺失值为 UNKNOWN，不生成能力排名。Motion展示已有 maneuver 训练窗口；Jump/Recovery通用状态和曲线可读，领域能力适配暂不支持。固定模型展示已有评估索引并核对SHA；实机适配尚未支持。读取限制为最近2000条指标、100份诊断，每root最多50个run，普通文件读取上限4MiB；大state仅解析前256KiB的完整顶层摘要字段，不宣称整体校验通过；共享索引超限单独报错，不阻塞其他任务；截断边界和读取错误不代表任务失败。不同评分域不直接比较，训练窗口不是保存点的固定成绩。

若已有 TensorBoard 服务，可显式传 `--tensorboard-url http://127.0.0.1:6006` 提供跳转；只检测已有事件目录，不转换、不写入原run。TensorBoard自身使用方式参见[官方文档](https://www.tensorflow.org/tensorboard/get_started)。目标矩阵从现有Motion文档读取；不包含该文档的安装显示不支持。旧诊断缺少明确窗口计数身份时，样本计数显示UNKNOWN，原始值保留在证据中。评分阈值或条件未产出时不猜测，比较显示证据不足。

Tailscale IP入口可用TCP转发：看板增加 `--public-host <本机Tailscale IPv4>`，仍只监听127.0.0.1；管理员显式执行 `sudo tailscale serve --bg --tcp=80 tcp://127.0.0.1:18765` 后，通过该Tailscale IP访问。HTTP Serve按域名路由，不能替代此IP入口。只对tailnet提供服务，不使用Funnel、不开放公网；其他Host仍拒绝。

看板首页优先选择有指标的最近任务，提供中文摘要卡片和奖励、loss、KL、耗时、梯度、优化步数、LR、Torch显存八组SVG曲线；曲线可悬停看原值，缺指标明确留空。完整身份和原始JSON置于折叠证据区，不默认堆放。领域/任务可筛选；训练矩阵默认展示最近窗口。网页改版后刷新整个页面（Ctrl+F5），页面内“刷新数据”只更新产物。

### 远程算力平台只读接入

每次开启都显式传连接资料，没有源码默认地址、端口或密码：

```bash
PYTHONPATH=src python -m native_stand dashboard --root /path/to/local/runs \
  --remote-motion --remote-host HOST --remote-port PORT --remote-user USER \
  --remote-root /explicit/authorized/run --remote-fingerprint SHA256:VERIFIED_FINGERPRINT \
  --remote-password-prompt
```

密码由后端 `getpass` 输入，仅当前进程内存，不在argv、配置、日志或网页中；不传prompt选项时使用现有SSH key/agent。下一次更换服务器或密码，重新启动**看板后端**输入新资料，不涉及训练。网页允许显式编辑host/port/user/已核验指纹；run允许目录仅由后端启动参数指定，不开放任意路径输入。修改连接后旧快照保留并标过期。已有known_hosts严格校验且额外核对ED25519指纹；新端口需先核对主机密钥再登记，绝不自动接受。OpenSSH/pexpect读取固定stdlib探针，不使用SFTP/scp，不安装远端agent；远端需系统python3，不依赖训练Python。

点击“刷新远端快照”才连接；页面普通刷新只读缓存，不持续SSH轮询。采集总时限45秒、传输上限18MiB，文件白名单与SHA校验，最近5份诊断、20份有界评估、JSONL尾部最多2MiB。过大的候选/索引显示读取限制，不下载checkpoint、不自动hash模型。连接拒绝、认证失败、超时、主机身份问题与训练状态分别报告；失败不覆盖上次成功快照。

资源是瞬时快照：GPU整卡/compute进程显存与Torch指标分开；容器CPU配额取cgroup，affinity不是quota；GPU宿主PID不能直接当容器PID。缺启动身份start_ticks时进程保持UNKNOWN。没有启动/停止/恢复/清理/任意远端命令接口。Jump/Recovery远端路径未授权时不接入。

连接地址、端口、用户名和指纹均为本次运行资料，不写死在源码；不能把上一次GPU、PID或机器配额当成当前事实。网页连接资料只保存到当前后端内存，密码变更仍在后端私密重新输入。默认手动采集；可显式开启“页面打开期间每120秒采集远端”，关闭页面即停止，无独立watcher。快照超过300秒标过期；普通本地刷新不触发SSH。已有看板systemd服务不自动存储远端密码，后台自动重启不会凭空恢复凭据。

### 新训练自动出现在看板

不需要另一套登记表。正式 `wheel-leg train` 已写入 `run.json` 和 `startup_handshake.json`，提交JSON现在返回 `dashboard.artifact_root/run/identity_record`，Codex应把该run及其身份交付给用户；看板登记失败不改变训练提交或预算，禁止重复提交训练来修复显示。

本地看板 `--root /authorized/runs` 在每次页面数据刷新时发现直接子目录的新run。远端 `--remote-root` 可以指定单个run，或由用户明确授权的**runs目录**；点击“刷新远端快照”后自动发现直接子run，不递归扫描磁盘、不扫描端口。最多20个run（按产物文件更新时间选择最近项，不作为训练时间轴）、总传输14MiB；资源只采一次。新run继续复用原SSH连接资料与私密凭据，不加载checkpoint。下次更换平台重新配置连接；远端根目录只在后端参数中授权，网页不能自行扩大范围。页面自动刷新默认关闭。

固定Motion同条件复刻诊断使用`wheel-leg diagnose --config PROTOCOL.json [--dry-run]`，协议版本`motion_replication_probe_v1`。它复用现有MuJoCo播放器，显式有限case/墙钟/积分步/输出空间，保留各Actor合同与1ms证据；不改中心、模型或电控。源Actor、公共plant、命令/事件、完整episode角色和评分门槛均须明示，能力结论以逐条件指标为准。

后续正式Motion蒸馏使用`motion_replication_probe_v2`与`motion_vm1_mujoco_v1`参考合同，`plant.motion_vm1_contract`必须显式提供path/SHA。它绑定vM1原MJCF/网格和历史运行时覆盖；Teacher与Student共用MuJoCo参考，1kHz双轮各>2N承重比例严格>60%，目标为复刻Teacher。完整物理定义与传动比见ARCHITECTURE；既有v1冻结证据保留。仅复制原XML柔顺值的`motion_vm1_contact_20261109_v1`是探索对照，不是完整vM1参考。

`wheel-leg export`的policy-core C主机库与对应源码以包内相对身份保存；搬迁后由`artifacts.deployment.control_binding()`解析，不依赖临时构建目录。实际ARM时序/内存与电控验收仍须单独完成。

离线监督使用`runtime.device=cpu`或`cuda:0`，同一`wheel-leg distill → owner/worker → supervision_flow → BC loop`。CUDA保存RNG/设备身份，完整resume沿用原设备；MuJoCo仍是CPU逐回合积分。资源授权与物理GPU UUID在每次正式提交前核验。

当前多Teacher配方使用Teacher的`observation_domain`，版本`motion_observable_teacher_domain_v1`。C0安静、vM1核心、u2200新命令三个角色只读取当前31D并互斥；不会按回合未来用途给相同输入冲突标签。该字段进入监督身份与label_provenance，旧conditions接口保留给原冻结任务。

承重统计使用每步`mj_contactForce`法向力，包含正距离margin接触的求解器承重；额外保存`positive_gap_normal_force_N`供审计。旧触碰布尔值仍表示距离≤0，不能代替承重力。结果记录读回版本与post-step/forward时点；旧统计结果不覆盖，跨版本比较应重评分或重新同条件验证。

学生状态补教可在dataset来源引用中声明`observation_envelope={version:teacher_observation_box_v1,lower:[...],upper:[...]}`。向量长度必须等于输入维度；范围外及无效transition保留为UNKNOWN，监督循环在Teacher查询前跳过。范围由有资格来源和固定余量给出，不能继承Teacher原回合的成功身份。

诊断协议可显式指定`actor_packet_age_ms`为0、20或30；只同时改变Actor物理包与腿包年龄，目标5ms、轮7/11ms和V4保持。缺省使用冻结名义值；结果与每回合initial_state记录实际时序。应力条件分别评分，不能当作全DR或实机人为延迟授权。

历史探索对照`motion_vm1_contact_20261109_v1`仅保留给已冻结的v1消费者：implicitfast/Newton、100/50迭代、接触solref .008/1、2mm margin、闭链solref .008/1。它只复制原XML局部参数，未复现完整vM1运行时配置；新蒸馏配方必须使用上面的v2固定参考，不能继续选它。门槛`support_fraction_comparison=gt`表示严格大于指定比例，当前双轮法向力各>2N的1kHz比例须>0.60；旧0.90协议保持原身份。

## Motion050 自动迭代蒸馏

本仓库main已接入自动工作流，正式入口为 `wheel-leg distill --config configs/jobs/motion050_iterative_auto.json --dry-run --json`。正式提交一次后，原owner/worker自动采集最佳学生状态、补教、比较offline best/latest、保留最佳、停滞审查、冻结最终验收和部署候选导出，无需外部轮询。支持范围、资源约束及停止恢复见[自动蒸馏工作流](docs/MOTION_DISTILLATION_WORKFLOW.md)，模块职责与调用链见[架构](ARCHITECTURE.md#自动迭代蒸馏)。

播放可省略`--run`与`--checkpoint-sha256`：

```bash
wheel-leg play --checkpoint /absolute/path/export/actor.pt --panel-port 8765 --no-save
```

普通checkpoint从祖先`run.json`解析配置；部署Actor从相邻`manifest.json`自动核验Actor和来源SHA、解析来源run。
实际加载再次核验文件身份，并核对输入/输出、PD及执行时序合同；不修改模型文件，不将Actor-only作为完整恢复。
来源缺失或合同不一致明确拒绝，可用显式`--run`补充来源；不按网络维数猜测物理合同。

腿主导低轮速Recovery的新配方、初始化变换、942D Critic、课程和验收边界见[专项说明](docs/RECOVERY_LEG_DRIVEN.md)。先用零额度`configs/jobs/recovery_leg_overlap_prepared.json`执行train dry-run检查；历史执行配方和旧顺序语义保留，不能据此自动启动。使用原六通道确定性物理动作合同，完整起身后接稳0.5秒；不继承旧10秒保持或实机能力认证。

## Recovery监督与部署

`wheel-leg distill --config configs/jobs/recovery2100_mujoco_rise.json --dry-run`核对原XML MuJoCo起身蒸馏计划。
复用公共owner/worker、Teacher路由、episode划分、BC与停止恢复；唯一Teacher为固定SHA的2100，31D学生使用Recovery三次绝对腿目标和轮100×mean。
Isaac初轮和delay DAgger配方保留为历史复现配置。来源、选模与部署边界见[Recovery蒸馏说明](docs/RECOVERY2100_DISTILLATION.md)。

`wheel-leg export --run RUN --checkpoint CHECKPOINT --output PACKAGE --onnx --golden GOLDEN.json`使用SHA绑定NPZ的`states`和显式行号。
Recovery PT/ONNX输出物理目标；`recovery_actor.c/.h`提供mean和一次三次解码，均使用包内共享C源码。主机核对与ARM、实机验证分别记录。

Recovery→015 Motion同世界切换沿`wheel-leg sim2sim`的`recovery_motion_handoff_v1`协议进入；
`configs/jobs/recovery2100_motion015_handoff_posture_fast.json`保留本体感知门的历史配置，可先`--dry-run`核对SHA和预算。
它读取编码器/IMU，不以接触真值控制交接；准备门通过不等于真实承重或硬件放行。
旧tjb及补偿A/B配方仅供历史诊断，完整V4仿真不额外叠加015补偿；实机边界见[执行口径](docs/MOTION_EXECUTION_ALIGNMENT.md)。

Motion050复刻Teacher使用`configs/jobs/motion050_teacher_replication_auto.json`，经`wheel-leg distill`的原owner/worker自动完成三Teacher同条件对照、可见输入路由选择、BC/DAgger、选优及冻结后独立最终检查。固定vM1 MuJoCo，完整111条件均报告，仅同条件路由Teacher合格项进入学生验收；来源缺口不标成功，也不要求学生超越。旧`motion050_full_capability_auto_v2.json`保留其全矩阵绝对验收身份。详见[能力矩阵](docs/MOTION_CAPABILITY_MATRIX.md)及[自动工作流](docs/MOTION_DISTILLATION_WORKFLOW.md)。

当前配方启用自动续教：复用SHA绑定的Teacher开发证据，从显式训练候选Actor继续补教，每块闭环检查完整矩阵；连续未晋级时自动调整失败条件权重与BC配方。严格选中Actor与训练候选分开保存，核心退化不晋级；最终通过才导出。后台推进由同一worker完成，无需人工轮询；资源不足会保存停止，不自动清理旧数据或重提训练。
