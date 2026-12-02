# Motion050 自动迭代蒸馏

正式入口仍为 `wheel-leg distill`。`supervision.iteration` 启用已有 owner/worker 内的自动流程，不另起 supervisor、watcher 或日期 trainer。提交完成一次启动握手后即可退出终端；推进任务不依赖人或 Codex 查询状态。

本流程支持 Motion `31→256→128→64→6`、050输出合同及原u2200支撑中心。固定物理参考为 `motion_vm1_mujoco_v1`，完整V4、腿PD40/2、轮Kv0.2、腿40/轮4.8Nm。仿真保留已声明的20/5/7/11ms时序，不叠实机弹簧软件补偿。实机适配另行验收。

完整目标见[Motion能力矩阵](MOTION_CAPABILITY_MATRIX.md)：保留0.34m直线速度、水平/镜像及原地自转门槛，增加云台跟随航向微调下的抗横滚验收；行进转弯以水平姿态实测速度/yaw上限。新配方须逐项接入覆盖、评分和选模，本文模板与历史run仍使用各自冻结的case与判据。

## 启动

本机完整配方为 `configs/jobs/motion050_iterative_auto.json`。它从已经验收的Actor `c21d66a2…546c87d` 初始化，保留原合法训练数据和Teacher锚，使用新的开发/最终seed。启动新版本不会回灌原最终验收集。该配方是新任务模板，本次自动化实现不等于已重新执行56场景全量长任务。

```bash
cd /home/kellen/wheel_leg_refactor_ws
export PYTHONPATH=src
PY=/home/kellen/anaconda3/envs/issaclab/bin/python
"$PY" -B -m native_stand distill \
  --config configs/jobs/motion050_iterative_auto.json \
  --dry-run --json

# 首次启动，只提交一次；run-id必须尚不存在。
"$PY" -B -m native_stand distill \
  --config configs/jobs/motion050_iterative_auto.json \
  --runs-root /home/kellen/wheel_leg_training_data \
  --run-id motion050_auto_001 --json
```

配置绑定本机GPU UUID。CUDA BC使用逻辑 `cuda:0`，owner按明确UUID设置可见性；设备不符就拒绝，不自动换GPU。CPU运行时显式把 `runtime.device` 改为 `cpu`。迁移机器时先核对持久盘、RuntimePaths、输入SHA、CPU亲和性和GPU UUID，再创建新配置。

CLI回执包含 `run`、`worker_pid`、`startup_handshake.json` 和 `dashboard.artifact_root/run/identity_record`。不能因为看板尚未显示而再次提交。

## 自动推进与选优

1. 在固定新开发seed下，同初态、命令、事件、实际solver、V4、PD及延迟运行Teacher和当前最佳学生。Teacher适用范围缺口结束为 `SOURCE_GAP`。
2. 若开发集已经全部通过，直接冻结并进入最终验收；无需为了凑轮数继续训练。
3. 否则，让当前最佳学生独立闭环采集新的train seed。保留实际前动作31D、真实dq和实际previous，按完整episode累计，保留Teacher复习锚。
4. 原Teacher只读取学生真实状态，按当前可见31D互斥路由。观测box外保留UNKNOWN；不查询、不训练，也不继承Teacher原回合成功身份。
5. 复用原 `label→fit→compare` 和唯一BC数学循环。示例每块固定8轮、batch128、学习率1e-4；跨块从最佳Actor建立fresh Adam/RNG，块内停止恢复保留完整Adam/RNG/split。腿/轮物理Huber标尺为0.05rad/10rad/s。
6. 每块分别评估离线最低loss的Actor和完整latest。选择顺序为核心任务、核心保真、新任务、新保真；禁止新增核心任务丢失，同分保留原最佳。离线loss不能单独替换闭环最佳。
7. 未配置续教时，连续两块无改善会写 `plateau_review.json` 并结束为 `PLATEAU_REVIEW`。显式配置 `iteration.continuation` 时，原worker按下文续教合同调整失败条件采样和BC配方，仍不切PPO。
8. 开发集全部通过后，先写不可改选的 `candidate_freeze.json`，再执行至少两个独立最终seed和0/30ms观测年龄应力。最终结果不能回流本候选训练、选点或调门槛。
9. 最终通过后自动导出PT、ONNX、单条输入ONNX、C权重副本、050中心/PD配置头、共享C、真实状态golden和SHA清单。ARM、固件补偿/交接和实机仍标 `NOT_RUN`。

承重按1kHz双轮分别>2N统计，评分窗与整回合均须严格>60%。HF为明确评分窗内去均值矩形FFT 10–40Hz。相对跟踪、全频dq、HF和受扰恢复使用冻结配方门槛。教师自身慢漂和未准入任务分别报告，不要求学生凭蒸馏超越教师。

C权重导出在正式 `artifacts.c_weights` 内按FP32输出行优先W、bias顺序序列化，仅生成现有X-CUBE-AI模板的新副本；绑定原256转换工具的身份和布局，正式源码不反向调用工具脚本。数值核对包括PT/ONNX、C数组回读推理、Torch/C物理解码、PD/限矩、previous编码以及配置头host编译。电控仓库及原模板保持只读。

## 资源、停止与恢复

任务级 `max_blocks=null`、总轮次/墙钟/空间 `null` 表示不限额，实际消耗始终累计。每块仍有有限BC轮次、物理步、墙钟、输出上限和最小可用磁盘。16个CPU MuJoCo子任务各用1个BLAS/OMP线程；大Teacher批量标签及BC用绑定GPU。owner只等待子任务完成事件，不周期查询run文件推进流程。

```bash
# 下面的查询是可选的，不是推进条件。
"$PY" -B -m native_stand inspect \
  --run /home/kellen/wheel_leg_training_data/motion050_auto_001 --json

# 正常停止：已有owner发停止请求，物理子任务和BC在安全边界退出。
"$PY" -B -m native_stand stop \
  --run /home/kellen/wheel_leg_training_data/motion050_auto_001

# 仅对未完成且已经停止的同一run显式续跑；不刷新额度。
"$PY" -B -m native_stand resume \
  --run /home/kellen/wheel_leg_training_data/motion050_auto_001 --json
```

普通停止保留完整BC边界，已完成的诊断不重跑、不重复计费。未完成的物理episode保留原始部分数据，后续使用新attempt身份从合法reset重跑，原已耗步数仍记账。硬杀导致最终物理计数不确定、或已计费轮次没有完整保存时拒绝自动续跑，保留故障供审查；不退款或补造恢复点。任务终态后不允许用最终反馈继续训练同一候选。

无需重新启动的主要产物：

| 位置 | 内容 |
|---|---|
| `state.json`、`budget.json`、`worker.log`、`report.md` | 公共状态、累计消耗、日志、人类报告 |
| `iteration/state.json`、`iteration/summary.json` | 自动流程位置、最佳模型、能力终态 |
| `iteration/block_NNN/` | 数据视图、UNKNOWN准入记录、冻结块配置、完整BC状态、两个候选的选优证据 |
| `iteration/diagnostics/`、`iteration/comparisons/` | 各有界物理attempt、原始轨迹和配对对照 |
| `iteration/candidate_freeze.json`、`iteration/independent_final.json` | 冻结身份及独立最终结果 |
| `evaluations/index.json` | 复用公共独立评估索引，直接供看板与报告消费 |
| `deployment/`、`iteration/deployment_review/` | 正式部署包、C权重、050配置头和真实状态golden |

`COMPLETED` 表示流程执行结束。能力终态另分 `ACCEPTED_LIMITED_MUJOCO`、`NOT_ACCEPTED`、`PLATEAU_REVIEW`、`BLOCK_LIMIT`、`SOURCE_GAP`。只有前者表示规定参考和样本内复刻通过，不代表全DR、Isaac或实机。

## 四象限转弯专项补教

本节为既有内倾补教协议的复现说明。现行水平转弯目标不继承本节的内倾标签、准入或通过成绩。

转弯病例可显式声明 `turn_fidelity.version=motion_signed_bank_v1`。诊断仍使用同一 `motion_replication_probe_v2` 和冻结vM1物理参考，新增检查只作用于声明该合同的病例，旧协议和历史结果不改变。

FLU正roll表示机体上部向几何右倾，准稳态内倾方向是 `-sign(vx命令×yaw命令)`。合同显式设置命令幅值下限、最小内倾角、内倾时间比例、实际行进/yaw方向正确比例、yaw响应增益范围和最小1kHz样本数。零内倾、向外倾、反向行驶或没有实际转向均不能通过。Teacher和Student使用相同门槛，并同时满足原支撑、跟踪、姿态和HF要求；配对比较核对转弯合同完全一致。稳态窗口之外的启动和突加失败仍按完整回合记录。

专项数据须先检查Teacher在同物理配置下合格，再从当前最佳Student真实状态补教。观测准入box只根据合格的训练回合扩展，不能只扩命令范围而继续用旧box排除全部强转弯，也不能因扩box继承成功身份。保留UNKNOWN与原核心能力锚；完整回合划分train/development/holdout，新最终seed先冻结后评估。新配方仍走原 `distill`→owner/worker→BC/DAgger→配对选优，不增加独立训练入口或部署姿态修正。

自动迭代提交前要求初始数据视图具备完整回合的train/development/holdout三个分区，缺失时在物理采集前拒绝。BC离线holdout与冻结候选后的闭环最终seed是不同数据；二者都不参与梯度训练，闭环最终seed不参与选优。专项补教可先用普通 `label→fit→compare` 配方复用已完成的Student采集，再把闭环验证通过的候选接回自动迭代，避免为修配方重跑同一批物理状态。

当专项补齐需要保留某个已验证学生的旧行为，可显式使用 `motion_turn_retention_domain_v1`。当前可见yaw命令非零且速度／yaw幅值超出声明的旧转弯范围时选扩展Teacher，其余命令选冻结的保真Actor；模型来源、两套decoder和边界均由配方绑定。两个域互斥且覆盖同一输入，一行输出一个Teacher的完整六通道物理目标，不读取场景名、未来命令或实际速度。该路由只服务监督，部署仍是一个31D学生，不引入模式输入。旧协议继续使用原三Teacher路由；两种语义不得混称同一次续跑。

可选损失 `loss.sensitivity.version=motion_local_response_v1` 在真实观测处监督局部响应。label阶段先按原路由和准入确定一个完整Teacher，再对该Teacher的物理标签转回Student合同后计算精确输入方向导数。方向只含gyro、q、dq和实际previous，不扰动重力单位向量、命令或模式位；使用独立固定seed生成，UNKNOWN不查询。Student训练用微小中心差分拟合导数，并沿用腿0.05rad/轮10rad/s的物理标尺；Teacher在真实状态处求导，不执行或标为成功任何虚构物理状态。配置明确权重、方向数、差分步长和Teacher批大小。

方向、导数标签及其合同随原labels数据持久化，完整回合split、Adam/RNG和恢复仍走唯一BC循环。验证采用同一声明的目标损失，最终能力仍以冻结后的真实闭环判定；该选项不改变网络、观测、动作、时序或部署。未启用的旧损失路径保持原语义。

局部响应可直接配置在`supervision.iteration`中，沿用最佳Student采集、label/BC、双候选配对选优、冻结、独立最终和导出。已有`motion050_turn_reteach_v10.json`与`motion050_turn_reteach_v11.json`分别保留v1/v2损失及来源身份；它们是已执行的专项配方，不表示完整能力矩阵覆盖或可重复提交同一run。

新任务的Actor初始化与同run完整BC恢复分开：前者只导入显式选中的Actor，按新配方建立Adam/RNG；后者保留原Adam/RNG/split及全部消耗。CLI只做一次有界启动握手；两块无改善或资源边界触发时，原worker保存、结算并结束，不依赖人或Codex轮询，不自动重启或切PPO。普通非迭代BC配方继续供显式有界监督流程使用。

`motion_local_response_gravity_tangent_v2`在原损失中增加姿态反馈监督：前两个方向是当前重力向量球面的正交切向，剩余方向仍只含gyro、q、dq和实际previous。Teacher在实际观测求切向导数；Student的正负微扰重新投影到原重力向量长度，命令和模式位不变。不监督径向的虚假重力缩放，也不执行这些微扰状态。方向、标签和显式版本沿用原provenance与完整BC恢复协议；v1冻结消费者保持原方向与RNG语义。

专项模型选择、累计消耗及逐轮结果保存在数据根`motion050_turn_reteach_20261117/`的`automation_v10_handoff.json`、`automation_v11_handoff.json`和各run的`iteration/state.json`／`iteration/comparisons/`。已导出开发候选的合同、权重及golden见`motion050_firmware_v5b1r8_17aedf9f_20261117/`；开发通过、完整BC保存、部署包生成和独立能力验收各有独立身份，不能互相授予通过。

宽 Motion Actor（31→2048→1024→512→6）可显式配置 `supervision.iteration.export: {"kind": "actor_initialization"}`。与小模型共用闭环选优和冻结留出，交付已选 Actor 与独立 BC 恢复状态；不调用 256 宽度的 C 部署导出。加载检查可用 `train --dry-run` 配合 `assets.motion_actor_init_preview=true`、`preparation_only=true` 和零 PPO 更新预算。

要求即使开发基线已通过也完成自采样补教时，预先声明 `supervision.iteration.min_blocks`。它不能超过配方上限，保持原选优门与冻结留出顺序；未设置时保留通过后立即冻结的行为。

每块通过 Student 自己闭环采集训练回合，再在当拍实际 31D 观测上重算 Teacher 标签；未命中可见域的状态不参与监督。新的 Student 回合和 Teacher 锚点用逻辑 run、块号与原始轨迹 SHA 区分。同一工况在不同 run 的采样权重各自结算；已冻结视图与恢复点保持原身份。

独立高转速资格探针仍走 `motion_replication_probe_v2`。工况显式声明带符号的 `pure_spin_endpoint_rad_s` 时，限平地 0.34 m、零纵向速度、单方向起转和回零，评分窗须保持该端点。资格探针和通过资格后所用的固定 Actor 采样共用这一工况合同；没有这个字段的普通工况仍限制 ±2 rad/s。不从训练窗口或仅接触过该转速推定标签资格。

CLI `export`保留checkpoint绑定的`inference_spec`数值表示。与run重建的推理合同逐值相同（例如100与100.0）时使用原声明；网络结构、输入归一化、输出包络或中心不同仍拒绝，底层模型SHA及部署包身份检查不放宽。该数值身份处理不修改权重、原合同或完整恢复状态。

## 全能力专项补教

`motion050_full_capability_auto_v2.json`复用本工作流，使用显式`capability`逐场景门槛、累计阶段和vM1纯yaw Teacher；旧`motion050_full_capability_auto.json`保留原实验身份。以v5完整BC提取Actor初始化，保持31D、256、050原中心与物理合同；不是完整恢复旧Adam或重新计费。每块8轮，比较offline best/latest，已通过的核心能力不能被后续学习丢失。失败状态由学生真实闭环产生，混入新train seed Teacher锚；来源box外UNKNOWN不训练。

这111项由配方绑定的cases SHA确定，属于原内倾转弯合同，不能用作现行水平转弯目标的验收集合。基础全过才解锁压弯、再地形、再其他高度；全矩阵冻结后才做两新seed最终与0/30ms全矩阵压力，反馈不回训练。Teacher来源缺口保留并阻止最终接受；自动继续有价值补教，两块停滞结束SOURCE_GAP或PLATEAU_REVIEW。未完成的后续阶段明确UNKNOWN。

正式启动仍是`wheel-leg distill --config configs/jobs/motion050_full_capability_auto_v2.json --runs-root /home/kellen/wheel_leg_training_data --run-id motion050_full_capability_v2 --json`，先加`--dry-run`检查。无需外部launcher、watcher或人工轮询。空间不足自动停止保存，需正式resume；不自动删除旧run。

分阶段配方在补教前先对全部111条件记录Teacher和Student的初始能力矩阵，停滞结束前再次记录全部条件；学习次序与覆盖报告分开，不能让尚未解锁的能力从成绩单中消失。

全能力参考闭环使用与label完全相同的`observable_teacher_router_v1`：每个真实31D选择一个完整Teacher，按它的decoder还原物理目标再表示为Student合同。它仅用于诊断和Teacher锚采集，不进入部署Actor。这样速度斜坡越过路由边界、扰动和地形上的同输入不会被隐藏场景指定另一个Teacher；参考与实际监督不再使用两套Teacher分工。

Teacher资格检查独立于训练：不会靠增加相同监督轮次承诺修复Teacher未会的能力。新路由本身也必须作为闭环参考完整验收。H1引擎保留同一圆柱轮几何、2mm margin与vM1接触solver，地面patch和平面入口均为真实碰撞与mj_ray查询；Teacher地形失败原样保留，不能冒充能力通过。


该全能力配方使用`motion_capability_acceptance_v3`；此版本指冻结评分协议，区别于现行目标矩阵。旧v2评分和冻结run保持原身份。平地稳态roll/pitch各RMS≤3°、峰值≤5°；hip和active镜像误差分别RMS≤0.06rad，不允许合并平均掩盖单项超限。自转的漂移使用引擎实测世界水平面速度范数，全过程（起转、稳态、停转）逐样本≤1m/s；不要求腿对称。直线斜坡按方向及0–0.5/0.5–1/1–2/2–3/3–3.6m/s分段检查MAE≤max(.20m/s,15%该段平均绝对指令)，同时保留全斜坡MAE与峰值误差，不能只评平台或用高速容差掩盖低速。

Teacher职责由同物理参考下的实际来源检查确定：本配方在0.34m零平移命令的站立和普通自转使用vM1，有平移命令或其他高度使用u2200；各自decoder转换为物理目标，不按瞬时实际速度、未来场景或最终成绩切换。保留完整站立锚，增加自转/直线斜坡采样，学生异常状态标签仍UNKNOWN。0.34m核心全部过门后，依次累计加入四象限压弯、四H1及其他高度；未完成全部111条件、独立两新seed和0/30ms完整矩阵不得accepted或自动导出。

当前配方在同一owner内自动推进，16个CPU诊断子任务、GPU标签/BC，每块8轮，保留最佳并评价offline-best/latest-full；两块停滞自动形成SOURCE_GAP或PLATEAU_REVIEW，禁止重复堆BC或自动切PPO。任务总输出、轮次和墙钟预算为null，每个物理子任务与BC块仍有输出/墙钟边界；可用盘低于2GiB时保存后STOPPED_BOUNDED，不自动删除旧run。历史已耗不退款，新域Actor初始化不冒充旧BC完整恢复。

## 复刻合格Teacher能力

当前复刻配方为`configs/jobs/motion050_teacher_replication_auto.json`。后继版本启动命令是`wheel-leg distill --config configs/jobs/motion050_teacher_replication_auto.json --runs-root /home/kellen/wheel_leg_training_data --run-id motion050_teacher_replication_v4 --json`；先用`--dry-run`核对，再只提交一次。已有同名run使用原run的inspect/stop/resume，不再次distill。旧全矩阵配方的绝对门槛和结果不改写。

可选`supervision.iteration.teacher_selection`在原worker内先分别运行vM1、C0和u2200的同条件开发对照，再验证有限组完整闭环路由。资格集覆盖旧失败条件、低至高速、双向自转、推扰、模态与四象限转弯；完整斜坡包含加减速、零速和换向，纯自转包含起转与停转。路由只用Teacher开发结果选定，不读取Student成绩或最终seed。全部源与路由attempt沿用原诊断pool、物理账本和停止恢复；已完成回执不重跑、不重复计费。资格结果与最终选择保存在`iteration/teacher_selection.json`。

`motion_replication_teacher_domain_v3`组合既有三角色：安静零命令可选C0，其余0.34m低速直线及纯自转用vM1，高速、行进转弯及其他高度用u2200。前后速度边界分别显式配置；是否启用安静C0由闭环候选决定。每个候选三域互补，选择只读取当前31D命令、gyro、重力和dq。相同输入不依赖地形名称或未来回合；每行一个完整六通道Teacher，按其decoder转换成Student050物理标签。部署仍为一个256 Actor，路由不进入固件。

`relative_gates.acceptance_scope=teacher_qualified_only_v1`保留完整矩阵与原能力判据。匹配Teacher已过的条件才进入Student晋级、保真及阶段解锁；Teacher未过项逐格保留为来源缺口，Student既不必超越，也不能凭超过Teacher获得该项认证。每次比较至少75%条件须有合格来源，不能用空集或不断缩小覆盖获得通过。补教采集仅使用当前阶段有合格Teacher的条件，保留旧锚及真实Student失败状态，UNKNOWN不作成功标签；来源失败格不会让已合格能力永久卡在前一阶段。

候选冻结后，两个新seed和0/30ms检查仍运行全部条件。每组明确记录其Teacher合格覆盖和来源缺口，合格项必须全部保真通过。最终产物的`ACCEPTED_LIMITED_MUJOCO`仅表示所列合格子集复刻通过；最终JSON及部署manifest的`acceptance_scope`与证据依赖明确限制，不授予Teacher未通过的H1或其他能力。Teacher选择、Student选中Actor、latest完整BC和部署包各自身份保留。

### 自动续教

`iteration.continuation.version=motion_adaptive_reteaching_v1`复用同一Iteration、诊断pool、label阶段和BC数学循环。它同时保存严格选优的`best`和仅供训练的`learner`。显式后继Actor只初始化learner，不继承原Adam，不因新任务抹去旧预算。learner闭环状态用于DAgger；即使它学会自转但丢失某项直线，也不能越过原有核心保留规则替换best或导出。两个候选仍按完整111项闭环打分，训练候选的分数进步可以保留供下一块修复，部署选优继续独立。

本模式从第一块起始终报告并比较全部能力，阶段只用于轮换补教重点。第一块采集全部合格条件，之后只新增best或learner尚未保真的合格条件；累计成功数据继续复习。`reteaching.json`冻结本块Actor、失败集、场景、学习率、轮数和权重，停止恢复不会因中途候选变化而改写采集身份。

样本仍按完整episode固定train/development/holdout。显式`training_weight`在公共label流程转换为`episode_mass_v1`行采样质量；只有train行进入加权抽样，每轮抽样行数保持一轮训练集大小，仍用同一物理单位Huber损失。UNKNOWN不参与梯度；开发及holdout不加权训练。当前配方依次使用8/12/16轮、失败episode质量4/8/12、学习率5e-5/2.5e-5/1.25e-5，其他失败条件取质量平方根，已会条件保留质量1。每两块无晋级自动换档，三个档位后轮换失败能力组，再循环；每块采新train seed。变化和准入证据保存在`adaptation_NNN.json`及各块目录，不修改门槛、物理或Teacher来源。

`max_blocks=null`和`continuation.max_adaptations=null`允许持续补教，直到开发合格项全部保真通过、用户停止、资源边界或工程故障。连续未晋级不再直接结项，也不保证有限时间内达到能力目标。通过开发门槛后仍先冻结、再做独立最终检查；最终失败保留NOT_ACCEPTED，不把最终反馈送回这一候选训练。可用盘低于配方的8GiB下限时正常保存停止，不自动删数据或重新提交。

`iteration.continuation.version=motion_closed_loop_reteaching_v1` 使用相同的双候选流程，直接重跑当前可见路由和两个 Actor 的开发基准。配置只需同合同的 `actor`、`profiles` 和 `max_adaptations`，不导入旧开发结果。每块固定 learner 权重和 train seed，用本轮 learner 的观测重算标签；相对受保护 incumbent 退化的核心格获得额外回合采样权重。learner 的开发进步可以推进下一块，但不能绕过 incumbent 核心保留、冻结及最终留出。人工准入锚的原权重继续保留。

后继任务可以SHA绑定`motion_replication_development_reuse_v1`证据。原run、已结算budget、Teacher资格回执、完整开发比较和物理/评分消费者源码清单必须一致。只复用相同seed/角色/场景/动作/物理/门槛的开发参考；最终seed与0/30ms应力重新独立执行。旧回执保持原identity，新run保存显式来源链；原消耗记录为prior_consumption，复用的物理结果不重新计费。源合同、源码或trace SHA变化立即拒绝复用。这个导入不是完整BC恢复，也不是将旧最终结果改名为开发数据。


对 v5 矩阵的专项 Teacher 可用 `motion_command_regions_v1` 声明当前指令区间，并可限定本拍 IMU 或真实 dq 的范围。多个命中时按已声明的优先次序选择整组六路；全部未命中则拒标。地形、后续命令和 DR 不参与选择。先用同一路由确定性闭环复核，再将其用于 BC／DAgger；部署包中不运行路由。MuJoCo 探针的可选 `transition_checks` 将起停、平台段或进出弯的 1 kHz 姿态和跟踪分开评分，未声明该项的历史协议保留原判定。

`wheel_dq_mean` 是 31D 中第 12、15 列（从 0 开始）还原到 rad/s 后的有符号平均。急刹 Teacher 可同时限定零前速指令、小 yaw 与轮速方向；模型轮速符号以实际编码为准。轮速不用于推定高速度指令。未声明该字段的路由保持原判定。

## Stair 电控 Actor

`stair_atomic_isaac_replay_v1` 经 `wheel-leg diagnose --config PROTOCOL --dry-run --json` 只读核对。实际执行用 SHA 绑定的 Stair Isaac 源码发布、同一个 Motion 接近 Actor 和 20 cm 台阶。每组固定复位编号和课程扰动，逐个比较完整 checkpoint 的首次结束回合；安全终止、越棱、支撑、带速确认、1 秒达成率和承重次序分别记录。排名先看安全和带速完成，再看确认耗时。历史录像与训练窗不参与评分。

`stair_atomic_distill_v1` 经 `wheel-leg distill --config CONFIG --dry-run --json` 检查后提交。原 owner／worker 和公共 `supervision_flow` 负责采样、六路物理标签、BC、DAgger、保存和停止恢复。训练使用单一合格 Teacher。真实学生状态进入补教，超出训练锚的可见输入包络标 UNKNOWN；仅用真实过棱与承重事件给训练行分层采样，这些信息不进入 Actor。按完整回合分区，固定开发比较用来选留最佳；连续停滞或用完配方后冻结最佳，再独立跑最终留出。Teacher 不通过项作为来源缺口，不能由 Student 单独通过抵消。

Actor 为 `31→256→128→64→6`、ELU/Tanh 与固定 0.25 m 三次物理解码。闭环选中 Actor、latest 完整 BC 恢复、PPO Teacher 和固件候选是四种不同身份。`wheel-leg inspect --run RUN --json` 查看已用轮次和恢复点；`wheel-leg resume --run RUN` 继续原账本。结果保存于 `supervision/` 的各阶段、`candidate_freeze.json` 和 `independent_final.json`。

`wheel-leg export --run RUN --checkpoint FROZEN --output PACKAGE --onnx --golden GOLDEN.json` 仅接受冻结 Student 和其独立留出真实观测。包包含 PT、ONNX、C99、FP32 权重与 golden，验证单次解码、限位、实际 previous 与既有 30 ms 交接的首帧。未通过 Isaac 仅作为工程候选。实机触阶、交回 Motion、ARM 实测时延与整机内存单列。可选 `wheel-leg sim2sim` 的 `stair_atomic_mujoco_handoff_v1` 使用原 vM1 播放器和 C Actor 做有界交接开发核对，不继承 Isaac 或硬件成绩。
