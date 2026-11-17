# Jump 首次离地课程与配方

## 当前原地跳版本（2026-11-17）

正式配方为 `configs/jobs/jump_stationary_local4096.json`，经原 `wheel-leg train` → owner/worker → JumpAdapter → 公共PPO driver执行。显式选择 `stationary_supported_attempt_v1`／C配置ID `0x4a050404` 和 `jump_stationary_skill_events_reward_v2`。以下旧尝试配置和初始配方说明保留来源身份，不能代替本节。

- 全阶段每1ms检查**实际水平COM速度范数≤1m/s、机体三轴角速度范数≤1rad/s**。竖直起跳速度独立，不受水平速度上限限制。首次越界是普通任务失败，扣40分、拒绝同帧正事件，并保存首次终态后reset。有限步长可能产生首次越界读数；这是训练任务边界，不是伪造速度读回或实机速度控制保证。
- 保留50ms首请求、C估计双轮支撑、30°姿态及10ms连续确认，C入口角速度改用≤1rad/s的L2范数。没有额外轮速入口门槛：轮缘速度不能替代机体速度。持续惩罚实际高轮速，不修改raw动作、±80rad/s执行保护、PD或40/4.8Nm限矩。
- 新增全阶段持续负项：`-dt*(2*min(vxy²,16)+min(omega²,16)+0.2*min(mean((wheel_dq/(1/0.06))²),16))`。16.667rad/s仅为轮速惩罚的归一化参考，不声称等同无滑移线速度。原slip字段仍沿用轮心正下方采样近似，不能据此宣称倾斜时精确接触点滑移。
- 越界在10ms策略步中途发生时，保留导致这次有限任务失败的Actor样本，不bootstrap；C工程故障的原无效样本规则保留。真实离地、落稳、完整成功及晋级条件不变，不奖励下蹲或仅进入PUSH。
- 从早期完整u1重新初始化：其Actor均值参数与BC60一致，Critic、双Adam、固定std、训练RNG及已完成1次warmup完整继承。物理fresh-reset、课程新generation单独记录。高轮速退化版本和最终u161保持只读；这次模型回退不退还训练额度。
- 4096环境×64步＝262144样本/更新；4 epochs×64 minibatches；Actor/Critic LR为6e-5／9e-5；腿/轮探索std为0.06rad／1rad/s；每100更新保存，墙钟null。原Cylinder＋原生Plane、1/5/10ms、37D Actor和5593D/228字段Critic保持。
- 新10000额度已有19+678+161＝858次消耗，唯一待分配余额9142；加更早3790次后总已耗4648／13790。预算来源取u161正常停止账本，模型来源取早期u1，二者不混用。

新版本显式启用 `cohort_sufficient_statistics_v1`。每次更新消费正常PPO结束回合，按原plant/DR/level/generation和三类候选池保留精确分母、成功、故障、balance贡献及每组最多3条示例；不再把数十万整行复制进checkpoint和共享ModelIndex。每100更新使用相同判据选模，当前累计摘要、游标、待发布窗口均可完整恢复；所有早失败仍计入分母。每更新指标保留，示例不是全量轨迹普查。产物上限3GiB、终态预留512MiB、启动磁盘门4GiB，近期2份与里程碑/引用保护沿用公共机制。

原始接线、失败诊断、完整状态核验和测试收据写数据根 `jump_stationary_20261117/`。128环境1.6秒中全部环境进入PUSH但尚无真实离地，只证明新任务可尝试；4096实测和正式启动状态以同根收据及run账本为准，不由本说明宣布能力通过。

2026-11-16。先完成配方工程准备；随后用户新授本机10000次不限时PPO并要求大并行，采用独立配置4096×64启动。代码在独立worktree `/home/kellen/wheel_leg_jump_first_takeoff_ws`，分支 `jump/first-takeoff-course`。复用已保存的WIP `cbdaedf`，不修改旧run、远端冻结代码、Motion或Recovery。


## 起跳尝试门禁（2026-11-17）

新配置为 `configs/jobs/jump_supported_attempt_local4096.json`，显式选择 `jump_entry_profile=supported_attempt_entry_v1`、共享C配置ID `0x4a050403`。旧配方与原控制配置ID保留，旧run和checkpoint不改写；以下BC60初始化及300ms请求描述是前版来源。新版本完整继承本机旧run的u678 Actor、Critic、双Adam、固定std和训练RNG，物理fresh-reset；旧课程累计计数和RNG保留，开始新generation，旧门禁回合不能证明新门禁成功。

旧u678累计505488个回合发出请求而接受0。对同模型128环境、3200tick的有界接线记录显示：BALANCE中11133个5ms采样，严格接地／姿态／轮速条件同时满足0次；WAIT中63个采样均有双轮支撑、60个姿态合格，但轮速71.7～74.4rad/s，均超过旧6rad/s门槛。所有初始环境到300ms时已进入被动FLIGHT或LAND，旧请求仅允许BALANCE，使请求大多根本发不出来。首次BALANCE→FLIGHT主要对应真实失去轮接触，不能据此指控支撑估计普遍错误。

| 起跳前条件 | 旧配置 | 新尝试配置 |
|---|---|---|
| 请求开始 | 300ms | 50ms |
| 可保留首个请求的阶段 | BALANCE | BALANCE、FLIGHT、LAND、SETTLE |
| 支撑 | C估计双轮接地、滞回及去抖有效 | 保持 |
| 姿态 | gravity_y<-0.98，gyro绝对值之和<0.3rad/s | gravity_y<-cos(30°)，gyro绝对值之和<3rad/s |
| 轮速 | 双轮绝对值均<6rad/s | 无起跳前轮速门槛；物理输出及限矩保持 |
| 连续满足 | 100ms | 请求待处理且连续满足10ms |

这是明确的探索控制版本；零速度命令要求保留，实际漂移允许，不宣称已支持带命令速度跳。空中只有请求被保留，仍须确认双轮支撑才能接受进入PUSH，不在空中凭请求计起跳。每个回合至多接受首个请求。请求、PUSH、C_FLIGHT均不直接领取技能成功奖励；原真实离地5mm／20ms／COM向上速度、apex、落稳与完整成功定义不变。原机械保护、输入有效性、40/4.8Nm限矩、1mm穿入／2mm闭链保护、PUSH1.2s超时和未离地3s期限保持。

同一u678 Actor、相同随机数的128环境对照，新配置128行均得到PUSH尝试，真实离地仍0；这证明门禁接线修复，不是模型能力认证。证据根为数据根 `jump_entry_diagnosis_20261117/`，原始逐行5ms门禁记录为 `old128/gates.npz` 与 `new128/gates.npz`。额外诊断为零PPO，不能推进正式课程或选模。

控制版本同步用于Isaac训练、现有MuJoCo播放器的共享C配置和请求语义，以及CLI部署manifest的 `jump_controller`；MuJoCo/硬件表现不由本机PhysX对照代证。完整恢复严格绑定新控制语义；唯一旧→新迁移必须显式绑定来源checkpoint SHA、执行身份与源／目标语义，完整学习状态继承与物理fresh-reset分别记录。

旧新10000额度已耗19+678=697，余额9303只转移一次；更早3790保留，累计4487／13790，不退款、不刷新。新run仍4096×64、每100保存，正式训练只经统一CLI→owner/worker→公共driver→JumpAdapter。正式run为数据根 `2026_11_17__jump_supported_attempt4096_remaining9303`，首个真实更新28.276秒、u1完整保存；首轮C状态全4096行接受，真实起跳未出现，不能把PUSH采样当离地成绩。具体完整继承、后续消耗与状态以原run及 `jump_entry_diagnosis_20261117/first_update_verified.json` 为准。

## 依据与假设

旧远端u1363已正常 `STOPPED_BOUNDED`，failure=null。历史3790次保留，旧余额6210退役；新授权10000次独立分配，累计上限13790，BC轮数、CPU数学测试与真实PPO额度分开。完整终态checkpoint备份在数据根 `jump_first_takeoff_design_20261116/remote_terminal_model_update_1363.pt`，196267265字节，SHA `01d3e9c6ec855abe803603a8b77a28384dcda2fe1689780b8e682d7aa490d83f`。终态以同目录 `pause_terminal_verified.json` 为准，不按历史STATUS中的RUNNING条目继续提交。

旧配方共出现6个旧门槛离地标记、2个apex标记、0个落稳、0个完整跳跃。这6个标记不表示6次成功跳跃。旧门槛为双轮净空>2mm、无接触4ms、离地起点COM向上速度>0.1m/s及主动控制来源；新门槛更严格，两个计数不能直接比较。

u1000窗口68039回合中61640是 `NO_TAKEOFF`，6393是任务超时，6个旧目标故障；“故障率高”不能解释成同等比例摔倒。本机两环境有界诊断看到反复压伸、COM向上速度峰约0.54/0.48m/s，但双轮没有同时离地；电机峰22～29Nm，没有撞40Nm限矩。诊断原始结果见旧worktree `artifacts/jump_stall_diagnosis_20261116/DIAGNOSIS.md`。本机Isaac6.0.1证据不能冒充远端6.2复验。

当前假设：完整完成之前的结果信号稀疏，且旧训练将腿探索std从0.06rad压缩到约0.03rad，不利于形成新的离地动作。旧势函数的终态抵消符合设计，不能说成奖励算错。新配方以可达到的真实技能事件逐步推进，并保持探索；是否能解决学习停滞，仍需后续有界物理和正常PPO证据，不能由CPU测试证明。

## 控制与初始化

- 独立Jump Actor负责准备、蹬伸、腾空、落地、落稳及自身回到BALANCE。运行时没有Motion专家切换或Teacher控制；Motion只提供此前闭环补教的来源。
- 使用BC60 Actor-only，来源为数据根 `2026_11_15__jump_closed_loop_teaching_v4/exports/BC60_actor_v192/actor.pt`，SHA `871bf6316a0ec44cb342c4f42579928265fb163e4d15775909a58e97d30d9d5e`。其60轮／3060优化步来源在CPU核验中与原fit产物对照；导出本身没有该计数时，按显式作业来源记录保留该注记。它不计入PPO额度，也不导入BC Adam。
- 继承Actor均值，新的Critic、双Adam、RNG与课程。旧u1363完整学习状态保留；新配方不是旧PPO完整resume。
- Actor保持ABI4、37D、2048/1024/512 ELU、raw Normal线性direct输出；腿增益0.5rad、轮增益10rad/s，无tanh、轨迹残差或新增滤波。
- 物理保持原Cylinder＋原生Plane、限矩腿40Nm／轮4.8Nm、物理／PD／Actor周期1/5/10ms，真实共享C/FSM与V4；motor、被动力和NET分路。
- reset仍原0.34m支撑站姿、腿长0.28m。300ms后持续保留跳跃请求，直到共享C安全接受或回合结束；允许直接PUSH，不要求先完成下蹲姿势。C的PUSH超时仍1.2s，未起跳总期限3s，整回合最多6s。

BC60此前短闭环站立与前向表现只作为初始化依据，不代表已会跳，也不代表全部基础运动合格。用户允许平移漂移，当前落稳不要求回到出生位置。

## 课程

每个环境复用 `AdaptiveCourse`，100%主动跳，无被动下落复习。每32个正常PPO结束回合形成一窗；连续两窗成功率≥80%且故障率<5%晋级。连续两窗成功率<40%降一级。旧generation回合可以结算，但不能填充新档窗口；保存恢复保留课程、RNG、计数和来源。

| 档位 | 结束成功条件 | 是否记完整Jump成功 |
|---|---|---|
| 主动离地 | 先有支撑及有接触的PUSH，无外部辅助；双轮均无真实接触、轮缘净空均>5mm持续20ms，离地起点COM向上速度>0.15m/s | 否 |
| 起跳后落稳 | 上述离地＋物理apex＋双轮落稳连续200ms | 否；除非实际同时满足全部完整判据 |
| 完整2cm | 离地后COM增高≥2cm、峰值双轮净空≥5mm、apex、落稳及共享C自身完成 | 是 |
| 完整5cm | 完整判据，增高≥5cm、峰值双轮净空≥2cm | 是 |
| 完整10cm | 完整判据，增高≥10cm、峰值双轮净空≥4cm | 是 |

落稳要求双轮接触、倾角<5°、角速度范数<0.30rad/s、COM竖直速度绝对值<0.10m/s、水平速度范数<0.5m/s、root高度相对0.34m误差<3.5cm。最后一项完成是同一个Jump的C/FSM回到BALANCE，不是切换给Motion。

净空使用实际圆柱支撑函数，接触使用实际轮法向力和原物理读回；不以C_FLIGHT、轮心高度、压伸幅度或支撑估计替代。20ms／5mm使单帧抖动更难被计入，但相比旧4ms／2mm确实更难探索；这是需要后续物理数据检验的设计取舍。

当前37D Actor没有新增目标高度输入。这些高度是逐档最低验收条件，策略可用同一种更高的跳跃满足较低档；本版本不提供按命令选择任意跳高。带速度跳需要后续明确扩展共享C请求条件和课程，本版不混入该任务。

## 奖励与防刷分

所有物理事件每回合只付一次；高度只按已达到最大值的增量支付并封顶。真实事件收益在后续失败时保留，失败另扣分。蹲伏、蹬伸、腿伸长、收腿和站高均不给直接正奖励。

| 项目 | 离地／落稳档 | 完整跳跃档 |
|---|---:|---:|
| 首次真实主动离地 | +6 | +1.5 |
| 离地后高度进度 | 最多+4 | 最多+1 |
| 物理apex，按目标高度比例封顶 | 最多+2 | 最多+0.5 |
| 首次落稳 | +10 | +2.5 |
| 达到高度、净空、apex、落稳及C自身完成 | +42 | +42 |
| 故障／任务超时 | -40 | -40 |
| 时间 | -1/控制秒 | -1/控制秒 |

完整跳跃档的部分事件系数为0.25。该档不足目标高度的低跳即使落稳，也不能领取42分、不能晋级或进入完整Jump候选池。故障、机械越界与事件同帧时拒绝该帧正事件；先前有效事件仍可统计。

保留向上速度势函数 `exp(-0.2*dt)*Phi(next)-Phi(previous)`，仅在有接触的PUSH有效，终态Phi=0；在1ms→10ms聚合时对齐PPO折扣。反复压伸或保持局部姿势不能累计这项收益。它用于提供局部梯度，不能代替真实离地奖励。

按实际PPO折扣核对奖励排序：落稳档失败之前的事件收益最多12；完整档未完成的事件收益最多5.5。6秒末终态扣分的折扣值至少 `40*exp(-0.2*6)=12.0478`，再计负时间成本，因此低跳后拖延、落稳失败或晚故障不能靠折扣把未完成回合刷成正回报。配置入口拒绝破坏这项边界的过长horizon。

姿态、角速度、对称、力矩、目标变化、滑移、冲击峰、行程边缘、落地向下速度和落稳误差继续只扣分。PUSH的力矩／目标变化惩罚沿用0.05松弛系数；空中漂移权重0.05，不强迫回原地。持续成本按实际时长，目标变化与冲击峰按事件／峰值增量计费。

## PPO配方与恢复

| 参数 | 主配方 |
|---|---|
| 并行／rollout | 零额度prepared为2048×64；本机授权配置为4096×64＝262144样本/更新 |
| 优化 | 4 epochs×64 minibatches；Actor/Critic各256优化步/有效更新 |
| Actor LR | 6e-5；另备3e-5对照，其他变量相同 |
| Critic | 512/512/256，LR9e-5；先10次Critic-only更新，计入真实PPO额度 |
| 探索 | 固定物理std：腿0.06rad、轮1rad/s；raw std为0.12/0.1 |
| 分布 | 每10ms独立Normal；log_std冻结、entropy_coef=0 |
| 折扣 | gamma=0.9980019986673331，lambda=0.95 |
| 保存 | 每100更新、终态保存、最近2份及里程碑/候选/引用并集保护 |
| 时间／输出 | 训练墙钟null；产物4GiB上限、512MiB终态预留 |

2048沿用之前远端共享运行规模。新本机4096配置已单独核验GPU UUID、显存、磁盘及4096行真实PhysX；不将本机IsaacSim6.0.1验收外推远端6.2。原prepared仍零额度，不代表可重复启动。

新Critic为 `jump_isaac_skill_execution_critic_v2`，5593D／228字段；新增 `objective` 与 `takeoff_clearance_m`，与所有奖励历史一起进入实际Row/Batch Critic。旧Isaac5591D／226字段和MuJoCo6370D／235字段保持独立。完整恢复检查奖励、课程、分布、Critic、raw语义、双Adam绑定和超参；不静默接受旧5591D状态。学习状态完整恢复与PhysX `fresh_reset` 仍分开表达，不宣称恢复隐藏solver/manifold。

## 正式调用链及验证边界

配方：

- `configs/jobs/jump_first_takeoff_isaac_prepared.json`
- `configs/jobs/jump_first_takeoff_isaac_lr3e5_prepared.json`
- `configs/jobs/jump_first_takeoff_local4096_10000.json`（本机新授权，唯一10000次分配）

前两份均 `formal_updates=0`，仅作准备及对照。统一CLI计划检查：

```bash
PYTHONPATH=src /home/kellen/anaconda3/envs/issaclab/bin/python -B -m native_stand train \
  --config configs/jobs/jump_first_takeoff_isaac_prepared.json --dry-run --json
```

复用 CLI→owner/worker→公共driver→JumpAdapter→IsaacJump→共享PPO。新增 `tasks/jump/skill_course.py` 只负责目标、奖励参数及校验；没有新增trainer、worker创建入口、watcher或独立能力评估。旧奖励/Critic继续服务旧冻结消费者。

`course_success`只推进当前目标，`success`仍表示完整跳跃，三类候选分池。新课程成功可在一个10ms策略步中途发生；该正常有限终态保留为有效PPO样本，终态观测在reset前冻结，失败短步仍保持原排除规则。

CPU验证覆盖奖励排序与实际折扣、无效离地来源、同帧失败、事件幂等、混合目标scalar/device一致性、课程generation、候选分离、实际adapter样本掩码、reset、真实C/V4 Critic、BC60均值继承、固定std优化和完整保存恢复。联合231 passed（47.30s）、补充fullgraph捕获1 passed、公共资产最终39 passed；最终portable2192 passed／31历史skip／10warning（156.79s），架构235文件／0例外，Ruff0.8.4 check和240文件format通过。两份正式CLI dry-run均 `total_updates=0, starts_engine=false, writes=false`。精确命令、结果与源码身份统一保存于数据根 `jump_first_takeoff_design_20261116/`；最终收据为该目录 `recipe_delivery.json`。

以上为配方准备阶段的CPU证据。随后本机授权阶段完成两环境及4096环境各3200tick有界物理门、partial reset及fresh-reset检查；4096随机检查有4297个正常结束回合，原1mm轮穿入／2mm闭链门未触发，PPO为0。正式run `2026_11_16__jump_first_takeoff_local4096_10000` 前12次正常STOPPED_BOUNDED／failure=null，包括10次Critic预热及2次Actor更新；完整u12含双Adam、固定std、训练RNG和4096课程。统一CLI同run完整恢复后，u13真实更新及保存通过，双Adam分别从512／3072增至768／3328、warmup仍10；截至该快照已耗13次、剩9987，长训已接续。所有真实更新计入新10000，旧6210余额不复用。

首12次15001回合中509次满足新主动离地判据，落稳／完整成功仍0，所有行仍第一档；这是正常训练窗口，不能代替固定模型能力证书。两个Actor更新为38.386／49.195秒，首12次中位数37.619秒；不含启动和保存成本。恢复后u13为67.902秒、含首更保存等边界97.700秒，5189回合全部故障、无请求接受或离地；不能用先前509次推断当前Actor稳定能力。运行授权、物理检查、终态及完整保存恢复证据在数据根 `jump_first_takeoff_local4096_20261116/`，恢复实证为 `resume_verified_u13.json`。后续查看正常PPO窗口中的请求接受、离地、课程／完整成功、故障与吞吐，不用loss下降替代技能证据。

## GPU终态与传输

后续性能版本在独立分支 `jump/device-terminal`，复用相同CLI、owner/worker、driver与PPO。CUDA路径在实际首次结束的1ms帧直接编码选中行Actor和完整5593D Critic，终态张量留在GPU；10ms策略步边界合并导出奖励记忆及小型回合元数据，再执行原课程结算和reset。C状态只传输reset选中行，不再每个结束行读回全4096行C/V4；固定物理参数在Critic建立时缓存。CPU参考路径继续供旧消费者与逐字段对照使用。

4096环境、Critic及终态行并行计算；每环境的控制→物理→测量→奖励仍按因果顺序，PPO仍用同策略采样后优化。原每1ms的轮穿入1mm／闭链2mm保护不降频。动态结束索引、安全门、Python课程对象、持久化和账本仍有CPU边界；该版本不宣称整个进程零CPU或零同步。未增加异步旧策略采样、独立trainer、watcher或另一套保存生命周期。依赖登记复用已有 `ModelIndex.register_many`，Jump启动的来源和C依赖各用一次原子批登记。

旧本机run在u19正常保存退出，failure=null；新授权已耗19、余额9981转移给 `configs/jobs/jump_first_takeoff_local4096_device_terminal.json`，不刷新10000。新配置以u19完整学习状态初始化，Actor、Critic、双Adam、固定std、训练RNG及课程恢复，物理仍fresh-reset；网络、PPO、奖励、控制、物理和并行规模与前版一致。旧run及原失败证据保持，新版证据在数据根 `jump_device_terminal_20261116/`。

4096环境×64步的同动作有界对照，两版均8306个结束回合，采样墙钟72.845→28.100秒，约2.59倍；该数字不含PPO优化及保存，也不是固定模型能力成绩。验证后按用户要求停止追加测速，直接进入剩余额度的正式长训。

新run `2026_11_16__jump_first_takeoff_device4096_remaining9981` 已在本机GPU长训RUNNING／failure=null，无attempt更新上限。首两次真实PPO更新为29.957／31.220秒，首次含完整保存等边界59.164秒；完整u1核验Actor／Critic双Adam连续、std及4096课程保留、warmup仍10。工程接续通过，首两次回合仍全部故障、完整Jump能力尚未建立。后续按每100更新保存，并保留原物理门与空间边界；不反复启动测速。
