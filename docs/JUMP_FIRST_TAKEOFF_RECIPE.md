# Jump 首次离地课程与配方

## 定时 Motion050 ↔ Jump 接力

训练合同 `jump_relay_centered_150_80_v2` 绑定 Gate 2 的 Motion050 导出 Actor 与完整 V4。Motion050 在同一世界按 0–2 m/s 指令巡航，每批在 0.80–1.20 s 间随机触发。Jump 控制 0.70 s，到点交回 Motion050。两次交接都从实际采用目标插值 30 ms，保留 V4 姿态、传感、目标和力矩历史。接触只用于评分、训练终止和 Critic，交接只看时钟。训练接稳窗 1.20 s，最后 0.80 s 内双轮承重比例需超过 60%；横滚、俯仰各在 5° 内及其余姿态和巡航条件至少 95% 达标且最后一帧达标。整批确定不可能接稳时提前结束评分；仍有候选时跑满。更长的 1.90 s 留给独立回放。

Actor 用 Motion 的 31D 加经过时间和归一化进度，Critic 使用 580D 因果布局（含截至当前的四项姿态峰值），两者均为 512/512/256 MLP。Jump 四腿以冻结 Motion050 的 0.34 m 支撑中心为基线，输出相对中心 ±1.5 rad 的绝对目标；两轮以模型坐标下的 `−vx_cmd/0.06` 为前馈，叠加 ±80 rad/s 动作后仍限到 ±80 rad/s。历史目标只作为观测和交接插值起点。实物等效电机仍为腿 ±40、轮 ±4.8 N·m，继续使用原生 Plane、轮和硬止挡。Jump 的等效输入为 C 候选限矩电机量 `final_model_nm - s*comp_model_nm`；Motion 为原 PD-only 限矩量加 `(1-s)*comp_model_nm`。因此两段相对各自名义口径的弹簧偏差一致。气弹簧差量和电机分开施加，且差量同经 V4 延迟；无显式 USD 弹簧。

每次真实首次飞行按纪录增长给少量稠密分，含蹬地与离地在内，总正过程分低于 4。下降时或交接前最后 150 ms 停止收腿奖励，已离地的机器人在准备落地时向双轮净空 ≤5 cm、俯仰和横滚 ≤5°、腿长 28–32 cm 的姿态靠拢。Jump 接管全程按腿长差 25 mm、摆角差 0.15 rad、横滚 5°、俯仰 8° 计算对称和水平成本，另抑制机体系俯仰与横滚角速度；左右动作仍独立。加上速度和交接姿态成本，0.70 s 内总过程扣分最多 9.31。早摔结算剩余未执行时间的成本上界，基础失败罚仍为 −20，另计已观测的冲击项。

接稳发 `20 + 姿态质量 * (20*质心增高(m) + 16*最低主轮净空(m))`。对称和水平各按全程峰值计算，峰值达标时质量为 1，超过对应尺度后连续衰减。末个有效 Jump 步直接接收终局得分，PPO 折扣只作用于 Jump 本身的 70 步。课程由正常训练结果推进，记录 350 ms 内离地及 5 cm 净空跨距。阶段 A 先用较轻的弹簧／质量／摩擦／延迟随机化，阶段 B 仅在各速度档快速离地、接稳且全程形态达标、带速净空跨距达标后启用更宽范围。

`wheel-leg train --config configs/jobs/jump_relay_isaac_prepared.json --dry-run --json` 不写文件。真实作业须绑定 Gate 导出、执行源码、V4、资产与硬止挡 SHA，以及当前 GPU 和已授权额度。配方默认 2048×70、4 epochs、16 minibatches，Actor / Critic 学习率为 1e-4 / 1.2e-4。每更 JSONL 包含分速度档的离地与接稳计数、实际触发速度、失败回报和课程档位。形态统计按 1 ms 记录触发至交接或首个终止样本的腿长差、摆角差、髋与主动关节镜像峰值及横滚、俯仰的峰值和 RMS；TensorBoard 同步关键标量。只用 Jump 区间优化，冻结 Motion 前后段只贡献真实物理和终局结果。巡航起点从真实 reset 与逼近产生；保存仅有姿态/速度的快照不能重建 PhysX 接触流形与时序队列，未用于跳过逼近。

接力 PPO 支持从头训练及同合同完整恢复，不加载旧积分动作接力或原地 Jump 的权重和优化器。完整恢复保留冻结 Motion、Adam 两组状态、固定 std、RNG 和课程，物理从新回合开始。修复运行源码时，另建作业必须绑定旧作业终态、账本及最新完整点，转用原剩余预算。当前是 Isaac 训练实现；MuJoCo 同世界接力、正式双策略回放入口、控制器部署及实机仍待验证。

同一 33D Actor 可通过 `wheel-leg distill --config CONFIG` 在 CPU 上做有界行为克隆。`precomputed_jump_relay_labels_v1` 绑定冻结 Motion050、示范行为及真实物理证据。触发首帧用 Motion050 的物理目标，其余帧用一套经验证的起跳或落地参考，选择只依赖 Actor 可见的时钟。目标按新版绝对动作合同反解，标签表示 30 ms 插值前的请求，观测中的 `previous_target` 仍取真实采用目标。训练、开发和留出按完整轨迹隔离。旧原地 Jump 的 raw 输出须经原 C 解码，并在新执行下重新验证；它不能直接成为新版标签。

BC 使用独立的监督轮额度，保存可恢复状态与 Actor 候选。数据配置可用 `fit_epochs_per_round` 在每个保存边界内做多次遍历，实际优化步仍单独计费。候选必须用自己的动作在 Isaac 的同世界接力中测离地、接稳和速度，离线模仿误差不作能力判据。闭环补教只对学生实走且标签仍明确的状态收样；无接稳证据的示范仅用于起跳段。该入口不启动 PPO，也不把候选直接登记为 PPO 完整恢复点。

### 收腿、净空和带速课程

`configs/jobs/jump_relay_tuck_isaac_prepared.json` 是独立零额度配方。绑定通过闭环测试的 BC Actor 后，`actor_only` 只复制同合同的 33D Actor 均值网络。585D Critic 增加五列收腿进度记忆，双 Adam、探索标准差、RNG 和课程重新初始化。由 580D 旧 PPO 切换时只转剩余预算；不能把旧 Critic 当完整恢复点。新配方内同 run 恢复仍读取完整学习状态。

真实首次飞行的上升段，根据最低主轮净空、主轮底与导轮底距离、较长侧腿长及双腿向后摆的进步发分。轮底距离连续计分，超过旧 8 cm 范围也有信号；只为本次飞行的新纪录付分。下降或交棒前最后 150 ms 停发收腿分，引导展腿摆正。收腿里程碑要求主轮净空 ≥4 cm、与导轮底距离 ≤12 cm、两腿均 ≤27 cm，连续 20 ms。它只作用于训练课程和统计。蹬地到收腿的总正过程分仍 ≤4；接稳后才发原有高度/净空主奖，再叠加按形态折算的收腿质量和 5 cm 净空下的前进跨距。失败保留 −20 基础罚与原冲击口径。

第一档按 12.5% 零速、75% 0.32–1.32 m/s、12.5% 1.34–2.0 m/s 给指令。低中速两个档连续两个各 10 更的窗口达到快速离地 ≥60%、接稳 ≥50%、对称且水平接稳 ≥20%、收腿里程碑后接稳 ≥25%、物理故障 ≤1% 后，扩大 0–2 m/s 采样，冻结 Motion 逼近窗加长 0.60 s。全速阶段过同样的接稳门、带速形态合格的 5 cm 净空跨距门和实速门后，才启用更宽的 DR。实速门统计指令 ≥1.8 m/s 时，实际触发速度至少 1.65 m/s 且速度误差 ≤0.30 m/s 的比例；不以指令代替实速。两个晋级门都只消费完整正常 PPO 回合。

Isaac 上保持 1/5/10 ms。固定高度下 Motion 目标中心、轮几何与锚点常驻设备，批量核对闭链和弹簧行程，不生成 33D Relay 不消费的加速度和滑移派生量。非有限目标按行隔离，仍在策略边界报错；碰撞和限矩规则未变。按公共 driver 首次完整保存，然后每 100 次更新后台保存。运行速度应按真实逼近、跳跃、接稳及保存分段核实。

`configs/jobs/jump_relay_extended_tuck_isaac_prepared.json` 是独立的零额度 v5 配方。Actor 仍是原 33D，可从同合同的 PPO 提取纯均值网络初始化。586D Critic 增加一列对齐净空纪录，采用新 Critic、双 Adam、探索标准差、RNG 与空课程窗口。首次飞行在质心竖速 ≥−0.45 m/s 时允许收腿，最后 150 ms 仍关闭；较快下降或临近交棒时改为落地姿态引导。仅在 Motion 接稳后结算跳高、轮底净空、跨距和收腿主奖。收腿分系数由 5 增至 12，新增系数为 8 的对齐净空分：最低主轮净空至少 4 cm，按同一毫秒轮底与导轮底的距离从 16 cm 到 12 cm 线性加权，取可收腿时间窗内最大值。收腿里程碑、失败罚和过程分上下界不变。

v5 组合批量力矩、精简读回及实测帧最多 7 次复用，每次刷新完整逼近 1.80 s。除原课程实速门外，JSONL 和 TensorBoard 记录指令 ≥1.8 m/s 的回合中实际触发速度处于 [1.8, 2.0] m/s 的比例，包含未能交棒的行作分母；实速均值、峰值及距 1.8 m/s 的最大差额只统计实际交棒行。

### 五帧 Teacher 与小模型部署路线

`configs/jobs/jump_relay_history_teacher_isaac_prepared.json` 是零额度候选。训练 Actor 为 `115 → 1024 → 768 → 512 → 6`，Critic 为 675D。Actor 依时间顺序取最近五个 10 ms 策略帧（首尾相隔 40 ms）：每帧为 16 列感知加 6 列当前实际采用目标。再拼当前前进、偏航、高度命令以及两个时钟列。历史从 Motion 逼近开始更新，接棒不清空；它能帮助推断速度和滑移，但不等于测得真实线速度。世界速度、接触与执行随机参数只用于评分或 Critic。腿和轮输入仍以 1.5 rad／100 rad/s 归一化。

热启先在相同 700 ms 窗下用旧 33D Teacher 实走取标签。初始均值通过把旧网络放入大网络的最新帧子空间来保留；再经 `wheel-leg distill` 使用完整轨迹的 train、development、holdout 三分法。PPO 换新 Critic、双 Adam 和空课程窗口，旧模型完整状态只用于原版本恢复。部署阶段才蒸馏到较小的 `115 → 256 → 128 → 64 → 6` 候选；仍需同世界 MuJoCo 双策略、ONNX／C 及部署周期验收，不能凭离线误差选部署模型。

候选接稳终局分为 `12 + 形态系数 × (64 × 质心升高 + 38 × 最低主轮净空 + 26 × 对齐净空 + 8 × 收腿质量 + 3 × 归一化跨距)`，长度用米。对齐净空在同一有效毫秒计算，导轮与主轮差从 18 cm 至 2 cm 连续提高得分；课程原 12 cm 收腿里程碑不变。最后 150 ms 转入姿态引导，真实触地后的向上弹跳成本并入原姿态成本上限。正过程分 ≤4，整段过程扣分上限 9.31，失败保留 −20 与冲击项；较长接管窗按时长归一化过程成本。训练先保留 700 ms，延长窗口须另测真实离地、触地及 Motion 接棒读数后定案。

训练帧池先填四批独立逼近，再轮转复用七更，每次只换最旧的一批。复位时恢复该批的质量、质心、摩擦、命令、传感和 V4 目标及力矩历史，重跑一帧 Motion 以建立接触。切档或恢复运行会清空帧池。每两段各四批**完整新逼近**才允许晋级，复用批不重复计入。观测噪声、PD／电机强度变化及小偏航按档增大；保留额定限矩，转弯时按实际朝向评分。当前配方最高 2.0 m/s，超过此值须先验证冻结 Motion 的实速逼近与接稳范围。探索在 rollout 边界按档设定，Actor 学习率按有效样本实测 KL 调整，下一更学习率随 Adam 保存。默认物理是 128/8，Motion 精简读回仍逐毫秒守闭链、主轮和机械行程。各 GPU 由可见设备的 compute capability 选择固件编译目标，编译成功不代表该卡 PhysX 通过验收。

五帧 Actor 可用原入口做主机导出和两次交棒回放：

```bash
wheel-leg export --run RUN --checkpoint ACTOR_OR_FULL_PT \
  --output HOST_PACKAGE --onnx --golden GOLDEN.json
```

在原 `path`、`sha256`、`indices` 的网络 golden JSON 中增加 `relay_sequence`：填写 `version: "jump_relay_history5_sequence_v1"`、时序 NPZ 的 `path`、`sha256` 和显式 `episodes` 行号。NPZ 的 `observations` 为 `[Jump策略步数, 回合数, 115]`，首帧包含真实入跳前四帧；`return_adopted` 为 `[回合数, 6]`，必须取自切回发生时的当地实际采用目标。两份证据均按 SHA 绑定，资产只读。已有轨迹未录到回切后的传感器时，主机回放用最后一帧感知加实际回切锚点核对插值，不将它记成落稳证据。

主机包 `jump_relay_history5_host_v1` 冻结 Motion050、Jump、固定时窗及动作解码，包含 C／PT 和可选 ONNX。正常运行每 10 ms 送一次经上游检查的本体数据和六通道实际采用目标；Motion 阶段持续写历史，五个真实帧齐备后按键上升沿可在同一策略帧触发 Jump；到固定时窗交回 Motion。两次都从实际采用目标开始，按 1/3、2/3、1 插值。开机按住、历史未齐、接管中和回切插值中的按键不排队。无效或不连续采样不生成请求，出现时钟断档时由调用方重新初始化。只输出采用前的目标请求；实际采用、延迟队列、PD、Candidate C 电机补偿及保护都由外部执行层负责。旧 33D 定时接力和 37D ABI4 不可混用。这条入口只认证主机数值合同；MuJoCo 同世界接力、板端时延和实机落稳还需另验。

默认每批重新走完整 Motion 逼近。收腿配方可显式设置 `assets.jump_relay_start={"version":"measured_motion_frame_v1","max_reuses":3}`。每批新逼近在接管前 10 ms 缓存根连杆世界位姿、根质心速度、全部关节位置与速度、V4 执行历史以及真实采用目标。之后同一批环境用这帧重新设姿态和速度，保持原命令、DR、队列和控制相位，跑一帧真实 Motion 控制以重建接触，再立即交给 Jump。PhysX 接触流形和求解器内部状态不在缓存中，复位是近似起点；闭链、轮地、限矩保护和完整 1.2 s 接稳判据均照常执行。最多可复用 7 次；超过 3 次需用 `high_speed_approach_ms` 显式设置 1600–1800 ms 的完整逼近窗口。

重放回合用于 PPO，只有新逼近回合进入课程晋级；切档、重启以及超出复用次数时重新采样逼近。JSONL 记录 `approach_source`、实际 `approach_ms` 和 `course_consumed`。缓存仅在本进程 GPU 内，checkpoint 不保存缓存；正式启用前用固定 Actor 对比重放和连续逼近的接管速度、物理保护、离地和接稳。

也可将起点版本设为 `rolling_motion_v1`。接稳行保留同一世界的物理状态和全部 V4 队列；失败行恢复到上一批的实测起点，只有这些行的队列重定位到当前时钟。全池续跑 10 ms 的 Motion 后再交棒。周期刷新和课程消费规则与帧复用相同。JSONL 区分完整逼近、帧复用及热接力，并在热接力记录保留／复位行数。

`assets.jump_relay_fast_tick={"version":"batched_relay_tick_v1"}` 启用设备常驻关节索引和按通道批量求外力矩。Motion 控制时仅省略当前 tick 不消费的奖励与 Critic 几何；每毫秒仍检查闭链、主轮净空及机械行程，落稳仍使用实测状态。V4 原张量路径、5 ms 的 C 驱动调用和 TGS 128/8 保持。减少求解迭代曾改变固定 Actor 的接稳结果；非 PD tick 编译候选没有测到吞吐收益，两者不进入配方。

若故障时已计费的更新比最后的完整保存点更新，不能在原 run 直接 `resume`。修复源码后，新 run 用 `initialization.mode=full`，绑定前序 run、终态、账本及其最新完整 checkpoint 的 SHA。前序分配需分别记录 `checkpoint_update`、`used_PPO_updates` 和 `uncheckpointed_updates`；差额不退款。Actor、Critic、优化器、RNG 和课程从实际保存点恢复，PhysX 从新一批真实 reset 开始。

### v7 带速高跳课程

`configs/jobs/jump_relay_height_v7_isaac_prepared.json` 是零额度计划入口。真实 v7 新 run 用 `actor_only`，从正常停存的 v6 完整 u400 或 u500 取 115D Actor 的均值网络。把第一层的 `t/T_jump` 权重乘以 `T_jump/700 ms`，保留同一实际时刻的初始均值。新建 687D Critic、两组 Adam 状态、RNG 与轻 DR 课程；同一个 v7 run 可从自己的完整保存点继续。转入的额度以 v6 最终已耗为准，和选作初始化的保存点编号分开。

保留 Motion050、V4、TGS 128/8、腿 40 N·m／轮 4.8 N·m 与机械止挡。Jump 接管默认 800 ms；850 ms 需要同时把 `runtime.steps_per_env` 改为 85，训练、回放和主机导出都使用对应时钟。完整逼近仍跑 1,200 ms 接稳，最后 800 ms 用于判稳；帧池复用只跑 750 ms，默认前 450 ms 缓冲、后 300 ms 判稳，也可用 500/250 ms。两个窗都保留原 5° 姿态和巡航门槛，评分只统计首次触地后的有效样本。完整批在同一连续轨迹上同时计算短窗判定。高跳漏判率以质心增高 ≥14 cm 且通过完整窗的回合为分母；复用批或分母为零时记 `null`。稳态起点从切回 Motion 的时刻计，取首次连续 100 ms 姿态、速度和双轮支撑达标的起点。

起跳前的支撑竖速增量可持续计到离地，取消早离地加分和 350 ms 蹬地截止。接稳后才结算 `110 × 质心升高 + 160 × max(质心升高 − 0.12 m, 0)`，以及离地竖速、双腿电机正功、利用率和原收腿净空奖励，按全程对称和水平质量调整。电机功率按限矩后的电机力矩与该物理步开始的关节速度计算；支撑需双主轮承重，导轮或受限部位接触时不计。奖励只给每条腿新伸展行程内的正功，双侧取较小值，重复伸缩、停转顶矩、弹簧和 NET 不增加这项奖励。冲击软罚从 20 倍体重起；失败 −20，正过程分不超过 4，过程扣分上界 9.31。

完整新逼近批包含相等的 0、1、2 m/s 指令锚点和连续速度样本。各锚点要求接稳率 ≥90%、同一回合收腿／形态／高度均达标且接稳的比例 ≥30%，物理故障率 ≤1%；2 m/s 档还要求至少 55% 回合实际入跳速度与命令相差不超过 0.30 m/s。两组各四个完整批依次验收 12、15、18 cm；复用批参与 PPO，不推进课程。轻 DR 弹簧比例 0.85–1.15，腿探索标准差按档 0.14 → 0.12 → 0.08 rad；通过 18 cm 后才启用弹簧 0.7–1.3 和转向重 DR。JSONL 和 TensorBoard 记录精确 2 m/s 指令组的双侧压簧量、支撑电机总正功与新伸展正功（J）、首次触地时刻，并保留各指标有效样本数和短／长窗的同轨迹差异。

### v8 平地双高度课程

`configs/jobs/jump_relay_whole_height_v8_isaac_prepared.json` 是零额度计划入口。绑定通过同源 Isaac 跌落和接力对照的 Motion v3 u2900 Actor、导出 manifest、V4 与 motion gate 收据。Jump 的 115D 五帧 Actor 以 v7 u400 作 `actor_only` 热启，只将第一层的 `t/T_jump` 列乘 `850/800`。新建 694D Critic、双 Adam 和课程。前序结算将权重来源、最后完整保存和已计费更新分别绑定；同 run 恢复沿用完整保存和原预算。

任务发生在原生平地。沿用同世界交接、TGS 128/8、硬膝止挡、V4 和腿 40 N·m／轮 4.8 N·m。Jump 接管 850 ms，来回各插值 30 ms；Actor 和接棒时钟无接触传感器输入。前 30 ms 的 Motion 带入形态单列，蹬地和首次腾空继续按腿长差 25 mm、摆角差 0.15 rad、roll 5°、pitch 8° 打分并核查晋级。

每毫秒算 39 个刚体的 40 个碰撞体及可见 CAD 在平面上方的最低点，再取首次腾空期间的峰值 `c`。主轮、导轮、腿杆和底盘都可以成为最低部件。首飞确认后保留离地消抖期间的样本；若交回 Motion 时仍在空中，继续测到首次接触。质心增高 `h` 和净空 `c` 均以米计，接稳后结算 `12 + 形态质量 × (110h + 160·max(h−.12,0) + 250·max(h−.20,0) + 125c)`。不计障碍或跨距。过程正分只在真实离地确认时付一次，按双轮支撑时双侧新伸展电机正功和离地竖速发放，最高 0.8 分；失败扣 20 分，未跑完的过程扣分补齐，过程扣分总额上界 9.31。用首次触地后 20 ms 内整车向上地面力峰值除以实际体重，超过 17 倍体重开始软罚，另写 P50 / P90。

约 78% 行以 1–2 m/s 指令采样，保留 0/1/2 m/s 固定锚点。轻、中、重 DR 的弹簧比例依次为 0.85–1.15、0.80–1.20、0.70–1.30，转向为 0、±0.10、±0.25 rad/s，腿探索标准差为 0.14、0.12、0.08 rad。轻档的质心／整车净空门为 15／22 cm，中档为 18／28 cm，重档监控 20／32 cm。每次晋级需两组各四个新逼近批，按完整接稳和同一回合的双高度与形态验收。1/2 m/s 锚点分别需 90% 接稳与 30% 联合达标；0 m/s 的保留门为 75% 与 15%。锚点仍检查物理故障和高速入跳。

完整新逼近跑 1,200 ms 接稳；帧池复用通常跑 750 ms（450 ms 缓冲、300 ms 判稳）。完整批沿同一轨迹报告短窗误放行占全批的比例，以及质心增高至少 14 cm 的完整窗成功回合被短窗漏判的比例。重 DR 有新完整批误放行超过 4% 时，后续复用改用 1,200 ms，并通过课程状态保持到恢复后。计分窗口不改变部署时钟。CPU 与 dry-run 证明合同和工程准备；真实更新、吞吐及跳高能力由后续有界试跑验证。

### v9 蓄力承重、航向和柔顺落地

`configs/jobs/jump_relay_robust_v9_isaac_prepared.json` 是零额度计划入口。实际配置从 v8 u1100 只复制 Actor 均值，保持 115D／6D Tanh、850 ms 回切、双向 30 ms 插值和 1/5/10 ms 时钟。730D Critic 新增承重、航向、首次落地和折扣结算记忆；前 8 更仅优化 Critic。Motion 绑定须用同一套 160 条 Isaac 零 PPO 扰动数据核验：优先小 Motion `d23d1814`，未过门才用 `u2900`。搭档、V4、原始测量和预算来源分别按 SHA 校验。训练读回不进入实机观测或交棒逻辑。

蓄力下降时主轮力低于 2 N 持续至少 3 ms 计入失载；任意一轮失载的累计时间超过本档 80／50／30 ms 后，按红线与实际失载时间的比值平方折减接稳后的高度奖。重接触按轮底闭合速度和随后 10 ms 局部上向力扣分。偏航锚定入跳航向，跟踪命令转角；正式质量门为最大偏差 8°，首触地和回切前 100 ms 不超过 6°，偏航率偏差超过 0.8 rad/s 不连续达 20 ms。保留双腿对称、roll/pitch 门和原物理硬保护。

有效离地的双轮支撑正功先导分最多 0.8，所有过程负项合计最多 11.9。Motion 接稳后付 12 分，另按形态、航向及蓄力质量结算 `100h + 110c + 80·max(h−.25,0) + 40·max(c−.44,0)`，其中 `h` 和 `c` 是首飞质心增高与整车最低点峰值（米）。首次接触后 20 ms 超载峰、触地前下落速度和反弹分别扣分，合计最多 8 分。超载以实际体重和实测落差的参考速度归一化，实际撞击速度增大不会减小超载扣分。失败在可计费的最后一个 Jump 步结清折扣累计回报 −20；不为异常中断伪造回合。

每更 2,048×85，五个速度档等配额，各档约六成为精确锚点。A/B/C 的弹簧比例依次为 .95–1.05／.85–1.15／.75–1.25，整车质量 .97–1.03／.92–1.08／.88–1.12，有效摩擦 .48–.65／.42–.90／.38–1.05。四档观测年龄 0/10/20/30 ms 在 C 等配额；目标运输 5 ms、轮力矩运输 7/11 ms 和 V4 不叠加额外延迟。新逼近 1.7–1.8 s；新鲜和复用批均用 1,200 ms 完整接稳。晋级只消费已优化计费的新鲜批，须连续两组互斥窗口，每窗至少两批、五档各至少 256 个精确锚点。A→B 的各档接稳／联合质量是 80%／45%，B→C 为 85%／50%。着地峰值 P50/P90、失载、航向、各速度和各观测年龄下的结果随更新写盘；冲击分位不阻塞晋级。

## 历史原地跳合同与正式入口

Jump使用独立Actor负责准备、PUSH、腾空、落地、落稳及自身回到BALANCE。Motion仅提供已有补教来源，运行时没有Motion专家切换。`own_completion`表示Jump自身FSM完成，不表示已交回Motion。

正式链为 `wheel-leg train` → 原owner/worker → 公共driver → `JumpAdapter` → `IsaacJump` → 共享PPO。配置与实际worker共用dispatch和registry；不新增trainer、watcher或独立常规能力评估。课程和候选仅消费正常PPO结束回合。补教使用原`distill`生命周期，播放和导出使用公共`play`、`export`消费者；工程接线通过与模型能力分开记录。当前尚无稳定主动起跳、落稳或完整跳跃能力认证。

| 配方 | 用途与版本 |
|---|---|
| `configs/jobs/jump_v4_pd_only_isaac_overrides.json` | 已绑定 Isaac 实测接触配方的 V4 等效执行；只改送入 V4 的电机请求，零额度 |
| `configs/jobs/jump_launch_shape_isaac_overrides.json` | 已绑定 v5 Isaac 配方的 v6 双腿蹬地与空中轮底目标；零额度，旧模型仅作 Actor 初始化 |
| `configs/jobs/jump_complete_practice_isaac_overrides.json` | 应用于已绑定的 v5 配方：落稳档混入完整跳跃；零额度 |
| `configs/jobs/jump_effective_push_isaac_prepared.json` | 有效蹬地设计：4096×64，显式stationary控制、有效腿电机奖励v3；零额度，正式接续须绑定终态完整学习来源与原授权剩额 |
| `configs/jobs/jump_stationary_local4096.json` | 原地跳v2冻结配方：4096×64，显式stationary控制、有界候选统计；绑定原学习来源和额度 |
| `configs/jobs/jump_supported_attempt_local4096.json` | 前版supported-attempt门禁，保留其控制与恢复来源 |
| `configs/jobs/jump_first_takeoff_local4096_device_terminal.json` | 前版GPU终态版本，保留其完整恢复来源 |
| `configs/jobs/jump_first_takeoff_local4096_10000.json` | 首次本机4096授权配方；授权不会因重跑配置而刷新 |
| `configs/jobs/jump_first_takeoff_isaac_prepared.json` | 零额度2048×64设计配置 |
| `configs/jobs/jump_first_takeoff_isaac_lr3e5_prepared.json` | 零额度学习率对照，其他配方语义相同 |

计划检查不创建run、不启动物理：

```bash
PYTHONPATH=src /home/kellen/anaconda3/envs/issaclab/bin/python -B -m native_stand train \
  --config configs/jobs/jump_effective_push_isaac_prepared.json --dry-run --json
```

配方含本机数据根中的SHA绑定来源。材料缺失时应明确失败，不临时换Actor或物理。preflight也核对实际本地C manifest及Response源码；引用另一个工作区的有效旧SHA不能替代当前执行者。已有run通过公共`inspect`读取state/budget，再按原授权`resume`；不要重复train。当前训练与消耗以run账本为准，本文不维护PID、剩余额度或逐轮吞吐。

固定 Isaac 模型可用 [`wheel-leg record`](../README.md#录制视频与位姿回放) 录制一个回合。它使用真实 PhysX、原控制和明确课程档位；保存位姿后由 CPU 生成 MP4。已有轨迹可重复渲染，录像不等于训练或独立能力验收。

## Actor、Critic与执行合同

Actor为ABI4、37D、2048/1024/512 ELU、raw Normal线性direct输出。腿增益0.5rad、轮增益10rad/s，无tanh、轨迹残差或新增滤波；六通道顺序为模型left hip/active/wheel、right hip/active/wheel。raw输出、实际采用目标和力矩分别保存，previous记录实际采用目标，影子推理不写执行缓存。

| 消费者 | Critic版本 | 宽度／字段数 |
|---|---|---:|
| MuJoCo CPU | `jump_direct_full_causal_MuJoCo_critic_v1` | 6370／235 |
| 原Isaac | `jump_isaac_full_execution_critic_v1` | 5591／226 |
| 首次离地Isaac | `jump_isaac_skill_execution_critic_v2` | 5593／228 |
| 蹬地与轮底Isaac | `jump_isaac_launch_shape_critic_v3` | 5602／237 |

技能Critic增加`objective`和`takeoff_clearance_m`。各版本按实际schema校验，不能按维度接近混用。Critic网络为512/512/256，完整执行历史不是Actor的额外部署输入。

物理／PD／Actor周期为1/5/10ms，真实共享C/FSM和完整V4；腿40Nm、轮4.8Nm。motor、被动力与NET分路。Jump显式C弹簧补偿与Motion执行器不同；仅对齐物理目标、输入编码或静态PD数值，不证明两者闭环能力等价。补教通过显式observation/action adapter和实际C执行条件转换标签，来源、有效域及恢复身份同时保存。

## 物理、接触与reset

当前配方明确使用原Cylinder＋原生Plane，不修改USD源资产。self和cross-env碰撞关闭、场景没有其他props时，接触sensor的世界坐标net法向力可作地面接触；这不是总力矩NET，也不是filtered matrix失败后的fallback。增加props或改变隔离后必须重新定义接触来源。

每1ms检查轮穿入≤1mm、闭链误差≤2mm；越界保留原始拒绝包并拒绝继续PPO。有限步长允许非零接触分离误差，本项目门禁不是PhysX零穿入保证。圆柱净空按实际姿态、半径和半宽的支撑函数计算，不用轮心减半径替代倾斜轮缘。

旧薄盒、`wheel_convex30_v1` authored凸包和`wheel_convex30_cooked_v1`实际cooked凸包分别绑定物理身份，不能同时作为默认。30侧凸包的最大径向增加约330.5µm，只是authored界；显式cooked版本读取实际顶点、面和变换，对解析圆柱与cooked hull同时执行原1mm门禁。顶点数、GPU dynamics及broadphase读回均不能认证每个碰撞体的窄相设备。cooked API集成在本轮仅CPU验证，历史物理证据只覆盖其原源码／SDK；不得外推为本轮新物理验收。

reset使用完整关节姿态、root支持高度约0.34m、腿长0.28m；未预埋毫米级穿入。partial reset不推进物理tick，TickDerivatives按真实tick和reset行更新，保持其他行测量与C/V4状态。首次结束的1ms帧先冻结terminal Actor/Critic，随后才reset；bootstrap不得使用reset后观测。

`assets.jump_isaac.tensor_io=ordered_torch_warp_reset_v1` 将 Jump 的 PhysX 张量读写和 Warp kernel 绑定到 worker 的 Torch 默认 CUDA stream，并在 reset 的原生 kinematic forward 前后等待写入完成。常规物理子步仍在 GPU 上运行，不增加逐子步全卡同步。发生运行时异常时，执行目录的 `runtime_failure.json` 保留 Python 调用栈和故障前的物理 tick。

Jump 的名义质量、质心、惯量和材质在建场时写入并做 PhysX 真实读回，回合 reset 只写位姿和速度。CUDA reset 直接在设备上调用原 C 初始化与选中行 FSM，按实际 PhysX 新生帧一次回读选中行奖励包、并一次上传其初始奖励状态。全池物理保护仍在设备上核对，失败时保留真实故障行。正常训练可用 `jump_reset_batches`、`jump_reset_pool_rows`、`jump_environment_resets` 以及 reset 物理、逆模型、传输和奖励上传的墙钟分段判断开销。

## 原地跳控制边界

原地跳v2与有效蹬地v3都选择`stationary_supported_attempt_v1`／C配置ID `0x4a050404`。50ms后持续保留请求，C估计双轮支撑、倾角<30°、gyro L2≤1rad/s连续10ms后尝试PUSH；没有额外轮速入口门槛。PUSH超时1.2s，未起跳总期限3s，回合最多6s；不强制先到指定下蹲姿势。奖励版本分别为`jump_stationary_skill_events_reward_v2`和`jump_stationary_push_effort_reward_v3`，不能同run静默替换。

前版`jump_unassisted_outcome_v1`及`supported_attempt_entry_v1`保留独立ID和旧run语义，不能静默升级。后者gyro使用L1<3rad/s；当前stationary使用L2≤1rad/s。请求phase与controller配置由任务定义、Isaac及MuJoCo播放器共用同一C实现。

每1ms检查实际水平COM速度L2≤1m/s、机体三轴角速度L2≤1rad/s，竖直起跳速度独立。v2/v3全阶段首次越界即失败，分别扣40/80分。显式机械止挡v4在起跳前的支撑阶段保留该任务门；可信双轮离地或已确认主动离地后，速度偏差只扣连续奖励，允许纠姿和落地减速。C故障、非轮触地和机械硬保护仍优先。有限步长可产生首次略超限读数；训练边界不保证实机硬限速。

持续低速负项为：

```text
-dt * (2*min(vxy²,16) + min(omega²,16)
       + 0.2*min(mean((wheel_dq/(1/0.06))²),16))
```

16.667rad/s仅作轮速惩罚归一化，不等同机体1m/s；raw目标±80rad/s保护未改，不暗加动作限速。当前slip字段仍使用轮心正下方采样近似，倾斜时不能称精确接触点滑移；它与净空门禁分开。

机械止挡v4在原生Plane和原Cylinder下使用新的派生USD。用 `scripts/build_jump_mechanical_stops.py --asset USD --description FK_JSON --springs SPRING_JSON --output DIR` 离线生成，绑定原USD、弹簧锚点及约155–215mm标称实测行程。弹簧与膝共用上下两段刚体，因此可以用被动膝关节的双侧角限位约束行程，不新增闭链约束或改驱动。以C/FSM开放区间126–373mm为硬保护，派生限位留2mm求解余量；这是仿真工程余量，不是重新测得的硬件极限。派生USD、FK和`jump_mechanical_stops`合同用SHA绑定，Isaac启动逐行读回实际关节限位。

机械止挡不产生气弹簧的预紧力。现有 40 N·m Isaac 配方施加电机、V4 等效 NET 和摩擦被动力；C 弹簧补偿进入电机限矩，没有独立的气弹簧轴向力。面向实机的显式弹簧模型应以两端真实锚点施加等大反向力，保留电机 40 N·m 与现有机械止挡。350 N 为铭牌名义力，压缩／释放曲线、滞回和左右差异未识别。V4 的负载和刚度是随原系统拟合的净响应，另一条显式弹簧配方必须核对或重拟合其残余项；不能直接给 V4 再叠加一份完整物理弹簧。

已绑定的实测接触 Isaac PPO 配方可显式选择 `assets.jump_motor_request=v4_pd_only_v1`，与 Motion／Recovery 的等效仿真口径一致。真实 C/FSM 仍编码、采用目标、计算 PD 和检查反馈；CUDA 执行器将 C 帧中补偿前的 `limited_nm` 送入 V4。腿 40 N·m、轮 4.8 N·m，V4 的延迟、响应、NET、机械止挡和任务奖励均不变。历史配方直接使用补偿后的 `final_model_nm`，不随代码升级切换。建场收据 `C_v4_motor_request_field` 记录实际选中的列。这个等效配方仍没有实体弹簧，不能从电机通道推断实机节能。

将零额度覆盖项合入新作业，保留原依赖 SHA，去掉旧 `jump_physics_transition`，用绑定 ABI4 Actor-only 初始化后可做干预对照；旧 checkpoint 的完整学习状态不能跨这个执行边界恢复，即使 Critic 列数相同。新执行身份经原 CLI、训练与冻结回放共用，部署联锁及板端 C 保持原合同。

`jump_contact_feedback=isaac_measured_contact_after_entry_v1`显式选择Isaac专用C/FSM。起跳入口仍要求逆模型估计的双轮支撑；接受后，C用实测轮法向力>1N标记接触，无接触且该轮净空>2mm标记离地，其余为未确认。保留原去抖、阶段超时、数据年龄、腿长保护、37D观测和电机限矩。止挡反力不会经逆模型误成接地判定；逆模型读数仍可作为诊断。使用这个合同的checkpoint只在配套Isaac回放/训练中有效，MuJoCo播放器和部署导出明确拒绝。

原生Plane与机械止挡组合可显式选择 `assets.jump_isaac.solver_profile`。`native_plane_tgs128_v2` 使用 TGS 位置迭代 128 次，改善非轮部件触地时的闭链约束收敛。`native_plane_tgs64_v1` 保留 64 次供旧运行复用。两者速度迭代均为 8 次，物理步长 1 ms，闭链 2 mm、轮地 1 mm 的保护不变。启动核对 articulation 迭代值及场景上限；故障收据分别保存实际超限行与最小轮地净空行。64→128 的完整接续可保留课程档位和 RNG，从新物理世界重新累计课程窗口。

新建 Jump Isaac PPO 运行可显式设置 `storage.background_checkpoints=true`。保存间隔须整除 100 更的候选统计周期，例如 `checkpoint_every_updates=25`。周期保存仍包含完整学习状态，写盘、登记和清理可与后续采样重叠；开始和正常停训等待完整保存。`performance.jsonl` 的 `checkpoint_enqueued` 表示进入写入队列，已完成写入及分段耗时见 `checkpoint_io.jsonl`。旧运行沿用冻结设置。

## 课程与成功判据

100%主动跳，无被动下落复习。每32个正常结束回合形成一窗；连续两窗成功率≥80%且故障率<5%晋级，连续两窗成功率<40%降一级。旧generation回合可结算，不能填充新档窗口；课程RNG、计数、generation与pending均随完整状态保存。

| 档位 | 正常成功条件 | 是否表示完整Jump |
|---|---|---|
| 主动离地 | 先有支撑及有接触PUSH、无外助；双轮真实无接触且净空均>5mm持续20ms，离地起点COM向上>0.15m/s | 否 |
| 起跳后落稳 | 上述离地＋物理apex＋双轮落稳连续200ms | 否，除非也满足完整判据 |
| 完整2cm | 离地后COM增高≥2cm、峰值双轮净空≥5mm、apex、落稳、C自身完成 | 是 |
| 完整5cm | 同完整判据，增高≥5cm、峰值双轮净空≥2cm | 是 |
| 完整10cm | 同完整判据，增高≥10cm、峰值双轮净空≥4cm | 是 |

落稳要求双轮接触、倾角<5°、角速度范数<0.30rad/s、COM竖直速度绝对值<0.10m/s、水平速度范数<0.5m/s、root高度相对0.34m误差<3.5cm；不要求回出生位置。最终完成是同一个Jump的C/FSM回到BALANCE。接触与净空来自真实物理读回，不能以C_FLIGHT、支撑估计、压伸幅度或高站姿代替。

v4主动离地档仍在离地时支付首次离地事件，延至首次有效着地才结束并计课程成功。落稳和完整档仍要求各自的后续判据。因USD和终止条件都变化，启用v4后从离地到着地的新课程统计开始；旧课程RNG和累计计数保留，旧晋级窗口不作为新物理证据。

v5使用 `configs/jobs/jump_landing_recovery_isaac_overrides.json` 的覆盖项。起跳档每两个主动跳回合有一个按落稳任务继续到触地后，正常参与PPO，但不进入起跳档晋降窗口。回退也不会丢掉落地训练；依旧没有外助或空中放落回合。已记录的触地、落稳、落稳进度和摔倒样本可用性独立于总分。

落稳档默认仍按连续200ms结束。新run可在已绑定的v5配方上应用 `configs/jobs/jump_complete_practice_isaac_overrides.json` 的零额度覆盖项：`assets.jump_course.config.landing_complete_every=4` 时，每四个落稳档回合有一个走原完整2cm目标，允许越过200ms里程碑继续训练到C自身回到BALANCE、失败或超时。普通落稳和完整任务各用原本的奖励及终止条件；完整练习进PPO，但不填落稳档的晋降窗。`jump_episode_window.ground_active_jump.complete_trials` 单列本更结束的完整任务回合、来自落稳档的练习数、真实离地、落稳、完整成功、故障及超时。完整候选只使用同队列真实结束的完整任务，普通落稳回合的偶然完整通过仍可在总指标中看到。

旧v5完整状态可用 `course_restart=preserve_stage_add_complete_practice` 明确绑定来源与目标课程、物理和学习身份。现有网络、37D输入、6路raw输出、双Adam、RNG和warmup继承；新物理世界重新reset，保留档位，重新累计不同比例下的课程证据。阈值、控制、机械和奖励系数保持原版。

`course_success`只推进当前技能目标，`success`用于完整Jump候选；balance、landing_only、active_jump分池。每更新保存同plant/DR/level/generation的精确分母、成功/故障及balance贡献，每组最多3示例；示例不是全量失败行普查。每100更新按原判据发布候选，游标、摘要、待发布窗口与引用保护沿公共checkpoint/ModelIndex恢复。

37D Actor没有命令跳高输入，各高度是逐档最低验收条件；同一种更高跳跃可满足低档。带速度跳及运行时Motion专家切换尚未实现，需要另行合同和课程。

## 奖励与设计假设

完整结果信号稀疏，采用可观测的真实技能事件逐步推进，并固定探索尺度。该设计是学习假设，CPU工程验收不证明能解决停滞。蹲伏、腿伸长、站高和仅进入PUSH没有直接正奖励。下表为有效蹬地v3和机械止挡v4；v2的高度上限为4、故障和超时为-40，且没有有效腿电机纪录奖励。

| 项目 | 离地／落稳档 | 完整跳跃档 |
|---|---:|---:|
| 有接触向上速度纪录 | 最多+4 | 最多+1 |
| 双腿有效motor发力纪录 | 最多+4 | 最多+1 |
| 首次真实主动离地 | +6 | +1.5 |
| 离地后高度增量 | 最多+8 | 最多+2 |
| 物理apex，按目标高度比例封顶 | 最多+2 | 最多+0.5 |
| 首次落稳 | +10 | +2.5 |
| 全部完整判据 | +42 | +42 |
| 故障／任务超时 | -80 | -80 |
| 时间 | -1/控制秒 | -1/控制秒 |

事件每回合只支付一次，高度按已达到最大值的增量支付并封顶。完整档部分事件系数0.25；不足目标的低跳不能领取42分、晋级或进入完整候选。故障、机械越界与事件同帧时拒绝正事件，先前有效事件保留，失败另扣分。

v3显式选择`jump_push_effort=leg_motor_upward_record_v1`。每1ms，仅在无外助、无故障、双轮实际接触的PUSH中，计算`u=clip(COM_vz/sqrt(2*g*target_rise),0,1)`。仅刷新本回合最大u时支付`4*Δu`，并另付`4*Δu*min(e_left,e_right)`。每侧两个腿电机的`e=clip(mean(abs(actual_motor_Nm))/40,0,1)`，且该侧`sum(actual_motor_Nm*actual_dq_rad_s)>0`；否则e为0。电机力矩和关节速度使用模型顺序中的共轭量，不用NET或被动力代替。允许腿电机用满原40Nm，轮仍4.8Nm；不提高执行限矩。顶止挡不动、单侧不做正功或轮空转没有发力加分，重复压伸也不重复支付纪录奖励。

向上速度势函数仍为`exp(-0.2*dt)*Phi(next)-Phi(previous)`，仅有接触的PUSH有效、terminal Phi=0；1ms→10ms聚合对齐PPO折扣。v3未落稳前的正信用最多24分，完整档未完成最多8.5分；6秒末失败扣分折扣至少`80*exp(-0.2*6)=24.0955`，加负时间成本，未完成回合不能靠过程刷正回报。入口拒绝破坏该排序的过长horizon。v2对应上限12／5.5分和折扣失败成本12.0478分保持原样。

姿态、角速度、对称、slip近似、冲击峰、行程边缘、向下落地速度和落稳误差仅扣分。v3在PUSH取消力矩／目标变化惩罚，其他阶段保留；v2的PUSH惩罚系数仍为0.05。空中漂移权重0.05，不强制回原地。纪录奖励假设有效的双腿正功与COM向上速度共同改善起跳；它不能单独认证离地或证明发力时序已学成。

v5把双腿正功和向上速度奖励推迟到20ms真实离地确认；按这次离地的初始上升速度和紧邻离地的双侧motor正功各给最多3分。前一次压伸不发奖励，下降清除候选；单轮阶段的旧正功读数按20ms时间常数衰减。起跳后上升给最多6分，落地相关的任务分别给最多1分接地前姿态和减旋、1.5分接地后的缓冲、1.5分双轮承重及站稳进度。进度取回合记录、不重复支付，反弹速度和剧烈冲击不算缓冲。保留+10落稳、+42完整完成和−80故障／超时，完整档部分奖励仍乘0.25。离地确认前的真实空中高度峰值会记入该次起跳；通过离地确认才能承认已越过最高点。普通摔倒、机械范围或超时的有限终止样本可进入Actor损失，工程硬故障和C故障不因此放行。

## 双腿蹬地与空中轮底（v6）

v6 沿用 v5 的机械止挡、原生 Plane、课程混合、C/FSM 与 V4。四路腿电机各限 40 N·m，轮各限 4.8 N·m。腿 PD 40/2、轮 Kv 0.2、动作和时序沿用原合同。奖励使用实际电机力矩和物理结果，控制器不改动作。

- 按出生腿长，未在两轮承重下各压缩 15 mm 前，提前伸长超过 10 mm 开始扣分，最高扣 4 分；只扣刷新纪录的增量。无下蹲正奖，C 不等待固定姿势。
- 两轮承重、双腿伸展、实际腿电机做正功且整机上升时，记录电机利用率。先有有效双腿压缩、后确认真实离地才结算，发力项最多 8 分；顶住止挡、单侧做功和轮空转不能凑满。导轮仍接触或未离地不能判为真实腾空。
- 离地上升仍获分，低档按 8 cm 封顶，高档用课程目标。上升至接近最高点时，增加最多 4 分的轮底姿态纪录：实际较低主轮靠近最低导轮，两轮绝对净空、双腿收短及同步后摆、身体上升和姿态同时参与计分。轮缘按圆柱半径、半宽及实际朝向算。约 18 cm 腿长、−0.9 rad 后摆是可行几何示例；下降后让位给展开、接地和落稳。完整档部分奖励仍乘 0.25；失败、超时为 −120。
- Jump 持有控制权期间每个物理步扣双腿实际长度与摆角差，包含 BALANCE、PUSH、FLIGHT、LAND、SETTLE。完整成功还要求全程最大长度差不超过 25 mm、摆角差不超过 0.15 rad；超过可继续纠姿、落地。每更正常回合汇总蹬地比例、发力、轮底高差和两类左右峰值。

覆盖项应用于已绑定的 v5 Isaac 配方；复制为新作业，绑定 v6 Critic 和 C 源码 SHA，去掉旧 `jump_physics_transition`，选择经核验的 ABI4 Actor-only，按实际预算指定额度。本次换挡初始化新 Critic、双 Adam、课程窗口和 warmup，不能使用旧 5593D checkpoint 完整恢复。v6 运行的后续接续按原统一 CLI 保留完整同版学习状态。

## PPO、完整恢复与GPU边界

| 参数 | 当前原地跳 |
|---|---|
| 并行／rollout | 4096×64＝262144样本/更新 |
| 优化 | 4 epochs×64 minibatches，每路每更新256 optimizer steps |
| 学习率 | Actor6e-5，Critic9e-5 |
| 探索 | 固定腿0.06rad／轮1rad/s，raw std0.12／0.1；log_std冻结、entropy_coef=0 |
| 折扣 | gamma=0.9980019986673331，lambda=0.95 |
| 预热 | Critic-only共10次，已完成warmup从完整学习来源继承，不重新执行 |
| 保存 | 每100更新及终态；最近2份、里程碑、候选及真实引用的并集保护 |
| 边界 | 训练墙钟null，产物3GiB、终态预留512MiB、启动磁盘门4GiB |

v2冻结配方来源为早期完整PPO u1，其Actor均值与BC60一致；Critic、双Adam、std、训练RNG及1次warmup完整继承。v3零额度prepared配置仅以BC60 Actor-only验证设计；正式接续须覆盖为原训练终态完整checkpoint，继承Actor、Critic、双Adam、std、RNG及已完成warmup，以新cohort开始奖励统计。不能将prepared Actor-only来源当成已完成接续。完整初始化可回退模型进度，预算不退款；原run/spec/checkpoint保留，禁止改写。

跨奖励、控制或物理版本由`jump_physics_transition`显式绑定源checkpoint SHA、执行identity、源/目标learning/training semantics，并启动新cohort。环境扩缩容须显式授权并保持课程映射。PhysX物理总是fresh-reset，不恢复隐藏solver/contact manifold；这不等于裁剪学习状态。同run resume严格检查原版本，不允许用一次性迁移配置绕过。

v4至v5的同物理接续保留档位、Actor/Critic、双Adam、RNG和warmup，重开晋降窗口。同一5593列与归一化保持；v5在既有 `dense.best.push` 列记录尚未确认的电机正功比例，已不代表v4的向上速度纪录。新语义绑定奖励版本与两端迁移记录，旧运行保持自己的冻结定义。

显式CUDA compute复用共享固件C、Warp逆模型、device奖励、BatchCritic和首次terminal帧缓存。每环境控制→物理→测量→奖励按因果顺序，PPO仍先同策略采样再优化；没有异步旧策略采样。课程、持久化、动态结束索引和部分安全门仍有CPU边界，不宣称全进程零CPU或零同步。

当前CUDA C构建目标固定为`sm_89`，本机证据来自RTX4080；不能将配置device字符串或CPU编译通过外推到其他GPU架构。改编译目标需新构建身份和对应设备验收。

## 验证证据与限制

CPU消费者覆盖真实C/V4、schema、scalar/device数学、terminal、partial reset隔离、显式full迁移、双Adam/std/RNG/warmup、课程与三池引用、播放器及导出。CPU fixture不能替代真实PhysX或CUDA运行。

历史本机物理／保存恢复证据位于数据根`jump_first_takeoff_local4096_20261116/`、`jump_device_terminal_20261116/`、`jump_entry_diagnosis_20261117/`、`jump_stationary_20261117/`。每份收据绑定当时源码、动作和SDK；吞吐不是能力分数，训练窗口不是固定checkpoint认证。本机IsaacSim6.0.1不外推远端6.2或硬件。历史曾观察到有限起跳事件，仍不能证明当前Actor稳定完成Jump。

现有带日期的物理与执行审查文档保留原身份；长期支持入口为本文和ARCHITECTURE。新运行日志、性能、故障原始包、测试输出及清理收据进入数据根，避免继续在技术文档追加逐次实验记录。
