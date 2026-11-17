# Motion执行口径：Isaac、MuJoCo与实机

口径版本：`motion_execution_alignment_v1`。本文件解释既有Motion执行链、弹簧补偿与V4的关系，供训练、sim2sim、播放器和部署负责人共同查阅。它不新增运行开关、仿真模式或训练授权；实际运行仍以checkpoint绑定的冻结源码、spec和输出合同为准。目标能力另见[Motion能力矩阵](MOTION_CAPABILITY_MATRIX.md)。本约定不自动扩展到Jump或Recovery。

## 当前统一约定

**Isaac训练和MuJoCo验证／播放使用同一来源的完整V4等效响应，不额外叠加旧物理弹簧或旧C弹簧补偿；已有015实机组合继续保留原软件补偿与真实弹簧。**

| 环节 | 执行表示 | 一致性与边界 |
|---|---|---|
| Isaac训练 | Actor→显式动作解码／采用→PD→完整V4响应；执行力矩与NET外载分路进入物理 | 保留完整元组、真实dq、延迟、限矩及相应DR。已有冻结spec声明`legacy_spring_and_C_compensation: false`，不另加旧弹簧或C补偿 |
| MuJoCo验证／播放 | 同一Actor与输出合同→共享C编码／解码／PD→`PlaybackExecution`完整V4→MuJoCo | 核对V4、时序、动作中心／尺度、采样与初态。当前未额外调用实机弹簧补偿；跨引擎接触和约束求解差异仍需记录 |
| 已有015实机部署 | Actor→015解码／采用→PD→电机方向映射→原软件弹簧补偿→最终电机限矩→真实机构 | 保留已有补偿公式、参数、方向和限矩顺序。使用最新有效反馈，不人为添加仿真的传感器等待；板上实际模型与固件身份须核对 |

`legacy_spring_and_C_compensation`是既有冻结spec中的记录，不是本次新增的JobConfig开关。不能将未知字段直接加入配方，或仅凭文档判断某个run的实际行为。

三条链的一致性目标，是同一策略与目标下的观测、运动响应和执行边界对应。当前采用的是等效建模；不要求仿真逐项重演实机的内部补偿，但也不能据此宣称两者已在所有构型、负载和饱和条件下等价。

## 弹簧、补偿与V4分别表示什么

在同一关节坐标下，记`p`为已限幅的PD请求，`c`为带符号的软件补偿，`s`为物理弹簧力矩。忽略执行动态时，实机的关系为：

```text
电机最终请求 = clip(p + c, -40Nm, +40Nm)
机构驱动力矩 = 实际电机力矩 + s
```

未饱和且补偿准确时，`c + s`接近零，控制器可以获得近似无弹簧的响应。弹簧在协助承重的构型可降低电机负载，在其他运动方向也可能阻碍运动；不能宣称所有动作均减负。

V4拟合的是目标到实测q／dq的等效响应。其质量／惯量、阻尼、耦合刚度、NET净外载和执行时序共同描述采集系统，不是独立测得的纯弹簧模型。NET可能包含物理弹簧与软件补偿后的残余、摩擦、工装约束和其他建模误差；不能仅凭NET中有刚度项就要求实机取消补偿。

若原日志确实来自开启原补偿的采集系统，则“仿真用V4且不再额外加补偿、实机保留原补偿”具有一致的建模解释。**这是有采集代码支持的解释，原CSV与烧录版本的完整绑定尚未完成，不能写成已证明的全工况等价。**

## 已确认的采集与拟合口径

本机电控仓`/home/kellen/combat-dm-balance-motion31-supported015`的辨识引用`origin/feature/hip-sine-identification`在本次核对时指向`c8d9636cd0abb8da90c38f1b59b1e2689d06ea44`。按此commit查阅，避免后续分支移动改变证据：

| 证据 | 已确认的实现 |
|---|---|
| `application/chassis/hip_ident.c`，`HipIdentStep` | 实际`motor_request_nm`来自补偿后的`compensated`，对应读取版本第216～222行 |
| 同文件`pre_spring_torque_nm` | 记录PD限幅后、弹簧补偿前的请求，对应第229行 |
| 同文件`feedback_torque_nm` | 电机驱动反馈减去带符号的软件补偿，再转换到PD模型坐标；不取绝对值，对应第230～236行 |
| 同commit的`application/chassis/HIP_IDENTIFICATION.md` | 声明固定机身、测试腿悬空，保留PD、弹簧补偿和限矩，并解释上述字段 |

**从日志力矩列减去补偿，不会消除补偿对真实q／dq运动轨迹的影响。** 该反馈列也不是独立测量的物理弹簧力矩。驱动报告、补偿计算与真实出力存在时序、误差和饱和边界，不能把相减结果当成无误差轴端力矩。

V4实际复用v3的完整闭链拟合：输入来自`mean_actor`还原的物理目标，内部重算PD；主要残差比较预测与实测q／dq，并非直接以扣补偿后的反馈力矩作为最终电机施力。只在日志中出现`pre_spring`或`feedback_torque`字段，不证明该字段进入了拟合目标。

历史证据位置仅供追溯，不是干净检出运行本项目的必需入口：

- V4合同：数据根`dependencies/home/kellen/wheel_leg_native_train/artifacts/2026_10_30__bilateral_detailed_response_v4/candidate_contract.json`，SHA256 `5510088cc1f57f823718fd36218beb32cabf3c1d8ce708cf75531129178dc1cd`。
- 原拟合源码：旧仓`artifacts/2026_10_30__fullchain_response_fit_v3/fit_fullchain.py`的`data_blocks`、`Kernel.run`、`residual`，以及`artifacts/2026_10_30__bilateral_detailed_response_v4/fit_detailed.py`；原报告保留净外载和可辨识范围的说明。
- 原日志：旧仓`logs/Ozone_DataSampling_261029L.csv`、`Ozone_DataSampling_261029R.csv`。本次未将它们与上述commit的烧录身份、左右通道布局和补偿参数逐项绑定，不凭字段名猜测或交换通道。

## sim2sim与完整电控验证的边界

当前Motion的sim2sim应保持Isaac和MuJoCo两端各自绑定的同源完整V4、模型／输出合同、PD、时序、限矩、命令和评分条件。人工地图和训练路段、接触材质、求解器profile不同须单列，不能用不同条件的播放效果解释为同条件能力变化。

MuJoCo当前真实调用链为：

```text
wheel-leg play／已有诊断消费者
  → MotionPlayer
  → ControlCore编码／解码／PD
  → PlaybackExecution → V4 Response
  → d.ctrl执行力矩 + d.qfrc_applied中的NET → mj_step
```

共享C参与不等于整个实机电控循环参与。当前路径没有执行包含弹簧补偿的完整`RLControlExecute`，也不能称Isaac每个1ms子步直接调用C固件。相关消费者见[播放执行](../src/native_stand/simulation/playback_execution.py)、[MuJoCo物理循环](../src/native_stand/simulation/mujoco_playback.py)、[Isaac执行读回](../src/native_stand/simulation/isaac/delayed_execution.py)和[V4响应](../src/native_stand/simulation/v4_response.py)。

若后续目标是验证含补偿和最终限矩的完整电控，则需显式物理弹簧、对应电机响应、相同补偿及限矩顺序，并重新核对或拟合NET与其余等效参数。不能在无显式弹簧的V4路径上只添加补偿，也不能把显式弹簧、完整补偿和原V4净残差直接叠在一起。该方式是后续验证设计，当前没有因此新增或注册运行模式；不得擅自删除V4刚度项、改冻结元组或更换旧run的执行链。

sim2sim通过可以证明对应跨引擎条件下的表现，不能单独证明真实电机负载、补偿后饱和、低高度承重或实机鲁棒性。V4通道名中的`motor`是仿真执行模型的输出；训练的motor effort成本不能直接当成实机补偿后的电流、力矩或节能证书。

## 0.40m单阶开发验证

Motion与Stair的交付目标是一份Actor。首阶段固定原31D、050承重中心、腿±0.50rad、轮±80rad/s及原V4/PD/延迟，不扩大scale。0.40m仍是root相对支撑面的高度命令，不等于几何腿长。接近前先升高并静止，再斜坡加速；当前撞阶目标为2m/s。攀越过程允许必要pitch、腿长差与短时主轮卸载；台面恢复后再检查水平姿态和持续支撑。平地站立/直线仍检查双腿对称，压弯继续允许合理内倾。

正式开发入口为`wheel-leg diagnose --config configs/jobs/motion040_stair020_050_speed2_probe.json --dry-run --json`；去掉`--dry-run`执行显式有限墙钟、物理步和空间的MuJoCo开发测试。`motion_stair_probe_v2`复用原MotionPlayer、共享C和完整V4，只在vM1参考机器人外增加SHA绑定的第一级实体台阶，实际场景标为`motion_vm1_stair020_overlay_v1`。源资产+X映射world+Y，台面5×5m、高0.20m，接近地面保留；它不是原平地场景，也不证明Isaac碰撞等价。旧v1低速协议与原结果保留原身份。

2m/s平地对照与撞阶分别记录。撞阶前100ms的world+Y速度须持续在1.7～2.3m/s、root高度在0.40±0.035m，才满足本阶段接近条件；这些是开发门槛。命令值、接触后的body vx不能代替实际接近速度。几何/接触/世界速度只用于trace与评分，不进入Actor。成功还须从下层出生、真实触阶、双轮和整机后缘过棱、双轮在上层承重，以及最终连续1秒稳定；仅抬轮或root升高不算成功。

诊断分别保存确定性mean、请求目标、实际采用目标、previous、PD、motor、NET、轮/导轮/底盘接触力及穿透。solver启用的自碰pair不足以证明完整机械自碰安全，导轮冲击也没有实机允许值，因此该诊断不会授予Teacher资格、独立模型认证或实机通过。

`motion040_stair020_speed2_foundation_prepared.json`保留为零额度平地准备配方，只覆盖0.40m平地站立/2m/s前进/低速后退及30%核心Motion复习。它不包含台阶在线学习，已有诊断和失败证据保持原身份。

### 同一Actor的Isaac台阶PPO

`configs/jobs/motion040_stair020_cloud10000_prepared.json`经统一`wheel-leg train`、owner/worker、生产Motion factory与原受控PPO接入`motion040_stair020_branch_v1`。Actor仍为31D本体感知，Critic仍为881D；050承重中心、输入归一化、实际previous、真实dq、V4、PD、限矩与延迟均沿完整来源。世界位置、台阶几何和接触只用于物理、奖励及训练统计，不进入Actor，也没有按台阶阶段接管动作的传统控制器。

| 采样部分 | 配额 | 内容 |
|---|---:|---|
| 单阶 | 44% | 0.40m、2m/s接近；台阶升高6→10→14→18→20cm，实际竖直立面与5×5m水平踏面 |
| 接近准备 | 9% | 0.40m站立3%、平地2m/s前进6% |
| 压弯 | 6% | 四方向各1.5%；从±2m/s配±0.5rad/s逐级至±3.6m/s配±0.75rad/s，方向独立 |
| H1复习 | 3% | 四地形各0.75%，原速度阶梯保留 |
| 其他高度 | 8% | 0.20/0.24/0.28/0.32/0.36/0.40m，各自站立与±0.25m/s；先变高、再固定高度运动 |
| 基础复习 | 30% | clean/combined/modal各5%，固定旧能力anchors15%；含0.34m站立、±0.25/±1/±3.6m/s直线及±2rad/s自转 |

单阶每回合从下层合法静止状态开始，沿用原腿姿态与零速reset，只随机下层水平位置和0～0.7s等待。1～4s升至0.40m，静止到6s加随机等待，再用2s斜坡升至2m/s，10.5s加等待后用1s减速，14s结束。此时序仅改变可见命令；台阶升高和碰撞不作为Actor输入。接触前保留原跟踪奖励，接触后允许必要pitch、腿不对称和短时卸载，保留原电机努力、目标变化和已积分的1ms高频成本。

台阶行的reset高度为0.34m，最终命令高度为0.40m，两者分开。以每行origin为基准，台阶前缘在world Y+4.5m，root出生X±0.15m、Y±0.30m，距前缘4.2～4.8m，处于下层。partial reset只重置选中行，再按实际地面Z对齐，不复用上一回合的上层高度。

下层地面和台阶使用封闭、朝外的12三角形静态盒体，显式`MeshCollisionAPI:approximation=none`；尺寸、水平踏面、竖直立面及逐环境碰撞隔离不变。当前PhysX中原生圆柱轮与缩放Cube的接触出现穿透，故不使用该组合；不能通过放宽5mm穿透门掩盖。工程接触对照与原失败状态保存在数据根`history/motion_stair_longtrain_preparation_20261117/local_launch/`，不是模型能力结果。

台阶净空检查对Capsule增加轴线段与盒体最近特征的分离轴，避免仅用世界轴和形心方向把斜置小腿误判为穿入台阶。计算使用实际碰撞体的位姿、局部变换和半径，保留原5mm阈值及下层地面检查。其他primitive的负间隙仍是保守投影代理，不能直接解释为PhysX实测穿透深度。开启既有`runtime_fault_snapshot`时，reset前保存实体位姿、关节名称、碰撞体、台阶盒体和净接触力；净接触力不等于solver接触对或separation。

Actor第24列（从0计）始终是`height_command/0.5`，0.34/0.40m分别为0.68/0.80；解码器使用同一相对高度命令计算原050承重中心。Actor没有真实root高度、世界Z或台阶高度输入。Critic的真实高度为`root_world_z - surface_z(root_xy)`，其高度误差再减当前命令；普通观测和reset前terminal均走同一881D编码。20cm台面上root世界Z为0.60m时（origin Z=0），实际高度为0.40m，命令0.40m时误差为0，不能按世界Z算成+0.20m。奖励内部触阶前检查使用相对下层高度，台面恢复项只减一次台阶升高，不能将上述离地高度再减一次台阶高度。

新奖励`motion040_stair_broad_narrow_reward_v1`在每个真实1ms读取状态。卸载相对触阶前100ms承重基线计算，提轮和过棱使用实体几何；过程奖励只支付单调最佳进展的增量，反复摇摆不能重复刷分。宽核`1/(1+(e/w)^2)`占75%，窄核`exp(-(e/n)^2)`占25%；卸载、提轮、过棱权重为1/3/5，另有台面姿态/高度恢复密度、一次成功奖励和失败成本。恢复密度乘策略dt，原已积分高频成本不再乘一次dt。

成功要求真实触阶，且接触前100ms的每个样本满足1.7～2.3m/s、0.365～0.435m；双轮后缘至少过棱3cm、整机后缘至少过棱2cm、轮底到达台面、双轮上层法向力各>2N，并连续1秒满足相对台面高度0.40±0.035m、roll/pitch峰≤5°且RMS≤3°、速度≤0.2m/s、yaw≤0.3rad/s。只抬轮、出生在上层、慢速蹭上去均不计本目标通过。过大姿态/底盘或禁触接触、持续离地、触阶4秒仍未过棱、14秒未成功均按真实失败处理；几何越界和物理fault仍由原链终止。导轮净力与靠棱几何用于触阶归因，不是接触pair精确辨识或实机冲击认证。

晋退级只消费正常PPO结束回合：每100更新、每cohort至少16回合、完整率≥90%、通过率≥70%，连续两次才晋级。20cm必须取得自身两次有效确认，之后才解锁台阶DR；小台阶通过不授予20cm通过。UNKNOWN中断确认，旧能力退化阻止新任务晋级；共享DR强度轴与任务方向独立。Motion训练候选额外要求完整20cm证据，站立候选仍独立；候选不是固定模型或实机能力证书。平地站立/直线分别检查hip/active镜像RMS≤0.06rad，平地非压弯姿态检查3°RMS/5°峰；直线速度MAE≤max(0.20m/s,15%指令)，自转world XY漂移峰≤1m/s，不把平地对称门套到压弯、崎岖地形或上阶。

完整u2200恢复保留Actor/Critic、双Adam、std、RNG、bank游标和已完成50次warmup。新授权10000次、墙钟不限，smoke也计费；旧余额7659退役，历史实耗11860与其中未保存89次不退款。`full_motion_stair_allocated_v1`显式绑定原/新奖励SHA，仅允许顶层奖励版本和新增stair字段发生声明差异，不能借此改变旧奖励、执行合同或来源身份。历史run与原checkpoint不重写。

rollout、几何/接触、奖励、统计累积、GAE和PPO沿原Torch设备运行；台阶热路径无新增逐步CPU标量回读，100ms历史用GPU滚动累积。CPU处理USD场景初始化、必要边界校验、低频摘要、SHA和保存。本配方在完整update边界响应停止，交原driver最终保存，不在半个rollout丢弃已完成但未保存的更新。依赖验收→同run有界24次smoke（每环境15.36秒，覆盖最多1秒初始化及一次14秒台阶回合）→完整保存/恢复验收→余额续训依次执行，全部计入formal10000；31秒Motion完整回合和旧能力复习继续消费后续正式训练的正常PPO统计。短smoke检查实际接触、结束/reset、有效优化及保存恢复，不授予上阶能力通过；没有出现的物理事件仍为未验证。不新增并行评估、watcher或第二套调度器。CPU/dry-run接通不代表真实PhysX smoke通过；开训前仍须核对当次GPU UUID、共享显存、实际碰撞/接触、reset、有效优化及完整保存恢复。

冻结扰动模块按自身目录读取`modal_basis.json`；此数值文件须随bundle列入依赖闭包，不能只打包Python模块。显式`assets.modal_basis`引用须与实际同目录文件的路径和SHA一致，缺失在启动前拒绝。Motion启动通过既有ModelIndex批量登记来源、前控及扰动数值依赖，保留各自消费者，减少整份共享索引的重复写入。

## 部署与交接要求

- 已有015实机组合保留原补偿。用户报告其稳定、鲁棒，作为该实际组合的反馈保留；未记录的测试条件不补造成能力通过率，不能直接移作新050的实机证据。
- 015电控使用腿±0.15rad、轮±80rad/s及原0.30～0.40m中心公式。原Student050使用腿±0.50rad、轮±80rad/s及自身0.20～0.40m承重中心。新模型须显式适配解码、中心和板端网络容量，不能只换权重；承重中心是位置目标基准，不是弹簧补偿力矩。
- 31D输入的四腿位置和previous腿目标仍按1.5rad归一化，previous轮目标按100rad/s归一化。保留真实dq、实际采用previous、PD40/2及轮Kv0.2；不因输出合同或补偿表示改变输入尺度、坐标和执行缓存语义。
- 实机保留当前控制链的限矩顺序：PD限幅、映射电机方向、补偿、最终限矩。当前读到的015工作树含未提交修改，其HEAD不能独自代表全部源码；实际烧录文件／模型和补偿参数仍需核对。新050在补偿后可能遇到不同饱和工况，不自动继承015结果。
- 后续追溯优先绑定采集固件commit／构建身份、CSV SHA、左右通道、补偿配置、PD请求、补偿量、最终发送值与有效反馈时刻。只读核对不足时如实记UNKNOWN，不据此自动开新采集、评估矩阵、训练或刷板。

训练工程准备与上述物理等价证据分别记录。弹簧口径统一没有改变V4、实机补偿或既有冻结源码；Stair配方的显式奖励/课程/新授权变化按上节独立留证，也没有授予原Student050实机通过。

## 共享C与部署包的仓库边界

训练仓与电控仓保持独立。共享C的`manifest.shared_policy_binding`以电控commit和文件SHA绑定`rl_policy_core.c/.h`；仅对应这些纯函数，不代表两仓全部控制/FSM源码相同。
正式`export`复用网络factory、RuntimePaths与ModelIndex。selected Actor用于闭环候选，latest保留完整BC继续状态，部署包用于推理；不能相互替代。
包内C构建使用所附SHA绑定源码，搬迁后通过`control_binding()`解析包内路径，不依赖另一个worktree。

| 输出合同 | 网络后的物理解码 | 解码次数 |
|---|---|---|
| 015 Motion | 原poly5中心+0.15×mean，轮80×mean | 原mean只解码一次 |
| 050 Motion | 自身支撑中心+0.50×mean，轮80×mean | 原mean只解码一次 |
| 本轮Recovery2100 | 固定中心的三次绝对腿目标，轮100×mean | PT/ONNX已输出物理目标；生成C的Physical接口内部解码一次 |

这些合同的31D输入归一化和实际previous分别保持原定义。golden记录归一化输入、mean/物理输出空间与rad、rad/s单位；SHA绑定数据行仍需由生产者证明真实状态来源和资格。
源码SHA、合同SHA、主机库SHA与实际BIN/HEX SHA分别留证。主机C/ONNX一致不等于ARM时序、补偿后限矩链、CAN或实机能力通过；本节不改变已有015限流或硬件参数。
