# Recovery训练合同

本文由Recovery训练负责人维护，说明腿主导低轮速起身、接稳v9及其共享恢复边界。蒸馏、MuJoCo与电控交接由各自负责人维护；训练窗口和CPU工程验收不授予固定模型或实机能力认证。

## 正式调用链与物理接口

`wheel-leg train/resume → owner/worker → RecoveryAdapter → 公共driver/PhysicalPPO → IsaacRecovery`。奖励、课程和阶段进度由`tasks/recovery`提供，后端负责实际物理读回，不新增trainer或控制器。

Actor保留31D单帧输入、原列序和真实有年龄反馈。previous只记录保护后实际采用的物理目标。四腿q/previous按1.5rad、轮previous按100rad/s归一化；不随输出或探索尺度改变输入。六通道顺序、模型左右定义保持原合同。

确定性动作沿用`recovery_cubic_physical_Gaussian_v2`：固定中心、四腿±1.5rad三次解码、轮±100rad/s，每周期绝对目标。0.15rad是中心附近斜率，不是腿目标包络。部署只使用确定性mean；PPO先解码物理均值，再按显式sampling合同加Gaussian，raw样本计算log-prob。

physics/PD/policy为1/5/10ms，腿PD40/2、轮Kv0.2，腿/轮电机cap为40/4.8Nm。完整V4、名义20ms观测、5ms目标运输与PD后轮7/11ms运输分别建模。电机、NET、被动摩擦和外扰分路；不新增限速、滤波或重复延迟。

## 腿主导低轮速配方

`recovery_leg_driven_low_wheel_v1`使用942D因果Critic，有限任务终点6秒。完整Swing与shortened、rotated、lifted辅助reset分别记录，辅助reset不能宣称完成此前阶段。阶段不增加Actor输入；Critic保存阶段、计时、几何、实际轮速积分及所需因果历史。

阶段为收短、承重方向转腿、抬升、接稳0.5秒。缺省`sequential_v1`保留历史顺序规则。显式`reward.fields.progression.coordination=overlap_short_turn_v1`允许边收腿边转腿，取消预设摆角走廊与过早伸腿硬失败，改用软左右腿长对称成本；不要求经过固定中间摆角或先停下。

重叠配方中，两腿达到short+0.01m一个策略周期即可记录收短里程碑。进入抬升仍需两腿≤short+0.015m、承重摆角误差≤0.10rad、摆角速度≤0.5rad/s连续100ms。允许临时伸回再调整；只抬高机身不能替代收短与摆角要求。首次承重入口、双轮接触、低垂向速度和接稳0.5秒仍须实际达到。

成本按1kHz真实实体读回累计：轮速与超速40%、全程倾角20%、角速度8%、顺序或腿长对称10%、腿运动5%、腿目标变化4%、抬升冲击5%、腿effort3%、时间5%。轮目标幅度及差分不作额外裁剪，保留制动力矩空间。瞬时峰值不能被10ms末帧或正负轮速平均抵消。

可选`recovery_anti_prone_v1`仅在收短/转腿阶段的低位未达门状态扣分：0.8秒宽限、0.8秒渐增、最高2 reward/s，0.22～0.26m逐渐退出。可选`recovery_stage_progress_v1`增加剩余误差成本3 reward/s与阶段完成6/6/10奖励；失败剩余结算9 reward/s覆盖最大运行成本，不另叠原失败尾款。配置缺省时保留旧公式。这些参数是已有配方，不表示已经证明可以克服趴地局部解。

原始探索std为腿0.02rad/轮2rad/s；已配置的progress/overlap配方为腿0.02rad/轮0.5rad/s。两者都由sampling合同和正式factory校验，不能只改单侧。降低探索不保证实体轮速接近零。

## 课程、窗口与候选

C0～C3真实轮速成本标尺按4/2/1/0.5rad/s收紧。最终目标为每轮RMS≤0.5rad/s、峰值≤2rad/s，全程倾角峰值≤15°、至少95%时间≤10°。C4/C5加入名义与0.1/0.25DR，按条件分别统计。低轮速不能抵消趴地，起身成功不能抵消过度倾斜。

采样按每组实际Student时间分配。原始比例为30/25/25/20%；progress/overlap配置的首组为40/35/15/10%，之后70/10/10/10%、85/5/5/5%，始终保留完整Swing与站立锚。辅助初态按绑定USD闭链几何得到，离线FK/IK不是动态接触证书。

只消费正常PPO结束回合，早失败进入分母，UNKNOWN不记成功。每100更新检查完整窗口；完整Swing至少256结束回合，辅助每组至少64，连续3个覆盖充分且合格窗口才晋级。DR晋级需同时覆盖名义/stress。没有额外例行独立评估。

重叠配方记录`sequence_valid=null`、`sequence_applicable=false`及实际`reconfiguration_completed`；不把移除人为规则伪装成顺序合格。连续进度、各终态阶段、实体轮速和倾角均独立报告。停滞或保留能力丢失由既有stop request有界停止，不刷新额度。

Swing起身候选和站立保留候选使用不同pool与best字段。腿主导候选只从完整Swing选取；辅助reset不替代完整起身。reward上涨或MSE下降不能替代成功/质量门。

## 接稳v9与旧教师链

`recovery_early_settle48_physical_v9`保留v8正奖励、70% Swing课程、909D Critic、自主连续保持10秒与23秒有限终点。仅增加已有的连续早期接稳成本：低于命令高度8cm起、6cm smoothstep，pitch/roll宽0.20rad；角速度0.025/s、接触缺额0.10/s、横向速度0.025/s。HF系数为0，HF只作诊断。该目标与腿主导接稳0.5秒分别统计，不互相授予通过。

v8→v9新阶段有5次独立Critic适应，计入原分配；不重做来源已完成的warmup，不清双Adam。同run恢复或完整v9来源保留已完成适应。对应固定参数在`configs/recovery/settle48_reward_recipe.json`；数学实现位于`tasks/recovery/legacy_reward.py`，旧`settle_lifecycle`导入路径保留供冻结消费者。

全池BC使用`qualified_physical_BC_anchor.sampling=full_pool_height_dq_stratified`及显式batch_size，正式装配按高度/真实dq活动分层采样整个来源。受限旧Recovery prior只在当前Student适用状态影子查询，标记其V4质量UNKNOWN，不能控制plant。BC与prior可分别启用；腿主导目标拒绝混入旧高轮速示范。来源、采样、系数及RNG进入恢复身份。

## 初始化、停止与恢复

Actor-only只导入均值权重；完整初始化保留Actor/Critic、双Adam、std、RNG及已完成warmup。新run使用fresh物理reset，旧候选、未发布窗口和游标保持原run身份，不作为新成绩。

改变奖励/课程比较域必须提供SHA绑定的`recovery_full_recipe_transition_v1`，绑定完整来源、旧比较域、新奖励与课程摘要和fresh reset。同run恢复仍严格比较原域，并保留课程对象、DR RNG、窗口、游标和待发布状态。

同run的`execution_resume=fresh_reset`明确丢弃未完成物理回合，已结束证据保留；默认执行状态恢复保存q/dq、root、FIFO、previous、V4与观测年龄。PhysX隐藏求解器状态未公开，不能宣称逐位恢复。CPU检查CUDA RNG字节不等于在CPU执行CUDA恢复。

停止、保存、计费与续训复用公共owner/worker/driver。`wheel-leg resume --run RUN --dry-run --json`只检查完整来源，不启动训练；实际恢复须仍在用户授权范围内，且预算不刷新。原任务暂停期间不因集成自动恢复。

## 依赖与支持边界

`recovery_isaac.bindings.training_dependencies`将显式资产、场景初态、runtime bindings及额度结算证据交同一ModelIndex，并写入完整checkpoint的required_dependencies。RuntimePaths只派生读取视图，不改原JSON/SHA。映射后受SHA保护的资产模块文件决定包根，不能用未映射目录hint绕过验证。

训练构造异常先落盘首因，owned Kit延至worker结算后关闭；通知只在enabled和显式target同时给出时尝试一次，失败不改变训练终态。资源与通知实现沿公共接口，不新增管理进程。

`configs/jobs/recovery_leg_overlap_prepared.json`是零额度检查入口。历史执行配方及其来源仍保留，不能把旧授权当作本轮启动指令。原训练/故障/能力证据在数据根各run；分支审阅与旧技术说明原文在`history/recovery_training_integration_20261117/`。CPU、PhysX、MuJoCo、部署和实机各自报告，本次集成不新增物理、训练或硬件结果。
