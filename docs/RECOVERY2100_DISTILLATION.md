# Recovery2100监督与部署

## 正式入口与来源

当前起身复刻配方为`configs/jobs/recovery2100_mujoco_rise.json`，先执行`wheel-leg distill --config CONFIG --dry-run`。
`recovery2100_distillation.json`与`recovery2100_delay_dagger.json`分别保留Isaac初轮及额外延迟补教的历史定义，不作为新任务默认配置。
正式调用链为`CLI → owner/worker → supervision_flow → collection/label → learning.distillation.loop → deployment`；不增加Recovery专用trainer或supervisor。

唯一Teacher为数据根`2026_11_13__recovery_settle48_full1800_10000_attempt4/checkpoints/model_update_2100.pt`，
SHA256为`5aec83df5644ae1b96f4ed012be41d41cb15c4729bbc7b632af347912d3d12a9`。
不混2300或旧Recovery。初始化所需C0依赖不等于监督Teacher。旧run、选中模型和失败结果保持原身份。

## 输入、输出与执行

学生网络`31→256→128→64→6`，ELU(alpha=1)隐藏层、Tanh mean，49734个FP32参数，198936字节。
31D保留真实dq、观测年龄和实际采用目标previous；四腿位置与previous腿按1.5rad归一化，previous轮按100rad/s归一化。
六通道顺序为model left hip/active/wheel、right hip/active/wheel；model left对应几何右，不交换数组。

`PhysicalActor`输出已是物理目标。设mean为d、中心为c，正侧R=upper−c、负侧R=c−lower：

```text
腿[0,1,3,4]：q = c + 0.15*d + (R-0.15)*d^3
轮[2,5]：dq_target = 100*d
c = [-0.13097405433654785,-0.15117678046226501,
      0.13097405433654785,-0.15117678046226501] rad
```

中心固定为教师0.34m参考，不随高度命令改变。不是Motion残差或增量目标；PT/ONNX的物理输出不得再次解码。
PD40/2、轮Kv0.2、腿40/轮4.8Nm、V4与NET分路以各自冻结spec为准。
MuJoCo参考将1ms执行拆成两个0.5ms物理子步，PD/策略仍5/10ms。
仿名义观测年龄20ms、目标运输5ms、轮PD后运输7/11ms；实机使用最新有效反馈和目标，不搬入仿真队列。
完整V4仿真不叠加旧补偿；2100集成实机两阶段共用一次015补偿及最终限矩，尚不构成全固件物理等价证明。

## 监督、补教与恢复

首轮Teacher闭环采集；后续补教使用发布的最佳学生真实闭环状态。Teacher影子查询只读，不能改previous或执行缓存。
每行由一个完整六通道Teacher监督；多Teacher公共路由只可使用学生当时可见输入，各Teacher先按自身合同转物理单位。
标签默认UNKNOWN，不继承Teacher原回合成功身份；无效transition或范围外状态不进入拟合。

腿与轮误差分别按0.05rad/10rad/s归一化后用Huber。回合等质量，再按Swing、收腿转腿、抬升、首次接稳、保持、扰动和实际高度变化分层采样。
固定每round优化次数，训练/开发/留出按完整物理episode持久划分；compare与最终留出不能回灌训练。
源MuJoCo配方高度固定0.34m，不能据有高度阶段字段声称已学会多高度。

`selected`是闭环发布候选；`latest`是完整BC继续来源，包含Adam/RNG、round、固定split和累计消耗；部署Actor仅用于推理。
新数据域从Actor初始化时明确重建Adam，不能称完整恢复。停止用`wheel-leg stop --run RUN --request-only`，恢复用`wheel-leg resume --run RUN`。
连续两轮闭环没有改善进入review_required，不继续机械堆BC；任务总预算null不取消执行块墙钟/空间/保存边界。

## 独立验收与导出

同条件比较Teacher/Student的起身、首次接稳失触、连续10秒保持、HF、延迟鲁棒性和物理目标误差。
选模可用`teacher_rise_retention/teacher_hold_retention`，只要求保住Teacher成功条件；Teacher失败上的额外成功不能抵消能力丢失。
开发结束先冻结，再用独立seed最终检查；最终检查不能反向重选。首回合失败不能由reset后成功覆盖，未结束标UNKNOWN。

导出使用`wheel-leg export --run RUN --checkpoint SELECTED --output NEW_PACKAGE --onnx --golden GOLDEN.json`。
golden声明NPZ path/SHA与非负整数indices，取同一时刻Teacher/Student实际收到的归一化`states`。
包保存来源Actor、输入/输出合同、PD/限矩/时序、依赖SHA、C源码、golden及数值核验；synthetic探针明确区别于来源数据行，不认证其生产者资格。
Recovery ONNX含一次三次decoder；生成C同时提供`RecoveryActorMean`与`RecoveryActorPhysical`，调用方按输出空间只解码一次。
C编译使用包内绑定源码，`control_binding()`在导出或搬迁后解析相对身份。源码SHA、合同SHA、主机库SHA与实际固件BIN/HEX SHA分别记录。
主机C/ONNX数值和本机时延不能冒充ARM推理、完整补偿链或实机认证。

## 保留的历史证据

初轮Isaac、延迟接续和MuJoCo原run及终态保留在统一数据根；MuJoCo r2在ONNX导出处FAILED，之后仅从冻结候选离线修复导出，不改写FAILED。
已发布包位于`2026_11_13__recovery2100_mujoco_rise_r2/deployment_v3/`，来源与最终回执见同run；原源码快照由delivery_bundle保存。
交接探查沿`sim2sim → recovery_motion_handoff → RecoveryMuJoCoCollection`，SHA绑定C gate，只按本体感知准备门切换，不作真实承重证明。
旧tjb原生链和补偿A/B保留历史配置与原始结果；附加补偿而没有显式物理弹簧的A/B不能用于否定实机补偿。
逐轮记录原文保存在数据根`history/distillation_deployment_closeout_20261117/source_documents.json`所绑定的归档中。
