# Quark W4A16 方法选择指导审计与补充

审计对象：1126b 使用的 `quant-methods` skill、`capability.md` 及其方法卡；补充内容写入 QDA 源码的 wiki，供后续生成 skill 使用。

源码范围：QDA 提交 `146b162bf96a92fbd70e556150a671e7b77aee56`；Quark HEAD `580b305062f98c77beb1899f1ce828274c378d48` 加工作区已有的量化修复。本文基于实际代码审阅；没有新增量化实验，也不把算法的设计目标写成已经验证的模型收益。历史 `overlay` 中的 skill 和原测试报告保留。

## 1. 审计结论

所有可用方法都有机制介绍、适用现象或前提，但原文缺少一份连接“观测 → 选择 → 对照实验 → 继续/停止”的指导。缺口主要是实验选择层，而非完全没有算法知识。

原 `selection.md` 讲 baseline 准入与结果比较，不负责算法选择。原 skill 还明确说明它只是无顺序的方法目录。Imatrix 和 GPTQ-IW 共用 `grid-weighted-scale` 方法卡，尤其容易被当成已经由同一次实验覆盖。

已新增 `method-selection.md`，并从源码 `SKILL.md`、`capability.md`、`selection.md` 连接到它。新文档对每种可用方法给出适用条件、预期作用、优势、局限和可区分机制的对照；对不可用算法说明其用途与当前不选择的原因。

| capability 条目 | 原选择指导覆盖 | 本次补充 |
|---|---|---|
| `rotation` / R1 | 残差离群通道、映射和折叠前提；部分 | 和同一 solver 的无旋转版本比较；检查浮点变换误差及路由；block size 的选择与成本 |
| `autosmoothquant` | 输入通道显著性、max 统计及折叠规则；部分 | 何时保持 solver 而增加 smoothing；默认 map 的覆盖检查；旋转顺序与停止条件 |
| `awq` | 显著通道、clip 和舍入机制；部分 | 无 Hessian 求逆的独立分支；用 `scaling_layers: []` 区分 scaling 与 clip-and-round；稀疏专家风险 |
| `imatrix` + `imatrix_apply` | 在 weighted-scale 卡中，与 GPTQ-IW 共用；部分 | 独立分支何时值得试；线性统计存储优势；RTN/GPTQ 对照；覆盖阈值不代表可靠性 |
| `rtn` | 已说明无数据的格式参照用途；较明确 | 何时拿它诊断校准/solver 问题，何时转向 weighted-scale 或 GPTQ |
| `gptq` | 相关输入和 Hessian、damping 风险；部分 | 数据充分性与计算代价；damping、desc_act、IW 的独立对照；fallback 和 packed-IW 检查 |
| `gptaq` | 上游漂移和非对称目标；部分且存在过强保证 | paired-input 的选择触发；同 min/max GPTQ 对照；alpha、成本、路由 replay 的边界 |
| 格式 / group size / symmetry | 格式准入、bpw；部分 | 组内局部离群和偏斜范围的选择；同成本/变成本对比；修正 symmetry 元数据成本表述 |
| BF16 exceptions | 干预测量、单位价格和准入；较明确 | 全模型修复价值与局部损伤的区别；组合重建；存储、带宽和吞吐取舍 |
| MoE expert statistics | routed-token 统计、稀疏专家；较明确 | token 数与独立信息的区别；先改善相关领域覆盖；逐项验证实际算法覆盖 |
| served scale | 工程不变量；不是算法选择 | 先修正存储/部署 grid 不一致，不能当成可选优化分支 |
| small-difference measurement | 已有详细配对统计指导；明确 | 连接到分支预算、重复波动与最终生成检查，不新增量化算法 |

`imatrix_apply` 是 Imatrix 的配套步骤，不是额外的独立算法；GPTQ-IW 是 GPTQ 中可单独比较的 scale 选项。因此可用 recipe 步骤为八个，独立选择分支可按 RTN、Imatrix、GPTQ、GPTQ-IW、R1、ASQ、AWQ、GPTAQ 分析，不能简单把 capability 的所有行都当成独立算法。

## 2. 可用算法的选择指导

### RTN：无校准的格式参照

- **针对情况：** 没有可信校准数据；需要检查当前格式/loader；怀疑复杂算法的校准或数值问题。
- **实际效果：** 逐组 min/max 决定 scale，权重直接舍入；不考虑输入重要性和通道相关性。
- **优点：** 没有校准统计和求逆，减少构建阶段工作；无校准过拟合，能隔离格式本身的误差。
- **缺点：** 离群权重占据量化范围；显著输入与普通输入同等处理；不补偿通道间或层间误差。
- **如何选择：** 使用和候选相同的 group、symmetry、默认 BF16 排除项。若加权组内误差集中，试 Imatrix；若 full-Hessian 与 diagonal-only 的输出误差差异明显，试 GPTQ。加载和导出仍可能占主要时间，不能把“无校准”当作全流程零成本。
- **recipe：** `steps: []` 或 `steps: [{rtn: {}}]`。

### Imatrix：独立的加权 scale＋最近邻舍入

- **针对情况：** 少数权重拉大 group 范围，输入通道 `E[x²]` 差别明显；希望比较一个无需求逆的校准方案；GPTQ 的 Hessian 显存/数值代价过高。
- **实际效果：** 在 float stream 收集输入的二阶矩向量。按每个 group 的 `Σ E[x_j²]·(w_j−q_j)²` 搜索 scale；非对称格式还拟合整数 zero point。通过实际量化 kernel 比较搜索与 min/max，只有该组加权误差不增时才替换；全零重要性组保留 min/max。
- **优点：** 统计量随输入宽度线性增长；没有完整 Hessian 和 Cholesky 求逆；只改变 native grid，不增加推理算子。
- **缺点：** 忽略输入通道间相关性，无误差反馈，不针对量化上游漂移；局部加权误差改善不保证模型 KL 改善。单个未激活通道可被牺牲；稀疏专家和领域偏置仍会污染重要性。此后端的 MoE Imatrix 使用逐专家路径，收集、搜索和导出成本不保证低于 packed GPTQ。
- **如何选择：** 独立和 RTN、GPTQ 做同格式对照。校准方案的源、样本量、长度、seed 保持一致。GPTQ-IW 测过也不能代替独立 Imatrix。若组内加权误差几乎没有变化，或全模型读数未改善，就降低该分支优先级。
- **覆盖注意：** `min_rows` 检查 decoder batch 的 token 数，不会给每个专家设置可靠性门槛。`require_all` 检查是否有统计项，不能判断 token 是否足够。
- **recipe：** `steps: [{imatrix: {}}]`，自动补齐 `imatrix_apply`；不能与 rotation、smoothing、AWQ 或 solver 同列。

### GPTQ：利用输入相关性补偿舍入误差

- **针对情况：** 有代表性校准数据，独立舍入误差通过相关输入通道叠加，scale 搜索不足以解释层输出损失。
- **实际效果：** 用完整输入 Hessian 的逆，在每列舍入后调整尚未量化的列。校准使用已量化前缀和较早模块模式产生的输入，降低纯独立舍入不能处理的相关误差。
- **优点：** 能处理 off-diagonal 相关信息；可叠加 R1/ASQ；导出普通 native 权重，无额外推理分支。
- **缺点：** Hessian 统计与求逆需要平方级存储和较多计算。稀疏专家、重复/相关校准 token、低曲率方向会使反馈不可靠；观测模块里的零对角通道可能被清零。GPTQ 失败重试后可变成 identity feedback，结构校验仍会通过。
- **如何选择：** 先看覆盖和 factorization/fallback 日志。只有不稳定或 holdout 恶化迹象时再增强 damping；不要对充分采样的模型盲目增大它。`desc_act` 的 on/off 对照用于重要性高度不均的输入，固定 module order。`block_size` 主要是执行和工作空间选择，浮点顺序仍可能改变产物。
- **recipe：** `steps: [{gptq: {damp_percent: 0.01}}]`；static groups 保持开启。

### GPTQ-IW：在 GPTQ 内改变量化 scale 的目标

- **针对情况：** 已选择 GPTQ，但 min/max group grid 受离群权重或通道重要性差异支配；尤其是需要叠加 R1/ASQ 时。
- **实际效果：** 先用 Hessian 的 diagonal 加权搜索原始 group scale，再执行完整 GPTQ 反馈。这个 diagonal 来自部分量化后的输入，和独立 Imatrix 的 float stream 不同。
- **优点：** 复用 GPTQ 已收集的统计；兼容 R1/ASQ；无需再增加独立 collector。
- **缺点：** scale 的局部保护只发生在反馈前，不能保证最终 solver 或全模型更好；它也没有测量独立 Imatrix。
- **如何选择：** 同 preprocessing 和校准下对比 IW off/on。旧版 Quark（`580b305062f` + quark/0001–0002）的 `weighted_scales_skip_reason` 对 3D fused expert weight 返回跳过原因，packed build 的专家仍用 min/max；quark/0003 修复后，每个 packed 专家按自己的 diag(H) 做加权 scale 搜索，与逐专家路径一致。比较旧结果时要先确认所用 wheel。
- **recipe：** `gptq: {damp_percent: 0.01, importance_weighting: true}`。

### R1：改变残差通道基底

- **针对情况：** 相同少数残差坐标在多个 reader 中持续支配 group range；需要探索 scale fitting 之外的基底变化。
- **实际效果：** Hadamard 混合残差坐标，norm gain 与 reader/writer 的旋转一致地离线融合。完整、合法映射下理想浮点函数等价，但实际权重 dtype 的舍入会引入变化。
- **优点：** 可以分散通道集中性；不增加推理算子或新分支；与 solver 配合。
- **缺点：** 不保证每个 group 的 range 都减小；变换误差会影响 router tie/top-k；不完整映射破坏函数。此后端旋转包含 float64 矩阵乘；quark/0003 之后 rotation 接 gptq/gptaq 仍走 packed 路径（专家组与 router 通过等价 2D 视图旋转），接 ASQ、AWQ、Imatrix 或 RTN 时走逐专家路径。
- **如何选择：** 默认 full hidden width 起步，对比同 solver 的无旋转版本；同时检查纯变换误差、路由和相关 vision 路径。较小 `rotation_size` 只在 block 内混合，可以单独探索成本/质量；size=1 是 norm-fold 控制。不得把 smaller block 当作全宽等价，也不得启用被固定关闭的 R2/R3/R4/random/online。
- **组合：** 若加 ASQ，优先和 `rotation → solver` 对比 `rotation → ASQ → solver`。ASQ 在 R1 前折进 norm 的 scale 会被吸收回 reader 而抵消。

### AutoSmoothQuant：保留 solver 的显著通道保护

- **针对情况：** 合法可折叠 pair 的少数输入通道，特别是 MLP intermediate，支配加权输出误差。R1 改残差基底，并不等于已经处理所有 intermediate 问题。
- **实际效果：** 用输入 max 搜索十个 scale exponent，将 consumer 的列乘 scale、producer 反向折叠；仍保持 float weights，留给后续 solver。W4A16 没有输入量化器，所以这里优化的是权重量化分辨率。
- **优点：** 显著通道可得到更细的有效步长；能接 GPTQ/GPTAQ；合法 map 可覆盖不同 pair；无额外在线 scale。
- **缺点：** 单个大 token 可控制 max；搜索用 RTN proxy，并未见到后续 solver 最终误差；稀疏专家可能过拟合；搜索和逐专家执行成本高。
- **如何选择：** 同 solver 的有/无 ASQ 对照，固定校准。先确认默认 map 是否包含诊断到的模块；默认 map 无收益不能推断其他合法 map 无收益。输出残差被少数大项控制时，可试 MAE；RMSE 与 MSE 排序相同。若 scale 接近 identity 或最终收益抵不过构建成本，停止扩展该 order/map。

### AWQ：scale、clip、round 的独立方案

- **针对情况：** 输入显著性和 weight-range 离群同时明显；需要另一个无需完整 Hessian 求逆的校准分支。
- **实际效果：** 输入 mean 驱动二十个 exponent 的 scale 搜索；之后每个 output row/group 做 clip 搜索，在至多 512 个 token 上比较 group 输出贡献，再舍入成最终代码。
- **优点：** 不构建完整 Hessian；mean 相比 max 不会由单个最大值直接决定，但极大离群仍可支配 mean；无额外推理算子。
- **缺点：** scale、clip 和舍入分阶段，scale 搜索看不到最终 clip；使用 float stream，不能补偿已量化前缀漂移；稀疏专家 clip 没有可靠性门槛。full-attention q/k 的排除不能推断 linear-attention fused input 也被排除。feature cache、反复 forward 和逐专家路径有成本。
- **如何选择：** 和 RTN/GPTQ 比较；另外用 `awq.scaling_layers: []` 的 clip-and-round 分支区分 scaling 的贡献。检查 clip ratio、专家覆盖、holdout 和生成行为。`rotation → AWQ` 无收益不能代替未旋转 AWQ 的实验。
- **组合：** AWQ 自己写量化代码；它之后不能接 solver，不能与 ASQ 同列。允许的旋转组合是 `rotation → awq`。

### GPTAQ：针对量化前缀带来的输入漂移

- **针对情况：** float input 与 partially quantized input 的相对偏差随深度增长，普通 GPTQ 局部重建不足以解决剩余输出漂移。
- **实际效果：** 同时收集量化输入 Hessian 和 float/quantized cross residual，增加非对称更新，以实际量化输入重现 float 层输出。
- **优点：** 目标包含 upstream drift，而非只修权重误差；不增加推理算子；可以与合法 R1/ASQ 配合。
- **缺点：** 每样本/模块模式有成对 forward、额外平方级统计和 float weights/inputs；训练式的校准过拟合风险仍存在，虽然不使用梯度。router replay 只保证 token 配对，不独立修复路由选择。该实现没有 IW；factorization 失败可直接结束构建。
- **如何选择：** 和同 min/max grid 的 GPTQ 做 objective 对照，固定 format、calib、damping、preprocessing、module order 和 block size。GPTQ-IW 可保留为另一个参考，不能把同时改变 grid 和 objective 的结果归因于 GPTAQ。default alpha 起步，出现收益后可测试 zero 和较强值。`alpha=0` 去掉 correction，但不承诺实现产物与 GPTQ 逐字节相等；`alpha=1` 不保证离散目标最低。如果 upstream drift 小或无法在截止前完成构建/导出/验证，降低优先级。

## 3. 非算法条目的选择与验证

| 条目 | 选择与取舍 |
|---|---|
| Group size | 离群局部化、group grid 粗且菜单允许时考虑缩小；增加 scale/zero metadata，实际 bpw 与运行性能要重测 |
| Symmetric / asymmetric | dense 范围偏斜可试非对称；专家限定对称；当前两者都存 scale 和 packed zero，不能说非对称额外增加 metadata |
| BF16 exception | 允许混精度且完整 serving unit 的修复干预显示值得花 bit 时考虑；要测组合收益，局部误差不等于修复价值；增加内存/带宽并可能改变吞吐 |
| Expert coverage | 所有校准方法都要检查；token 少于宽度提示 rank 风险，超过也不保证独立信息足够；先改善相关领域的路由覆盖 |
| Served scale | 正确性条件：code 应按实际 served dtype/grid 选出；导出后 cast scale 会破坏原 feedback，不能作为选算法替代品 |
| Small differences | 固定 text/ref/engine 比 KL；sampled generation 使用 paired prompt/seed，单列完成与循环；小差异先看重复波动，不无限扩参数 |

## 4. capability 中不可用算法的用途与边界

这些条目解释 Quark 的能力和当前搜索的排除原因。没有把它们解锁为本轮合法 recipe。

| 算法 | 从代码确认的目标与作用 | 优点 | 缺点 / 当前为什么不选 |
|---|---|---|---|
| Qronos | 用量化输入 H 与 float/quantized cross moment G 逐列重建，针对 upstream drift | 另一种非对称重建机制；无推理 correction branch | 成对 forward、平方矩阵与数值稳定化成本；本 method sheet 明确 deferred |
| SVDQuant | 将权重拆成低秩分量＋量化 residual，并在 forward 加回 correction | rank 可调的容量/精度取舍，较大分量由高精度分支承载 | SVD 成本及额外推理分支；此 native W4A16 loader/kernel 不支持该分支，deferred |
| Local-Hessian | 按 block 的 `rᵀHr` 搜索 FP4 可部署 scale | 保留 block 内相关项，不用 full-layer inverse | 忽略跨 block 项，仍需校准；当前代码支持 MXFP4/NVFP4，不是整数 W4A16 |
| SmoothQuant / `smooth` | 按 activation/weight max 和指定 exponent 平衡两侧量化难度 | 可折叠，无逐候选 reconstruction exponent 搜索 | 当前只量化权重，无 activation quantizer；不作为本工具集的算法提供 |
| AutoRound | signed-gradient 学 rounding offset 与可选 clip 参数，以 block reconstruction 为目标 | 可优化非最近邻 rounding，不求 full Hessian inverse | 迭代优化、过拟合和 wrapper/export 代价；本搜索排除 tuning |
| Blockwise tuning | 用梯度使量化 block 逼近 float block | 可调整选定权重 | 训练预算与数据依赖；排除 tuning |
| Blockwise joint tuning | 除权重外共同学习 scale/zero 等量化参数 | 增加优化自由度 | 优化与导出边界更复杂；排除 tuning |
| OSSCAR | 基于输入/输出重建统计选择保留的结构化通道 | 以裁剪容量换计算量 | 改变模型容量和结构；不是保持架构的 W4A16 量化 |
| TwoBitScalar | 四个 scalar level 的 per-group scale 搜索，可做 activation scaling | 面向四级/2-bit 表示的额外压缩方向 | 舍入和 clipping 损失，需要对应存储/运行支持；不是当前 W4A16 格式 |

对 deferred/excluded/unsupported 方法，“不能在本轮选择”是作用域或实现准入结论，不代表算法在其他场景没有用。

## 5. 代码证据与发现的文档修正

以下路径相对 Quark 源码的 `quark/torch/`，审阅的是工作区实际实现，而非只阅读论文摘要或算法名字。

| 证据位置 | 支撑的结论 |
|---|---|
| `quantization/observer/observer.py:279`、`:1089` | symmetric/asymmetric min/max、group layout 和 RTN 的 data-free 目标 |
| `algorithm/imatrix/collector.py:47`、`:98` | mean-square 向量、blockwise float forward、batch min_rows 和 sparse experts |
| `algorithm/imatrix/apply.py:54`、`:178`、`:209` | Imatrix 组合禁止、统计项 shape/coverage 与 require_all |
| `quantization/observer/imatrix_observer.py:75`、`:99`、`:124` | scale/zero 搜索、served rounding 后的逐组 min/max safeguard、全零重要性处理 |
| `algorithm/gptq/gptq.py:476`、`:563`、`:685`、`:697` | 输入 Hessian、dead/cold experts、IW 实际 coverage 与 scale 搜索调用 |
| `algorithm/gptq/gptq.py:62`、`algorithm/common.py:306`、`:546` | factorization/retry、static scale 和已量化前缀的校准 |
| `algorithm/rotation/rotation.py:762`、`:820`、`:941` | R1、norm fold 和 reader/writer 的离线融合 |
| `algorithm/rotation/rotation_utils.py:58` | smaller rotation 的 block-diagonal reshape、float64 乘法和 dtype 回写 |
| `algorithm/awq/auto_smooth.py:241`、`:280` | max statistic、十候选、MSE/MAE/RMSE proxy 和后续保留 float weights |
| `algorithm/awq/scale.py:160`、`:228` | norm/Linear pair scale 折叠与 GQA tie |
| `algorithm/awq/awq.py:319`、`:421`、`:443`、`:506` | mean statistic、二十候选、q/k exclusion、512-token clip 与 float-stream 输入 |
| `algorithm/gptaq/gptaq.py:75`、`:103`、`:127`、`:305` | paired statistics、alpha correction、discrete column update、routing replay |
| `algorithm/qronos/qronos.py:46`、`:249`、`:298` | H/G、谱相关 damping 与非对称 reconstruction update |
| `algorithm/svdquant/svdquant.py:231`、`:241`、`:291` | SVD 分解和 correction forward 真的增加分支 |
| `algorithm/local_hessian/local_hessian.py:40`、`:79`、`:134` | FP4 quantizer 准入、block quadratic form 和可部署 scale 搜索 |
| `algorithm/awq/smooth.py:119` | 无 reconstruction 搜索的 activation/weight-max 平衡公式 |
| `experimental/torch/autoround/autoround.py:75` | rounding/clip 参数的 signed-gradient 重建优化 |
| `algorithm/blockwise_tuning/blockwise_tuning.py:38`、`algorithm/blockwise_joint_tuning/processor.py:84` | float target、梯度重建和 joint quantization 参数学习 |
| `algorithm/osscar/osscar.py:67` | pruning ratio、保留通道数与重建解 |
| `experimental/torch/twobitscalar/twobitscalar.py:32`、`:56` | 四级 scale 搜索及 2-bit representation |

本次同时修正了选择相关的过强表述：

1. **GPTAQ alpha：** 删除“alpha=1 保证 calibration objective 最小”“误差随 alpha 单调”的说法；代码是带 damping、离散舍入和 block update 的近似 solver。
2. **Rotation block：** 删除 smaller block 与 full-width 具有相同 group statistics 的说法；实际只混合当前 block，需单独测量。把“所有 group range 一定下降”改为可能改善而非保证。
3. **格式成本：** 当前 native symmetry 两种都存 zero point；缩小 group 增加 metadata，单改 symmetry 不增加该项成本。
4. **GPTQ block size：** 改为主要执行/工作空间选项，不承诺浮点产物严格无变化。
5. **Packed-IW：** 旧版 Quark 中 fused expert weight 会跳过 IW；quark/0003 已修复，选择指导和 quark-bugs 均已改为修复后的说明，并提示旧结果只覆盖了 dense 模块。

## 6. 后续搜索建议

优先用预算回答不同机制的问题，再深入相近参数；不规定所有模型都要穷举全部算法。

对于宽泛的算法搜索，可以考虑 RTN reference、独立 Imatrix、GPTQ/IW、AWQ，再根据观测加入 R1、ASQ、GPTAQ。每个候选明确与哪个 recipe 对比、只改变什么机制；同一张方法卡里的两个实现仍需分别记录。

为有希望却未构建的分支记录具体原因，例如组合不兼容、格式菜单不允许、校准欠缺、pilot 无收益、剩余时间不够。把“没测”与“测过没有有效改善”分开；ASQ 的某个 order/map、旋转 AWQ 的结果，不代表整个算法家族被排除。构建预算包含加载、导出和最终验证，不能只按 collector/solver 的复杂度估算。

## 7. 本次交付与验证

- 新增可复用英文指导：[method-selection.md](../../packages/qda-quark/src/qda_quark/wiki/method-selection.md)。
- 更新 skill 入口与 capability/selection 的指引，并修正相关方法卡的过强效果表述。
- 新增本中文审计汇总，不重写历史测试报告或运行 skill 快照。
- 验证记录见同目录 [method-selection-validation.txt](method-selection-validation.txt)：使用本轮环境生成临时 skill，运行已有 wiki 校验，并验证文档链接和入口，不重新量化模型。
