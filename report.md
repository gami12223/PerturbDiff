# 对照细胞的表达波动能否指导 PerturbDiff 的采样选点？

[论文正式页面](https://proceedings.mlr.press/v306/yuan26d.html) · [文献审查](related_work.md) · [评测前约定](course/protocol.md) · [逐扰动结果](results/test/scores.csv) · [一键运行](course/run.ps1)

## 摘要

在冻结 PerturbDiff 权重、固定 100 次去噪更新的条件下，利用同批次对照细胞的基因表达波动分配采样时刻，能否比简单的全程等间隔采样更准确地预测细胞群体？本研究按批次内标准差定义信噪角，以角度变化的累计弧长选点，并重新计算跨步转移系数。在 Replogle 的 HepG2 完整测试划分上，共评测 380 个扰动、26,878 个细胞。对照尺度法的平均能量距离为 1.5461，较仓库默认前缀的 2.0087 降低 23.0%，但高于全程均匀的 1.5182 和单位尺度的 1.5338。与全程均匀相比，配对均差为 +0.0279，95% 重抽样区间为 [0.0161, 0.0398]。**对照方差选点未带来预期的额外收益。** 全程均匀采样的群体距离最低，默认前缀的表达变化相关性最高。结论限于一个公开检查点、一个采样种子和已知细胞系中的留出扰动。

**关键词**　单细胞扰动预测，分布生成，扩散模型，DDIM，能量距离

## 1　研究问题与原论文贡献

给定同一实验批次的 32 个 HepG2 对照细胞、细胞系标签、批次和目标扰动，PerturbDiff 从一张随机噪声矩阵出发，每一步都估计处理后 32 个细胞在 2,000 个高变基因上的表达。最后得到的是一组可能的处理后细胞。单细胞测序会破坏样本，因此没有依据把输出的第一个细胞与实测的第一个细胞逐一配对。这也是本研究在整个扰动群体上评价生成质量的原因。

### 1.1　原作者解决的问题

[Yuan 等，ICML 2026](https://proceedings.mlr.press/v306/yuan26d.html) 指出，即使已知细胞背景和扰动类型，不同微环境及未观测的批次因素仍可能改变整群细胞的响应。仅学习一个固定的条件分布，会遗漏这些分布之间的变异。论文的主要贡献包括以下四方面。

1. **将群体分布本身作为随机变量。** 用核均值嵌入将每个分布表示成再生核希尔伯特空间中的一个点，对这些点定义条件扩散。这样可以刻画相同已知条件下多种可能的响应分布。
2. **给出可计算的训练方法。** 在经验细胞集合上，核均值嵌入的平方距离等于最大均值差异的平方。作者用能量距离核比较稀疏的高维群体，并加入逐细胞重建误差。对于加噪过程，论文在核特征映射一阶近似下说明了细胞空间的独立高斯噪声怎样诱导函数空间的随机扰动。MM-DiT 通过联合注意力处理扰动与对照两个分支。
3. **扩大训练先验的覆盖范围。** 作者将扰动训练集与 CellxGene 中约 6,100 万个细胞结合，先学习给定细胞背景下的边缘分布，再微调到特定扰动任务。作者报告预训练模型有一定零样本预测能力，在扰动数据稀缺时微调优于从头训练。
4. **跨任务验证。** 作者在 PBMC、Tahoe100M 和 Replogle 三个基准上，分别评估信号、药物和遗传扰动，比较 14 项指标，报告了总体竞争力。具体到 Replogle，若干指标仍由 STATE 领先，见表 1。

### 1.2　本研究的切入点

论文附录 B.2.2 从标准高斯噪声开始，用递减时间序列进行 DDIM 采样。[公开配置](configs/rawdata_diffusion_sampling.yaml#L30-L42)指定 100 步，[循环](src/models/diffusion/diffusion_sampling.py#L565-L571)从索引 99 逐步走到 0。公开检查点的训练时间轴却有 1,000 步。记零基索引 $t$ 的累计信号系数为 $A_t$。实测 $A_{99}=0.897018$，此处训练噪声标准差约为 0.321，而 $A_{999}=0.00004036$，对应标准差约为 1。相同的标准高斯矩阵搭配不同的时间标签，会给去噪器不同的信噪条件。这个差异提供了可检验的动机，无法由此反推论文表格实际采用了哪张时间表。

本研究固定作者公开的从头训练权重，**只改变推理所访问的时间点及其跨步转移系数**。问题分两层。首先，在相同预算下覆盖完整训练时间轴是否比默认前缀更好？其次，若已覆盖完整时间轴，对照群体的逐基因波动能否带来额外收益？

## 2　相关工作与假设

[DDIM 第 4.2 节](https://arxiv.org/pdf/2010.02502#page=5) 允许沿训练时间轴的子序列采样。[Lin 等](https://arxiv.org/abs/2305.08891) 区分了训练终点残留信号和推理没有从最后时刻开始两个问题。为检验覆盖整条时间轴的效果，我们在默认前缀外加入全程均匀采样。

[Align Your Steps 定理 3.1](https://arxiv.org/html/2404.14507v1#S3.SS1) 在各向同性高斯假设和指定求解器下给出了等角选点的解析解。本文的单位尺度法在取整前使用相同的角度坐标。[Benita 等](https://arxiv.org/html/2502.00180v3) 进一步考察协方差谱与日程设计的关系。因此，等角选点和按方差设计日程均有先例。本研究只考察一个具体假设，能否用未处理细胞的批次内标准差估计各基因的信号尺度，再把跨基因角增量汇总为一张时间表。该近似忽略了基因间协方差，且对照尺度可能无法代表处理后的信号尺度。

[文献 Agent](agent/) 的两次归档调用以 3 篇论文为起点，根据模型提出的 5 组检索词新增 15 条去重题录，另有 2 条程序指定的文献和 1 份独立专利笔记。[机器初稿](agent/record/draft.md)遗漏了单细胞 DDIM 工作，并把重选推理时刻与改变训练日程混淆。[相关进展综述](related_work.md)结合原文、源码和配对结果核对了这些判断，并区分了最初检索与后续补查。

**可推翻的假设。** 预先要求对照尺度法相对于默认前缀、全程均匀和单位尺度三种采样的能量距离均差，配对 95% 区间上界都小于零。只要其中一项不满足，就不能支持完整假设。另比较直接复制同批次对照，以判断模型本身是否有应用收益。方法和判据固定后再读测试表达，未据测试结果调节时间表。

## 3　方法

![从原论文的群体建模与训练，到本研究新增的推理选点](figures/workflow.png)

*图 1　蓝色标出原论文的核心方法，绿色标出本研究新增的计算。虚线表示训练关系，实线表示推理依赖，匹配对照在训练时同样可用。图示采用从头训练的检查点，未经过边缘预训练。可编辑的[流程图源文件](course/workflow.dot)。*

### 3.1　群体与去噪目标

用 $B_0$ 表示一组真实扰动细胞，用 $C$ 表示匹配的对照细胞。条件 $c$ 包含细胞系与批次，扰动标签记为 $\tau$。核为 $k$ 时，分布 $P$ 的核均值嵌入为 $\mu_P$。本文沿用原论文式 (7) 的经验分布对应关系，以及附录式 (27) 至 (29) 的实现。

```math
\mu_P=\mathbb{E}_{x\sim P}[k(x,\cdot)],\qquad
\|\mu_P-\mu_Q\|_{\mathcal H_k}^2=\mathrm{MMD}_k^2(P,Q).
```

```math
A_t=\prod_{u=0}^{t}(1-\beta_u),\quad
B_t=\sqrt{A_t}\,B_0+\sqrt{1-A_t}\,\epsilon,\quad
\widehat B_0=f_\theta(B_t,t,C,c,\tau).
```

其中 $\epsilon$ 的各元素服从独立标准正态分布。论文式 (30) 将群体损失与重建误差相加。重建项比较训练时从真实细胞加噪得到的输入与其干净目标，因此不需要配对处理前后的细胞。本研究保持模型参数不变。

### 3.2　用对照尺度分配采样点

设 $x_{ig}$ 是输入尺度上对照细胞 $i$ 的第 $g$ 个基因表达，批次 $b$ 有 $n_b$ 个细胞。先按批次中心化，再合并平方离差。直接用全体方差会把批次均值差也计入细胞内在变异。

```math
s_g^2=\frac{\sum_b\sum_{i\in b}(x_{ig}-\bar{x}_{bg})^2}{\sum_b(n_b-1)}.
```

记 $G_+$ 为批次内方差大于零的基因集合。对每个入选基因，若用 $s_g$ 估计干净信号的标准差，则前向过程中信号项与噪声项的标准差分别为 $s_g\sqrt{A_t}$ 与 $\sqrt{1-A_t}$。用噪声标准差与信号标准差之比的反正切定义信噪角。

```math
\theta_{tg}=\arctan\left(\frac{\sqrt{1-A_t}}{s_g\sqrt{A_t}}\right),\qquad g\in G_+.
```

由于 $s_g>0$ 且 $0<A_t<1$，分母为正。上式与[代码中 `np.arctan2` 的写法](course/schedule.py#L31-L36)等价。零方差基因的角度恒定，计算前已排除。将每个训练步各基因角度变化的均方根累加，得到离散曲线长度。

```math
L_0=0,\qquad
L_t=\sum_{u=1}^{t}\sqrt{\frac{1}{|G_+|}\sum_{g\in G_+}
(\theta_{ug}-\theta_{u-1,g})^2}.
```

在 $[0,L_{999}]$ 上取 100 个等距目标，反插值得到对应的训练索引。取整后的第 $j$ 个内点限制在 $[i_{j-1}+1,1000-100+j]$，两端固定为 0 与 999。这保证索引互异，并给后续点留足位置。离散限制可能破坏精确等弧长，尤其当大量理想点集中在相同的早期时刻。单位尺度消融将 $s_g$ 全部置为 1。

### 3.3　跨步转移及其保证

对升序网格 $i_0,\ldots,i_{99}$，令 $a_j=A_{i_j}$，并约定 $a_{-1}=1$。在新网格上使用以下转移系数，同时将 $i_j$ 传给原有的时间嵌入层。

```math
\beta'_j=1-\frac{a_j}{a_{j-1}},\qquad
\prod_{\ell=0}^{j}(1-\beta'_\ell)=
\prod_{\ell=0}^{j}\frac{a_\ell}{a_{\ell-1}}=A_{i_j}.
```

乘积中的中间项恰好相消，因此每个入选时刻的前向累计信号系数保持不变。实际推理从大索引向小索引运行。在分类器自由引导和阈值截断之后，记干净估计为 $\widehat B_0$，采样器重新计算噪声并更新状态。

```math
\widehat\epsilon_j=\frac{B_{i_j}-\sqrt{a_j}\widehat B_0}{\sqrt{1-a_j}},
\qquad B_{\mathrm{next}}=\sqrt{a_{j-1}}\widehat B_0+
\sqrt{1-a_{j-1}}\widehat\epsilon_j .
```

上式只保证前向边缘系数一致。减少求解步数、改变自条件历史、预测误差和截断均可能影响生成结果。它没有给出能量距离的最优性保证。

## 4　实验设计

**数据与划分。** 使用[作者预处理数据](https://huggingface.co/datasets/katarinayuan/PerturbDiff_data/tree/10654f24cfb539d619e8221ec61eb7e878364cec)、[原始留出清单](configs/data/perturb_data/replogle.yaml#L17-L22)和[原始切分逻辑](src/data/split_strategy.py#L134-L155)。[逐行核验](course/audit.py)直接调用[上游 Replogle 所用的划分函数](src/data/split_strategy.py#L107-L206)。三个集合的行号完全一致。643,413 个细胞中有 39,165 个对照，其余为 572,545 个训练、4,825 个验证和 26,878 个测试扰动细胞，匹配原论文表 2。HepG2 提供 4,976 个对照，验证与测试分别包含 60、380 个实际有观测的扰动，均覆盖 56 个批次。测试集每个扰动有 30 至 433 个细胞，中位数为 54.5。详见[划分记录](results/split.json)。

**泛化范围。** 论文附录 A.2.3 写明训练包含约 30% 的 HepG2 扰动。按公开切分后 HepG2 中实际出现的不同扰动标签计，训练有 900 个，验证有 60 个，测试有 380 个，训练占 900/1,340，即 67.2%。这与 30% 的文字描述不同，公开材料不足以确定二者是否使用了相同的筛选阶段和分母。本文按公开清单评测，不据此断言权重训练时每条数据都被访问。测试标签中有 372/380 在其他细胞系的训练数据里出现过。本实验检验已知细胞系中留出的组合，与原论文附录图 21 的整株留出实验不同。

未使用测试表达来确定选点，生成计划需要知道目标各扰动的批次组成和样本量。高变基因来自作者预处理，本研究没有重新执行基因筛选。

**对照与计算预算。** 使用[公开检查点](https://huggingface.co/katarinayuan/PerturbDiff_release_ckpt/tree/c33e578bf50445ce2516198a97bbef787bde6425)中的 `from_scratch_replogle.ckpt`，记录步数为 160,000，共 111,435,888 个参数。按照[上游加载器](src/apps/sampling/sampling_setup.py#L151)，严格加载 `state_dict`，不另行替换为 EMA 权重。无训练、微调或验证选模。上游仅添加公式注释，本次编写独立的全划分加载和评测程序，以覆盖所有测试细胞。

| 简称 | 采样方案 | 目的 |
|---|---|---|
| Default | 作者默认循环，从 99 到 0 | 保留仓库默认行为 |
| Uniform | 999 到 0 全程等间隔取整 | 检验改变起点和步长的合并效果 |
| Unit | 全程等角，固定单位标准差 | 去掉对照方差估计 |
| Control | 全程按批次内对照尺度分配步数 | 本研究完整方案 |
| Copy | 直接返回同批次对照细胞 | 不使用生成模型的参照 |

四种生成方案各执行 100 次确定性 DDIM 更新，每次需要有条件和去元数据条件两次网络前向。引导强度为 1，DDIM 随机性参数取 $\eta=0$，截断阈值为 0.0001。按扰动名和 `gem_group` 分组，每 32 个细胞为一套，不足时仍生成 32 个，只保留所需数量。每套从同批次对照有放回抽取 32 个细胞。种子 2026，相同位置的生成方法共用抽样和初始噪声，Copy 直接取同一份对照。批起点偏移会进入随机种子，复算应保留每批 64 套的设置。预处理取 `X_hvg` 除以 10，评分前乘回 10。

测试数据包含 13,219 个扰动与批次组合，其中 6,506 个仅有一个实测细胞，最大组也只有 22 个细胞。每种生成方案共生成 423,008 行，保留与实测样本量相同的 26,878 行。这样保留了批次构成，代价是约 93.6% 的输出行不参与评分。网络仍通过联合注意力使用完整的集合。

**主要指标。** 对每个扰动分别取观察细胞 $X$、预测细胞 $Y$ 和各自的独立经验抽样 $X',Y'$，计算原论文式 (32) 的能量距离。使用欧氏范数，经验均值包含对角线，距离越小越好。

```math
\mathrm{ED}=2\mathbb E\|X-Y\|_2-\mathbb E\|X-X'\|_2-\mathbb E\|Y-Y'\|_2.
```

**次要指标。** RMSE 比较两组平均表达向量。变化相关 $r$ 是两组均值各自减去全部 HepG2 对照均值后的跨基因 Pearson 相关。SD 误差为逐基因群体标准差绝对差的均值，非零率差为整个表达矩阵中正值比例的绝对差。仅相关系数越高越好。ED 是多维欧氏距离的组合，RMSE 与 SD 误差使用还原后的对数表达尺度。

**统计单位。** 对不同扰动等权平均。对每种比较，以扰动为单位，在同一扰动内取 Control 减去参照的差，再有放回重抽样 5,000 次，报告均差及 2.5% 和 97.5% 分位数，种子 712。胜率只统计严格占优的扰动。区间描述这个面板内的异质性，未对多项比较校正，也没有覆盖不同训练种子、细胞系或实验批次的全部不确定性。

**补充诊断。** 首个验证样例完成后、完整验证集汇总和测试推理前，增加了[离散程度与去对角线分析](course/secondary.md)。每组各有 $n$ 个细胞，若实测和生成组内不同下标间的平均距离分别为 $D_X,D_Y$，则包含对角线的 ED 比不含对角线的估计量大 $(D_X+D_Y)/n$。这项差别会影响离散程度不同的方法，尤其在小样本扰动上。去对角线估计可为负，本文只用它检查排序对估计方式的敏感性。

## 5　结果与讨论

### 5.1　论文原表和本机评测的区别

表 1 摘录原论文表 4 的 Replogle 部分。作者在不同模型间比较 14 个指标。下面仅展示其中 5 项，均为论文报告值。

| 论文报告的模型 | R² ↑ | DirAgr ↑ | PDCorr ↑ | MSE ↓ | MAE ↓ |
|---|---:|---:|---:|---:|---:|
| PerturbDiff（从头训练） | 0.984 | 0.702 | 0.340 | 0.0147 | 0.081 |
| PerturbDiff（微调） | 0.988 | 0.723 | 0.376 | 0.0146 | 0.079 |
| STATE | 0.998 | 0.778 | 0.437 | 0.00640 | 0.055 |

本机实验固定同一权重，在同一批目标细胞上改变采样算法。指标聚合和采样预算与原表有别，表 2 的 RMSE 不能直接平方后与表 1 的 MSE 对照。

### 5.2　验证样例和全验证集

[单样例](figures/smoke.png)按预定顺序取 ALG11。32 个实测细胞分布于 26 个批次。默认采样下，生成与实测的平均逐基因标准差之比为 1.231（FP32）和 1.235（BF16），均值向量 RMSE 分别为 0.1308 和 0.1305。两种精度都提示该样例的群体波动偏大。这一检查不能保证所有扰动的精度差都很小。

在[完整的 60 个验证扰动](results/validation/means.csv)上，Default、Uniform、Unit、Control、Copy 的平均 ED 依次为 1.9760、1.4596、1.4699、1.4643 和 1.5292。Control 相对 Default 的差为 −0.5117，95% 区间为 [−0.6095, −0.4152]，相对 Uniform 则为 +0.0047，区间为 [−0.0242, +0.0337]。默认方案的平均标准差比为 1.218，Control 降至 1.114。验证集支持进一步检查时间范围的作用，但没有证明对照尺度能胜过全程均匀采样。随后按相同规则评测测试集。

### 5.3　测试集上的整体表现

表 2 为本机实测结果，每个数值均按 380 个扰动等权汇总。原始精度见[均值表](results/test/means.csv)和[1,900 条逐扰动评分](results/test/scores.csv)。非零率差以百分点表示。

| 方法 | ED ↓ | RMSE ↓ | 变化相关 ↑ | SD 误差 ↓ | 非零率差 ↓ | 用时（秒） |
|---|---:|---:|---:|---:|---:|---:|
| Default | 2.0087 | 0.1184 | **0.3473** | 0.1194 | **2.26** | 1,687.2 |
| Uniform | **1.5182** | **0.0992** | 0.3262 | 0.1041 | 5.42 | 1,686.3 |
| Unit | 1.5338 | 0.0999 | 0.3241 | 0.1047 | 5.38 | 1,666.3 |
| Control | 1.5461 | 0.1004 | 0.3189 | 0.1057 | 5.48 | 1,676.8 |
| Copy | 1.6031 | 0.1055 | 0.0123 | **0.0514** | 2.75 | 3.5 |

![四种时间表以及测试集五种方案的能量距离](figures/schedules.png)

*图 2　左图为每次反向更新访问的原训练索引。右图为各方法在 380 个扰动上的 ED，粗线表示四分位区间，空心圆为中位数，菱形为均值。*

[实测网格](results/test/run.json)说明了差异的来源。模型输入除以 10 后，批次内对照标准差的中位数仅为 0.03047。Default、Uniform、Unit、Control 落在索引 0 至 99 的更新次数分别为 100、10、21、92。Control 第一次就从 999 跨到 449，后面有 91 个点连续覆盖 90 到 0。它与 Default 共享大量低噪声步骤，但从高噪声端起步。小尺度使角度在高噪声端很早接近上限，整数约束进一步压缩了可调空间。大跨度会不会损失高噪声端的信息，需要单独控制首步长度才能判断。

**事后网格检查。** 若只对 100 个理想位置分别就近取整，Control 仅产生 52 个不同索引。第 3.2 节的互异约束使 90 个位置偏离就近取整值，实际仍执行 100 次更新。另用所有基因标准差的中位数作为单一尺度，约束前与 Control 同位置同索引的点有 45 个，约束后增至 92 个。两者的差异集中在反向采样的第 2 至 9 次更新。中位数方案仅构造了网格，未评测生成效果。见[逐点对照与图示](related_work.md#3整数时间轴保留了多少尺度差异)和[索引表](agent/grid_audit.csv)。

表 3 给出 Control 相对各方案的[配对差](results/test/paired.csv)。负值表示 Control 的 ED 较小，胜数即差值严格小于零的扰动数。

| 参照 | ED 均差 | 95% 配对区间 | 胜数 / 380 | 胜率 |
|---|---:|---:|---:|---:|
| Default | −0.4625 | [−0.5003, −0.4259] | 346 | 91.1% |
| Uniform | +0.0279 | [+0.0161, +0.0398] | 154 | 40.5% |
| Unit | +0.0123 | [+0.0012, +0.0235] | 180 | 47.4% |
| Copy | −0.0570 | [−0.1592, +0.0407] | 109 | 28.7% |

**主要结果。** Uniform 在 354/380 个扰动上优于 Default，平均 ED 低 24.4%。Control 也优于 Default，但相对 Uniform 和 Unit 的差值区间都在零以上，未通过预设判据。起点与步长共同改变，尚不能将全程网格相对前缀的差异单独归因给起点。对该检查点，若主要目标为降低平均 ED，推荐全程均匀采样。

![按扰动比较对照尺度与其他方法](figures/paired.png)

*图 3　左图为 380 个扰动的配对 ED 差的经验累积分布。右图每点对应一个扰动，横轴为 Uniform，纵轴为 Control。落在对角线下方表示 Control 更好。*

**为什么有的指标变好，有的变差？** 从 Default 到 Uniform，平均逐基因标准差之比从 1.215 降到 1.111，说明生成群体过度分散的程度减轻。与此同时，实测非零率均值为 44.67%，Default 为 44.19%，Uniform 为 50.02%。Uniform 的平均表达误差较低，但相对对照的表达变化相关从 0.3473 降至 0.3262。相关系数衡量去中心化后向量的方向，群体距离还受到整体偏移及群体内部差异影响。这些量可以朝不同方向变化，不能把较低的 ED 解读成更准确的基因响应方向。

**对照方差的作用有多大？** 将 ED 拆开，Control 的两倍跨群体平均距离是 47.8909，Uniform 为 47.8594，前者增加 0.0314。两种生成群体的组内距离只相差 0.0036，实测组内距离相同。两项相抵后，Control 仍多出 0.0279。排除组内对角线后，Uniform、Unit、Control、Default 的 ED 依次为 0.6285、0.6429、0.6562、1.0703，排序保持。见[分解均值](results/test/diagnostic_means.csv)与[逐项分解](results/test/diagnostics.csv)。

**复制对照构成了实质挑战。** Control 相对 Copy 的平均差为负，但配对差中位数为 +0.2231。少数较大改善可以拉低均差，而在 271 个扰动上 Control 没有胜出。Copy 对群体离散程度的拟合较好，却几乎不能预测表达变化方向，相关仅为 0.0123。仅报告均值将掩盖这一差别。

### 5.4　典型改善和失败案例

![三个预先规定的排序位置对应的响应及分布对照](figures/examples.png)

*图 4　按 Control 减 Uniform 的 ED 差排序，选第 1、191 和 380 位，见[样例清单](results/test/cases.csv)。上排展示各扰动实测平均表达相对对照变化绝对值最大的 24 个基因，横坐标按变化幅度排序，仅用于展示。下排为各细胞至全体 HepG2 对照中心的欧氏距离累积分布。各列单独定标。*

| 扰动 | 细胞数 | Uniform ED | Control ED | 差值 | Copy ED |
|---|---:|---:|---:|---:|---:|
| RPL28 | 31 | 3.1285 | 2.5611 | −0.5674 | 1.6202 |
| RPL30 | 44 | 1.6323 | 1.6515 | +0.0192 | 5.5028 |
| VARS2 | 30 | 5.8348 | 6.7629 | +0.9280 | 1.3826 |

RPL28 的最佳相对改善伴随 RMSE 从 0.1603 降至 0.1397，但仍未超过复制对照。居中的 RPL30 在两种生成方案下变化相关均超过 0.90，均比复制对照更接近实测群体。VARS2 的两种生成方案都将细胞推得离对照中心过远。Control 的两倍跨群体平均距离比 Uniform 增加 1.490，生成组内距离只增加 0.562，最终 ED 增加 0.928。其 RMSE 也由 0.2417 升至 0.2682。这个反例说明，仅改变同一细胞系通用的时间网格，可能加重特定扰动的幅度偏差。上述差异是观测值，未识别其生物学原因。

### 5.5　计算代价与局限

验证用时 1,091.01 秒，完整测试用时 6,745.65 秒，约 112.4 分钟。四种生成方案每种各 207 个批次，每批 100 次更新、每次两次网络调用，每种共 41,400 次批量前向。PyTorch 记录的单方案峰值张量分配均为 776.1 MiB，未包含显卡驱动及其他进程。表 2 的分项时间覆盖生成与回传，整轮时间还含评分与写盘，不含下载和初始模型加载。Copy 的时间包含共用的条件构建，未调用去噪器。

本实验仅用一次配对推理。不同扰动共享批次、对照池和模型，区间不能代替独立训练重复。一个细胞系共享一张对照网格，未建模处理后方差与基因间相关性。验证对照尺度是否能在其他权重和细胞系上受益，仍需独立条件下的实验。

## 6　结论

在这套公开划分和 100 步预算下，全程均匀采样改善了平均群体距离和平均表达误差。对照尺度法未超过全程均匀及单位尺度方案，完整假设被推翻。若任务更看重相对对照的变化方向，应保留默认前缀作重要对照。生成方案在不少扰动上还不及直接使用匹配对照，后续工作应同时检验跨群体偏移和组内离散程度。

## 参考文献

1. Xinyu Yuan, Xixian Liu, Ya Shi Zhang, Zuobai Zhang, Hongyu Guo, Jian Tang. [PerturbDiff: Functional Diffusion for Single-Cell Perturbation Modeling](https://proceedings.mlr.press/v306/yuan26d.html). ICML, 2026. PMLR 306, 151890–151937. 本文公式编号按[作者预印本](https://arxiv.org/abs/2602.19685)及其附录。
2. Jiaming Song, Chenlin Meng, Stefano Ermon. [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502). ICLR, 2021.
3. Shanchuan Lin, Bingchen Liu, Jiashi Li, Xiao Yang. [Common Diffusion Noise Schedules and Sample Steps Are Flawed](https://doi.org/10.1109/WACV57701.2024.00532). WACV, 2024.
4. Amirmojtaba Sabour, Sanja Fidler, Karsten Kreis. [Align Your Steps: Optimizing Sampling Schedules in Diffusion Models](https://proceedings.mlr.press/v235/sabour24a.html). ICML, 2024.
5. Roi Benita, Michael Elad, Joseph Keshet. [Spectral Analysis of Diffusion Models with Application to Schedule Design](https://doi.org/10.52202/085713-0077). NeurIPS, 2025. [作者稿](https://arxiv.org/abs/2502.00180v3)。

## 附录 A　公式与源码对照

行号对应本仓库当前版本。式 (10) 至 (26) 属于附录中的理论论证。实现直接使用细胞空间的等价目标或近似过程，没有为每条证明中间式分配独立运算。

| 原论文位置 | 变量与含义 | 计算位置及实现差异 |
|---|---|---|
| 式 (1)、(31) | 干净细胞与预测值间的平方差 | [diffusion_training.py 128–131](src/models/diffusion/diffusion_training.py#L128-L131) 对非批维求均值。 |
| 式 (2)、§4.2 | 条件随机分布与经验细胞集合 | [dataset_core.py 80–99](src/data/dataset/dataset_core.py#L80-L99) 整理集合维度，没有显式存储无限维核均值。 |
| 式 (3)、(4)、(27) | $A_t$、前向边缘与实际噪声 | [累计系数 96–101](src/models/diffusion/diffusion_core.py#L96-L101) 与[加噪 227–236](src/models/diffusion/diffusion_core.py#L227-L236)。代码 0 对应论文第 1 步。 |
| 式 (5)、(6) | 从无条件目标到给定对照和标签的预测 | [条件编码 194–197](src/models/lightning/lightning_module.py#L194-L197)、[网络 256–280](src/models/cross_dit/cross_dit_main.py#L256-L280)，在细胞空间实现。 |
| 式 (7)、(8)、(32) | 用 MMD 和重建项匹配群体 | [损失构造 77–78](src/models/lightning/lightning_module.py#L77-L78)、[训练计算 128–131](src/models/diffusion/diffusion_training.py#L128-L131)。GeomLoss 的 energy 约为式 (32) 的一半，另有数值平滑。本研究[按原式评测](course/metrics.py#L10-L25)。 |
| 式 (9) | 边缘预训练只保留背景信息 | [covariate_encoding.py 287–299](src/models/covariate_encoding.py#L287-L299) 的 non 分支可将扰动索引置零。本实验的 GenePT 分支读取扰动标签。 |
| 式 (28)、§4.5 | 干净集合预测与联合注意力 | [联合注意力 73–76](src/models/cross_dit/cross_dit_blocks.py#L73-L76) 在特征维拼接两个分支，然后拆开。[输出层 278–283](src/models/cross_dit/cross_dit_main.py#L278-L283) 施加非负约束。 |
| 式 (29) | 干净预测换算为噪声 | [diffusion_core.py 146–152](src/models/diffusion/diffusion_core.py#L146-L152) 用累计系数倒数改写。 |
| 式 (30) | 总损失与权重 | [lightning_module.py 258–264](src/models/lightning/lightning_module.py#L258-L264) 给 MMD 乘系数，附录给 MSE 乘系数。本检查点启用 MSE，MMD 系数为 1。 |
| 式 (33)、算法 1 | 自条件、元数据与对照丢弃 | [diffusion_training.py 184–208](src/models/diffusion/diffusion_training.py#L184-L208) 一半概率先做无梯度预测。论文训练伪代码一直保留对照，公开检查点的 `p_drop_control` 为 0.5。[推理时](src/models/diffusion/diffusion_sampling.py#L59-L66)仅在它等于 1 时清空对照。 |
| 式 (34) | DDIM 转移及时间范围 | [更新 265–274](src/models/diffusion/diffusion_sampling.py#L265-L274) 和[索引 565–570](src/models/diffusion/diffusion_sampling.py#L565-L570)。循环对每个索引执行一次更新，最后回到干净状态。 |
| 式 (35)、算法 2 | 条件和去条件预测的引导权重 | [引导 106–125](src/models/diffusion/diffusion_sampling.py#L106-L125) 与[自条件 595–598](src/models/diffusion/diffusion_sampling.py#L595-L598)。伪代码在信号项和自条件使用条件预测，源码将引导噪声转回干净预测，经截断后用于二者。 |
| 本文 §3.2–3.3 | 批次内标准差、离散弧长与跨步系数 | [尺度 7–17](course/schedule.py#L7-L17)、[选点 20–42](course/schedule.py#L20-L42)、[索引映射 48–61](course/schedule.py#L48-L61)。三种全程方案共用转移实现，默认前缀直接运行原循环。 |

## 附录 B　安装与复算

### B.1　先复核已发布结果

在仓库根目录使用 Python。只读表格和复放检索记录时，无需 GPU、原始数据或 API 密钥。

```powershell
python -m pip install numpy pandas scipy requests
python -m course.metrics results/validation
python -m course.metrics results/test
python agent/review.py replay
python agent/review.py survey --check
```

两条 metrics 命令从逐扰动表重算均值、区间和胜率。replay 核对模型回答、实际查词和引用编号，survey 在内存中重建并核对综述及网格图。后两条命令只用 Python 标准库。

### B.2　从公开数据重新推理

固定[上游版本 31be89c](https://github.com/DeepGraphLearning/PerturbDiff/tree/31be89cb8cce5dddef0782bac29d5c748ce55931)。本机使用 Windows、Conda Python 3.9.25、PyTorch 2.4.0+cu121、torchvision 0.19.0+cu121 和 RTX 3060 Laptop GPU（6 GB）。本机在已有 Conda 解释器上叠加项目独立依赖，下面给出等价的新环境安装步骤。其他版本见[依赖表](course/requirements.txt)。需支持 BF16 的 CUDA GPU，建议另留 35 GB 可用磁盘。只反序列化通过发布方文件摘要验证的输入。

```powershell
git clone https://github.com/gami12223/PerturbDiff.git
cd PerturbDiff
conda create -n pd-course python=3.9.25 -y
conda activate pd-course
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r course/requirements.txt
.\course\run.ps1 -Fetch -Part both
```

[入口脚本](course/run.ps1)下载校验、解压、切分、运行算法一致性测试、验证与完整测试，再核对测试汇总。默认输入在 `inputs/`，可用环境变量 `PD_INPUTS` 指定。两组新表分别写入 `runs/validation/`、`runs/test/`，不覆盖本仓库的 `results/`。`course/assets.py` 固定数据版本、检查点版本和五个文件的 SHA-256。目录中应有 `from_scratch_replogle.ckpt`、`new_all_emb.pkl`、`replogle_gene_emb_dict_perturbation_emb_dict.pkl`、`replogle_real_selected_genes.pkl` 和 `replogle.h5ad.zst`，解压后生成 `replogle.h5ad`。处理后的三个 NPZ 文件包含原始行号，预测矩阵留在输入目录的 `predictions/`。若手动替换过原始文件，请使用新的空输入目录，以免复用已解压文件。

分步运行和重绘示例如下。首次检查只运行验证集字母序首个扰动。统计表与图使用相同的未舍入结果。不同硬件、库和混合精度可能造成数值差异。

```powershell
python -m course.assets --download
python -m course.prepare
python -m course.audit
python -m course.check
python -m course.frozen
python -m course.evaluate preview --batch 64
python -m course.evaluate both --batch 64 --seed 2026 --out runs
python -m course.metrics runs/test
python -m course.diagnostics runs/test
python -m course.figures --root runs/test --out runs/figures
```

作者的训练命令和数据路径见[原 README 的 Replogle 从头训练部分](README.md#13-from-scratch-on-replogle)和[共享配置](README.md#shared-cli-blocks)。其示例使用 4 张卡、学习率 0.002、每套 32 个细胞、最大 200,000 步，示例预算与已发布权重的保存步数应分开理解。本研究未执行训练，因而没有新训练曲线和训练截图。预检时发现 FP16 出现非有限输出，正式比较统一采用 BF16 自动混合精度，采样状态保留 FP32。KeOps 在本机提示缺少编译器，该后端不参与本研究的 DDIM 推理或 SciPy 距离计算。

### B.3　文献 Agent

如需从原有记录重新生成[综述](related_work.md)和图，在仓库根目录运行 `python agent/review.py survey --write`。仅检查现有文件时使用 B.1 的离线命令。

以下为另行开展检索时的可选命令。第一条会调用计费接口，使用新的输出目录。密钥只从 `DEEPSEEK_API_KEY` 或交互式隐藏输入读取。

```powershell
python agent/review.py live --deepseek --out agent/live/attempt01
python agent/review.py replay --out agent/live/attempt01
```

[程序说明](agent/README.md)记录了检索失败时的处理、机器初稿与复核版之间的区别。联网索引会变化。

## 附录 C　实际运行证据

![作者冻结模型首个真实样例及两种精度的核验](figures/smoke.png)

*图 5　终端读取首个验证扰动的实际推理日志。窗口内的 RMSE 采用模型输入尺度，换算为正文尺度需乘 10。*

![完整测试的运行进度](figures/progress.png)

*图 6　终端读取完整测试运行中的日志，显示设备、样本量和各方法处理进度。*

![完整测试的统计与退出状态](figures/metrics.png)

*图 7　逐扰动统计复算和退出状态。详见[验证结果](results/validation/)、[测试结果](results/test/)、[配置和计时](results/test/run.json)。*

![文献检索离线复放终端](figures/agent.png)

*图 8　已归档检索的离线复核。窗口中显示的是未经修订的机器初稿。联网调用证据见[首次调用](agent/record/call1.json)、[工具观察](agent/record/observations.json)和[第二次调用](agent/record/call2.json)。*
