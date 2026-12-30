# PerturbDiff 相关进展综述

**在固定的 100 次去噪更新中，对照细胞的表达波动能帮模型选出更好的采样时刻吗？**

在 Replogle 的 HepG2 测试集上，答案是否定的。对照尺度法比仓库默认设置降低了 **23.0%** 的平均能量距离（ED，越小越好）。但把相同的 100 次更新均匀分布在整条训练时间轴上，ED 已经从 2.0087 降到 **1.5182**。再按对照细胞的基因波动重新选点，ED 反而升到 1.5461。因此，单看相对默认设置的改善，会高估对照统计量的作用。

[实验报告](report.md) · [评测前约定](course/protocol.md) · [逐扰动评分](results/test/scores.csv) · [原始机器初稿](agent/record/draft.md) · [综述生成与核验](agent/README.md)

## 1　预测一群细胞，怎样判断生成结果更好？

同一批 HepG2 细胞接受指定基因扰动后，既可能整体改变表达水平，也可能只有一部分细胞发生变化。单细胞测序会破坏样本，实验通常没有同一细胞在处理前后的成对观测。两个方法即使预测出相同的均值，也可能生成完全不同的细胞群体。

[scRDiT](https://link.springer.com/article/10.1007/s12539-025-00688-5) 用扩散 Transformer 合成单细胞表达数据，并用 DDIM 加快采样。其摘要能确认单细胞合成已有这一做法，未交代这里关心的基因尺度选点。[Squidiff](https://www.nature.com/articles/s41592-025-02877-y) 则把细胞状态的语义特征引入去噪，研究分化、基因扰动和药物响应。这里还要回答一个更具体的问题。给定相同的对照细胞和扰动标签，模型能否再现不同批次可能出现的响应分布？

[Yuan 等的 PerturbDiff](https://proceedings.mlr.press/v306/yuan26d.html) 进一步考虑同一已知条件下仍可能存在多种响应分布。作者把细胞集合表示成经验分布，在核空间中刻画分布之间的差异。[论文附录 B.2](https://arxiv.org/html/2602.19685v1#A2.SS2) 的式 (32) 和式 (34) 分别给出了群体间的能量距离与 DDIM 更新。本研究沿用这两个计算，把模型权重和更新次数固定下来，单独考察采样时刻的安排。

**指标也会改变判断。** [Ahlmann-Eltze 等](https://www.nature.com/articles/s41592-025-02772-6) 比较了五种基础模型、两种其他深度学习模型和简单基线，在所测单、双基因扰动任务上未见深度模型占优。[Miller 等](https://www.nature.com/articles/s41587-026-03307-w) 在 14 个数据集上用正对照评估 18 个指标，发现选用校准良好的指标时，深度模型可以超过缺乏信息的基线。两项工作的对照和度量不同，不能把任一结果直接套到 PerturbDiff 的群体 ED 上。[PertDiffBench 预印本](https://www.biorxiv.org/content/10.64898/2026.06.13.732013v1) 也报告了任务设定和输入表示对扩散模型排名的影响。

本研究因此加入“复制对照”这条基线。直接返回同批次未处理细胞，保留了真实样本的变异，却没有利用目标扰动。将它与生成结果并列，分别看群体 ED 和相对对照的均值变化相关性，可以检查模型在多大程度上预测了处理后的变化。

## 2　先区分采样起点，再比较中间时刻

[DDIM 第 4.2 节](https://arxiv.org/pdf/2010.02502#page=5) 允许沿训练时间轴的子序列采样。[Lin 等第 3.3 节](https://arxiv.org/pdf/2305.08891#page=3) 进一步区分了两个问题。训练终点是否仍残留信号，和推理是否真的从最后一个训练时刻开始，可以分别检查。

PerturbDiff 的[公开配置](configs/rawdata_diffusion_sampling.yaml#L30-L42)把起始参数设为 100，[默认循环](src/models/diffusion/diffusion_sampling.py#L565-L571)实际访问 99 至 0。对本次检查点的[线性噪声日程](src/models/diffusion/diffusion_schedules.py#L19-L25)，索引 99 的累计信号系数约为 0.8970，索引 999 的系数约为 0.00004036。向两者输入同一张标准高斯噪声矩阵，网络接收的时间条件相差很大。这是可从代码核对的差异，论文表格实际用了哪些索引仍无法从默认配置确定。

| 比较 | 保持不变的条件 | 能回答的问题 |
|---|---|---|
| 默认前缀与全程均匀 | 权重、噪声、对照抽样及更新次数 | 覆盖完整时间轴是否更好？起点和步长同时改变，无法单独估计起点效应。 |
| 全程均匀与单位尺度 | 再固定起点 999 和终点 0 | 从按索引等间隔改成按信噪角等间隔，有没有收益？ |
| 单位尺度与对照尺度 | 再固定角度定义、累计长度算法和取整规则 | 把统一的 1 换成所有基因的批次内标准差，整体表现如何变化？ |

### 等角选点的数学先例

最直接的先例是 [Sabour 等《Align Your Steps》定理 3.1](https://arxiv.org/html/2404.14507v1#S3.SS1)。对标准差为 *c* 的各向同性高斯数据，在指定噪声参数化和前向欧拉求解下，作者给出一个使终点分布 KL 散度最小的时间表。它让噪声水平与 *c* 之比的反正切等距变化。

用 PerturbDiff 的累计信号系数表示，将含噪状态除以信号系数的平方根后，有效噪声标准差为 $q_t=\sqrt{(1-A_t)/A_t}$。如果所有基因共用正尺度 *c*，则每个基因的角度都是 $\arctan(q_t/c)$。由于角度随训练索引单调增加，各基因角增量的均方根就等于这个共同的角增量，累加后得到首尾角度差。**取 *c* 为 1 时，单位尺度法在取整前沿用了该定理的等角坐标。** 定理没有证明带条件、自条件和整数索引约束的 PerturbDiff 在 ED 上也最优。

[Benita 等](https://arxiv.org/html/2502.00180v3) 把高斯分布沿协方差矩阵的特征方向分解，按目标分布与生成分布之间的距离设计时间表。其附录 G.2 还比较了各向同性特例和上述等角解。[Hurault 等的预印本](https://arxiv.org/html/2605.08392v2) 在式 (11) 后指出，单个特征方向的解析日程推广到各向异性数据时，需要处理多个方向对离散误差的不同要求。两篇论文都提醒我们，逐基因方差不能直接当成协方差特征值。

本研究从 4,976 个未处理细胞出发，先扣除各批次的基因均值，再按自由度合并平方离差。随后将 2,000 个基因的角增量取均方根，按累计长度分配同一张时间表。[实现](course/schedule.py#L7-L42)对基因顺序不敏感。即使把标准差向量倒过来，选点也不变。因此它用到的是**整组尺度的分布**，没有给每个基因或每个目标扰动分别安排去噪步骤。

## 3　整数时间轴保留了多少尺度差异？

这是在正式评测完成后追加的网格检查。为区分所有基因的共同量级与基因间的尺度差异，另取批次内标准差的中位数 **0.03047**，让所有基因共用这个值。该值来自模型输入尺度，计算过程中没有读取处理后表达。中位数方案只计算了采样点，没有进行模型推理。

| 选点规则 | 直接取整后的不同索引数 | 约束使多少个位置移动 | 最终落在 0–99 的点数 | 去噪最初三个索引 |
|---|---:|---:|---:|---|
| 单位尺度 | 100 | 0 | 21 | 999 → 867 → 803 |
| 对照尺度 | 52 | 90 | 92 | 999 → 449 → 313 |
| 中位数尺度（仅构造网格） | 50 | 91 | 92 | 999 → 429 → 292 |

对照尺度法的 100 个等弧长目标直接取整后只有 52 个不同索引。为实际执行 100 次更新，[程序](course/schedule.py#L37-L42)按升序逐一选点，每个点至少比前一点大 1，并给余下各点留出位置。例如从 0 开始编号，第 50 号点的理想索引约为 9.40，其前面已需要 50 个互异的非负整数，所以实际索引至少为 50，最终取 50。

![对照尺度选点的理想位置和实际索引，以及施加约束前后与中位数方案的逐步比较](figures/grid_audit.svg)

约束前只做就近取整时，对照尺度与中位数尺度在 45 个位置取到相同索引。施加互异约束后，相同位置增加至 **92/100**。按实际去噪顺序，两者仅在第 2 至 9 次更新使用不同索引。这几次恰好位于高噪声端，可能影响后续整条轨迹，因此不能凭网格相似程度断言预测效果相同。[逐点数据](agent/grid_audit.csv) · [重算方法](agent/grid_audit.py) · [正式运行索引](results/test/run.json)

## 4　哪些结论经得起同预算对照？

四种生成方案共用一个冻结检查点、相同的对照抽样和初始噪声，每个批次执行 100 次去噪更新。复制对照不调用模型。测试包括 380 个扰动、26,878 个细胞，每个扰动权重相同。ED 越小越好，变化相关性越高越好。下表的差值统一用**对照尺度减去该行方法**，负值有利于对照尺度。区间取自按扰动配对重抽样 5,000 次的 95% 百分位区间。

| 方法 | 平均 ED | 变化相关性 | ED 均差 [95% 区间] | 对照尺度 ED 更低 |
|---|---:|---:|---:|---:|
| 默认前缀 | 2.0087 | 0.3473 | -0.4625 [-0.5003, -0.4259] | 346/380 |
| 全程均匀 | 1.5182 | 0.3262 | +0.0279 [+0.0161, +0.0398] | 154/380 |
| 单位尺度 | 1.5338 | 0.3241 | +0.0123 [+0.0012, +0.0235] | 180/380 |
| 对照尺度 | 1.5461 | 0.3189 | 参照 | — |
| 复制对照 | 1.6031 | 0.0123 | -0.0570 [-0.1592, +0.0407] | 109/380 |

**能支持的结论。** 全程均匀比默认前缀的平均 ED 低 0.4904，在 354 个扰动上更小。默认前缀的变化相关性却更高。这两项指标分别衡量群体差异和表达变化方向，改进前者不保证改进后者。

**未通过的假设。** [评测前约定](course/protocol.md)要求对照尺度相对其他三种生成方案的 ED 差值区间上界均低于零。实际只有与默认前缀的比较满足条件。对照尺度相对全程均匀和单位尺度的区间都落在零以上，现有结果不支持额外引入对照尺度。

**简单基线改变了对个例的解释。** 相对复制对照，平均 ED 差为负，但差值中位数是 +0.2231，均差的 95% 区间也跨过零。进一步按扰动交叉统计，在优于全程均匀的 154 个扰动中，仅 **42 个**同时优于复制对照。这是事后描述性统计，未用来改变主判据。

| 扰动 | 细胞数 | 全程均匀 ED | 对照尺度 ED | 对照尺度 − 全程均匀 | 复制对照 ED |
|---|---:|---:|---:|---:|---:|
| RPL28 | 31 | 3.1285 | 2.5611 | -0.5674 | 1.6202 |
| RPL30 | 44 | 1.6323 | 1.6515 | +0.0192 | 5.5028 |
| VARS2 | 30 | 5.8348 | 6.7629 | +0.9280 | 1.3826 |

按[预定规则](results/test/cases.csv)取差值最小、居中偏上、最大的三个扰动。RPL28 在两种采样法之间改善最大，复制对照却仍然更好。RPL30 上两种生成方案都明显优于复制。VARS2 则出现了最大的反向变化，[距离分解](results/test/diagnostics.csv)显示生成细胞与实测细胞之间的距离增加，超过了生成群体内部离散程度的增加。[案例图](figures/examples.png)可以进一步核对均值偏移和分布形状。

[划分记录](results/split.json)显示，HepG2 已参与训练，测试的 380 个扰动中有 372 个在其他细胞系的训练数据里出现过。以上结果限于已知细胞系内的留出扰动、一个检查点和一次配对采样（种子 2026）。区间描述该面板上的扰动差异，无法替代跨细胞系或独立训练重复。

**下一步怎样区分整体量级和基因间差异？** 在独立面板上预先固定全程均匀、中位数尺度和逐基因尺度三张时间表，使用配对噪声重复生成。如果逐基因法优于单位尺度却不能超过中位数尺度，便没有充分根据将收益归于基因间的尺度差异。

## 5　检索记录怎样改变了判断？

2026-12-27 的[首轮调用](agent/record/call1.json)给 deepseek-flash 提供了 PerturbDiff、DDIM 和 Align Your Steps 三条题录及摘要开头。模型提出 5 组查询。每组题名检索都返回零条，程序随后扩大检索范围。下表列出接口实际返回的条目数，每组上限为 3，不能用于估计数据库中的相关论文总数。

<details>
<summary>展开查看 5 组实际检索词与原始文献编号</summary>

| 模型提出的检索词 | 题名返回 | 扩大检索后返回 | 原始编号 |
|---|---:|---:|---|
| diffusion sampling schedule variance spectrum | 0 | 3 | 4、5、6 |
| noise schedule mismatch training inference | 0 | 3 | 7、8、9 |
| single cell diffusion sampling steps | 0 | 3 | 10、11、12 |
| optimal discretization diffusion reverse process | 0 | 3 | 13、14、15 |
| batch centered gene variance diffusion | 0 | 3 | 16、17、18 |

</details>

[OpenAlex 记录](agent/record/observations.json)共含 15 次查询，模型建议带来 15 条去重题录。程序另定向补入 Lin 和 Benita 两篇论文。专利网页自动读取失败后，程序读入一份独立专利笔记，合计 21 条证据。[两轮调用](agent/record/call2.json)共使用 2,606 个 token。**第二轮初稿实际只引用编号 1、3、19、20、21，没有直接引用模型自行提出的检索词带来的 15 条题录。**

下列三处修订影响了研究问题的界定。

1. **补回遗漏的单细胞先例。** 编号 10 的 scRDiT 明确使用了 DDIM。编号 11 的扩散微流控装置和编号 12 的数据扩散虽然命中关键词，研究对象却不同。编号 4 的[解析方差日程](https://www.nature.com/articles/s41467-026-77769-6)源自物理输运规律，也不能充当基因方差有效的证据。
2. **把宽泛的相似性落实到公式。** 初稿只提到 Align Your Steps 可以优化日程。核对定理 3.1 后，可以直接指出单位尺度法与其解析特例在连续坐标上的联系。对照尺度法还引入了跨基因汇总和整数约束，这两步需要单独验证。
3. **修正训练和推理的混淆。** 初稿认为固定训练日程与重新选点必然冲突。[跨步系数实现](course/schedule.py#L48-L61)保留了入选时刻的累计信号系数，并把原始时间索引传给网络。前向边缘系数可以保持一致，有限步生成轨迹仍可能改变。要判断哪张时间表更好，仍需配对评测。

### 专利在这里能说明什么？

原程序没有成功自动提取专利页面，第二轮使用了[独立摘要笔记](agent/patent.json)。本次另核对公开申请 [US20260195598A1](https://patents.google.com/patent/US20260195598A1/en#claims)。权利要求 1 涉及用无监督损失学习图像逆问题中的数据保真权重，第 3 项涉及固定采样步数后调节权重，第 4–6 项涉及不等时间步、先大后小的去噪步长和分段分配。说明书举例在三个区段分别抽取 5、10、15 个点。低噪声区增加采样次数已有相关描述，不能据此推断对照细胞尺度在单细胞任务中有效。本次没有进行专利同族穷举或完整权利要求比对。

### 补查与复核范围

早期的[独立交叉检索](https://consensus.app/papers/details/w:99d6df05-5b2c-4302-8f97-6c08e6de15da/)复核了 Benita 等的研究。2026-12-30 另用 SciSpace 分三组补查单细胞预测、噪声起点和采样日程，共返回 38 条记录（含重复版本），其中 8 条与下列核读来源对应。[检索词、返回位置与核读范围](agent/literature.json)单独保存。补查不计入原始两轮模型调用，也没有改写原始回答。本文为围绕具体假设的定向综述，检索范围不足以证明首创。

## 核读文献与公开申请

- Yuan 等，[PerturbDiff: Functional Diffusion for Single-Cell Perturbation Modeling](https://proceedings.mlr.press/v306/yuan26d.html)，ICML 2026。会议摘要、作者稿 v1 附录 B.2，式 (32)、(34)。 · [检索记录](https://scispace.com/papers/perturbdiff-functional-diffusion-for-single-cell-225a9sl092rb)
- Dong 等，[scRDiT: Generating Single-cell RNA-seq Data by Diffusion Transformers and Accelerating Sampling](https://link.springer.com/article/10.1007/s12539-025-00688-5)，Interdisciplinary Sciences，2026 卷期，2025 在线。摘要，单细胞合成与 DDIM。
- He 等，[Squidiff: predicting cellular development and responses to perturbations using a diffusion model](https://www.nature.com/articles/s41592-025-02877-y)，Nature Methods，2026 卷期，2025 在线。期刊摘要与图 1 图注，条件去噪与语义特征。 · [检索记录](https://scispace.com/papers/squidiff-predicting-cellular-development-and-responses-to-489lr9wu7frp)
- Ahlmann-Eltze 等，[Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines](https://www.nature.com/articles/s41592-025-02772-6)，Nature Methods，2025。摘要、单基因和双基因扰动对照。 · [检索记录](https://scispace.com/papers/deep-learning-based-gene-perturbation-effect-prediction-does-a8eoq8gofwdq)
- Miller 等，[Deep learning perturbation models can outperform baselines on calibrated metrics](https://www.nature.com/articles/s41587-026-03307-w)，Nature Biotechnology，2026 在线。摘要，正对照与指标校准。
- Song 等，[PertDiffBench: Benchmarking Diffusion Models for Single-Cell Perturbation Response Prediction](https://www.biorxiv.org/content/10.64898/2026.06.13.732013v1)，bioRxiv，2026 预印本。摘要，预测任务和输入表示。 · [检索记录](https://scispace.com/papers/pertdiffbench-benchmarking-diffusion-models-for-single-cell-mxzfho95a507)
- Song、Meng 与 Ermon，[Denoising Diffusion Implicit Models](https://arxiv.org/pdf/2010.02502#page=5)，ICLR 2021。第 4.2 节，跳步采样。 · [检索记录](https://scispace.com/papers/denoising-diffusion-implicit-models-ww69xo4uz9lg)
- Lin 等，[Common Diffusion Noise Schedules and Sample Steps Are Flawed](https://arxiv.org/pdf/2305.08891#page=3)，WACV 2024。作者稿第 3.3 节，起始时刻与终端信噪比。 · [检索记录](https://scispace.com/papers/common-diffusion-noise-schedules-and-sample-steps-are-flawed-1arcj9cl)
- Sabour、Fidler 与 Kreis，[Align Your Steps: Optimizing Sampling Schedules in Diffusion Models](https://arxiv.org/html/2404.14507v1#S3.SS1)，ICML 2024。作者稿定理 3.1、附录 A.1，单一尺度的解析解。 · [检索记录](https://scispace.com/papers/align-your-steps-optimizing-sampling-schedules-in-diffusion-2pzksoqmmr)
- Benita、Elad 与 Keshet，[Spectral Analysis of Diffusion Models with Application to Schedule Design](https://arxiv.org/html/2502.00180v3)，NeurIPS 2025。作者稿第 4 节、附录 G.2，谱优化与各向同性特例。
- Hurault、Moreau 与 Peyré，[Geometry-Aware Discretization Error of Diffusion Models](https://arxiv.org/html/2605.08392v2)，arXiv，2026 预印本 v2。式 (11) 与附录 K.3，单个特征方向及多维推广。 · [检索记录](https://scispace.com/papers/geometry-aware-discretization-error-of-diffusion-models-0xdfa4pqhsyh)
- Reichherzer 等，[Generative diffusion surrogates with analytical variance schedule](https://www.nature.com/articles/s41467-026-77769-6)，Nature Communications，2026。摘要，物理输运与方差日程的关系。
- 美国公开申请，[US20260195598A1](https://patents.google.com/patent/US20260195598A1/en#claims)，2026。2026 年 7 月 9 日公布，说明书及权利要求 1、3–6，图像逆问题。

---

本页由[文献 Agent](agent/review.py)离线生成。文献判断和方法比较来自[复核笔记](agent/survey.md.in)。运行 `python agent/review.py survey --check` 可离线核对两轮记录、文献编号、配对评分、案例及网格，并检查本文和图是否与归档输入一致。[复核与重新生成说明](agent/README.md)
