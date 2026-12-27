# 机器初稿（未复核）

围绕课程假设，最接近的方法有三类。其一，Align Your Steps[3]直接优化扩散模型的采样日程，说明采样时间点可按目标函数重新分配，但其优化对象是图像生成日程，能否迁移到单细胞扰动模型、以及是否以能量距离为目标，均待核。其二，Common Diffusion Noise Schedules and Sample Steps are Flawed[19]指出常见噪声日程未强制末步信噪比为零、采样步设置存在缺陷，这支持“999 到 0 与默认 99 到 0 不等价”的担忧，但该文针对图像扩散，未涉及 HepG2 经验方差谱。其三，Spectral Analysis of Diffusion Models with Application to Schedule Design[20]从谱角度分析日程设计，与“按信噪角增量选点”思路最接近，但其是否使用经验基因标准差、是否按均方根累积长度选点，仅凭题名无法确认。PerturbDiff[1]本身是单细胞扰动建模工作，公开摘要未给出噪声日程与权重细节，故“保持 100 次反向更新和相同权重”能否成立待核。可证伪条件：若 PerturbDiff 公开权重在固定日程与特定起始时刻下训练，且前向方差由模型日程而非 HepG2 批次中心化标准差决定，则经验信噪角网格与训练分布不匹配，999 到 0 的 100 步不能保持默认 99 到 0 的生成分布，角增量选点也不具可迁移性。专利证据方面，材料[21]仅涉及逆问题的不均匀采样与低噪声阶段增配步数，属图像条件生成，不能作为单细胞日程或能量距离敏感性的证据，且其公开申请内容待核。

## 补查后的修正

补查未推翻首轮判断，但细化了三点：一是[19]为“末步信噪比未强制为零、采样步设置有缺陷”提供了直接文献支持，使“999 到 0 与 99 到 0 不等价”的担忧有了可引依据，不过该文限于图像扩散，单细胞场景仍待核；二是[3][20]表明按目标优化采样日程、从谱角度设计日程均有先例，因此课程假设的“按信噪角增量选点”不宜视为全新思路，其差别在于使用 HepG2 批次中心化经验标准差与均方根累积长度，这两点是否被[20]覆盖待核；三是[21]仅为图像逆问题专利，不能支撑单细胞日程或能量距离敏感性，专利证据仍属局限。首轮“缺少证据表明角网格优于等间隔或单位尺度网格”与“能量距离敏感性未校准”两项缺口未被补查材料填补，仍成立。

- [1] [PerturbDiff: Functional Diffusion for Single-Cell Perturbation Modeling](https://openalex.org/W7131378487)
- [2] [Denoising Diffusion Implicit Models](https://openalex.org/W3092442149)
- [3] [Align Your Steps: Optimizing Sampling Schedules in Diffusion Models](https://openalex.org/W4395444137)
- [4] [Generative diffusion surrogates with analytical variance schedule](https://openalex.org/W7207669733)
- [5] [StableNormal: Reducing Diffusion Variance for Stable and Sharp Normal](https://openalex.org/W4404526392)
- [6] [Fast-Tactical Diffusion for On-Board AAV Spectrum-Level Signal Deception](https://openalex.org/W7133209790)
- [7] [Beyond Precision: Training-Inference Mismatch is an Optimization Problem and Simple LR Scheduling Fixes It](https://openalex.org/W7127418029)
- [8] [Noise Scheduling as Information-Guided Allocation in Diffusion Training](https://openalex.org/W7131286332)
- [9] [DSA-Diff: Dynamic schedule alignment for training-Inference consistent modality translation in x-prediction diffusion model](https://openalex.org/W7124448801)
- [10] [scRDiT: Generating Single-cell RNA-seq Data by Diffusion Transformers and Accelerating Sampling](https://openalex.org/W4407839462)
- [11] [A diffusion-based microfluidic device for single-cell RNA-seq](https://openalex.org/W2915308522)
- [12] [Recovering Gene Interactions from Single-Cell Data Using Data Diffusion](https://openalex.org/W2805619986)
- [13] [An approximation scheme for the optimal control of diffusion processes](https://openalex.org/W61439753)
- [14] [Score-based Continuous-time Discrete Diffusion Models](https://openalex.org/W4310558019)
- [15] [Continuous-discrete smoothing of diffusions](https://openalex.org/W2772813568)
- [16] [A survey of scheduling with parallel batch (p-batch) processing](https://openalex.org/W3175546025)
- [17] [Graph Diffusion Network for Drug-Gene Prediction](https://openalex.org/W4407576025)
- [18] [Diffusion Generative Modeling for Spatially Resolved Gene Expression Inference from Histology Images](https://openalex.org/W4406880796)
- [19] [Common Diffusion Noise Schedules and Sample Steps are Flawed](https://openalex.org/W4394625831)
- [20] [Spectral Analysis of Diffusion Models with Application to Schedule Design](https://openalex.org/W7197047558)
- [21] [Image-specific tuning of diffusion models for inverse problems and conditional control image generation](https://patents.google.com/patent/US20260195598A1/en)
