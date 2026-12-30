# 文献检索与反证审查

[复核综述](../related_work.md) · [机器初稿](record/draft.md) · [第一次模型调用](record/call1.json) · [检索观测](record/observations.json) · [第二次模型调用](record/call2.json)

参考[台大 2026 春机器学习 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw2.pdf)第 30、31、35 页的行动和反馈环节。这里允许模型提出英文文献查询，无权执行命令、打开自选网址或读取本地文件。程序固定检索接口和查询长度，先查三个题名，再把首轮材料交给模型找论证缺口。对建议词先查 OpenAlex 题名，零命中时改为一般检索。程序额外加入两篇挑战创新主张的文献，并尝试取得一份公开专利。网络失败时使用已复核的[专利摘要笔记](patent.json)，该笔记来自独立检索。第二轮模型读取编号证据、修订意见并起草综述。

## 离线复核与重新生成

在仓库根目录使用 Python 3.9 或以上版本。以下命令只需标准库，断网状态下也可以运行，无需账户、API 密钥、原始细胞数据或显卡。

```bash
python agent/review.py replay
python agent/review.py survey --check
```

- `replay` 对比首轮题录、模型提出的检索词、实际查询、第二轮收到的证据、引用编号和[机器初稿](record/draft.md)。它输出的是归档的原回答。
- `survey --check` 在复放的基础上，将[核读来源](literature.json)、[复核笔记与正文模板](survey.md.in)、[逐扰动评分](../results/test/scores.csv)及[采样点记录](grid_audit.csv)代入[生成程序](survey.py)，在内存中生成[相关进展综述](../related_work.md)与[网格对照图](../figures/grid_audit.svg)。程序核对文献编号、各组检索结果、五种方法的配对关系、ED 均差、胜数与案例选择，核对最终网格及文件内容。
- 95% 区间来自[配对结果](../results/test/paired.csv)。如需从评分表重新做 5,000 次重抽样，在安装 NumPy、pandas 和 SciPy 后执行 `python -m course.metrics results/test`。

运行 `python -m unittest agent.test_survey` 可验证归档能否在断网时复现，并检查程序会不会拒绝未执行的检索词、错误引用、缺失或重复的配对、变动的评分和不合法的网格。测试只修改临时副本。

如需重新生成文件，执行以下命令。它只更新仓库根目录的 `related_work.md` 和 `figures/grid_audit.svg`。修改观点或补充证据时，应先编辑复核笔记和来源表，保留 `record/` 下的原始模型记录。

```bash
python agent/review.py survey --write
python agent/review.py survey --check
```

生成程序面向本次归档。文献解读、数学推导和实验解释由复核环节撰写，程序负责提取记录、计算数字、生成表格和图，并检查正文与证据是否一致。它不会自动判断论文是否相关。新检索结果或新的实验结果不能直接沿用旧结论。

### 从对照数据复算网格

此项为可选的事后检查。在报告附录 B.2 的完整环境中，按原流程准备好 `PD_INPUTS` 指向的 `ctrl.npz` 后，运行 `python -m agent.grid_audit`。程序读取对照表达和批次，调用原有的 [spread 与 grid](../course/schedule.py#L7-L42)，用报告中的反正切式独立计算目标位置，并核对实际推理日志。它不加载权重，不读取扰动细胞表达，也不执行去噪。加 `--write` 可重新生成 `grid_audit.csv`。

表中 `order` 从 0 到 99 升序排列，反向读取即去噪顺序。`*_target` 是反插值后的浮点索引，同名前缀的整数列是满足间距条件的最终网格。单位尺度和对照尺度有真实推理结果，中位数尺度只用于比较选点。重算程序还核查了将标准差向量倒序排列是否改变网格。

## 可选的联网检索

已归档的两轮调用使用 [DeepSeek Flash](https://api-docs.deepseek.com/quick_start/pricing)。只有显式指定 `--deepseek` 才调用收费接口。密钥通过进程环境变量 `DEEPSEEK_API_KEY` 或交互式终端隐藏输入提供，不放入命令行。传入模型的是公开题录、摘要开头、研究假设及上一轮判断。请求记录不含 HTTP 认证头。

```bash
python agent/review.py live --deepseek --out agent/live/attempt01
python agent/review.py replay --out agent/live/attempt01
```

每次使用新的输出目录。默认不覆盖已存在的目录。检索结果会因索引更新变化。也可以自行启动本机 llama.cpp OpenAI 兼容服务，在回环地址 127.0.0.1 的 18762 端口以 local-qwen3 为别名加载支持 JSON 输出的模型，去掉 `--deepseek`。该路径没有用于本次归档结果。

## 本次核查

2026-12-27，首轮 3 篇。第一次调用提出 5 组词，补查获得去重后 15 条新题录。另有程序固定检索的两篇及 1 份独立核实的专利笔记，共 21 条。初稿把改变推理网格与重设训练噪声分布混为一谈，复核版用累计信号系数的连乘关系修正。仅有部分候选直接相关，不能把命中数当成支持结论的文献数。

2026-12-30 复核时，另查原文、出版记录和公开申请，补充等角先例、简单基线、指标校准与采样点约束的分析。补查记录见[来源表](literature.json)，未重新调用 DeepSeek，未改动已归档的模型回答和正式评测结果。
