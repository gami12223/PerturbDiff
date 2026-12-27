# 文献检索与反证审查

[复核综述](../related_work.md) · [机器初稿](record/draft.md) · [第一次模型调用](record/call1.json) · [检索观测](record/observations.json) · [第二次模型调用](record/call2.json)

参考[台大 2026 春机器学习 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw2.pdf)第 30、31、35 页的行动和反馈环节。这里允许模型提出英文文献查询，无权执行命令、打开自选网址或读取本地文件。程序固定检索接口和查询长度，先查三个题名，再把首轮材料交给模型找论证缺口。对建议词先查 OpenAlex 题名，零命中时改为一般检索。程序额外加入两篇挑战创新主张的文献，并尝试取得一份公开专利。网络失败时使用已复核的[专利摘要笔记](patent.json)，该笔记来自独立检索。第二轮模型读取编号证据、修订意见并起草综述。

## 离线核查

在仓库根目录安装 Python 3.9 或更高版本和 requests，运行以下命令。复放不访问网络，不生成新的回答。

```bash
python agent/review.py replay
```

程序检查第一轮模型的每条查询都实际进入检索记录、存在新来源、第二轮确实收到了编号证据、引用范围有效、草稿与模型输出一致。题名匹配不能证明相关性，程序也无法代替原文核实。

## 新一轮检索

已归档的两轮调用使用 [DeepSeek Flash](https://api-docs.deepseek.com/quick_start/pricing)。只有显式指定 `--deepseek` 才调用收费接口。密钥通过进程环境变量 `DEEPSEEK_API_KEY` 或交互式终端隐藏输入提供，不放入命令行。传入模型的是公开题录、摘要开头、研究假设及上一轮判断。请求记录不含 HTTP 认证头。

```bash
python agent/review.py live --deepseek --out agent/live/attempt01
python agent/review.py replay --out agent/live/attempt01
```

每次使用新的输出目录。默认不覆盖已存在的目录。检索结果会因索引更新变化。也可以自行启动本机 llama.cpp OpenAI 兼容服务，在回环地址 127.0.0.1 的 18762 端口以 local-qwen3 为别名加载支持 JSON 输出的模型，去掉 `--deepseek`。该路径没有用于本次归档结果。

## 本次核查

2026-12-27，首轮 3 篇。第一次调用提出 5 组词，补查获得去重后 15 条新题录。另有程序固定检索的两篇及 1 份独立核实的专利笔记，共 21 条。初稿把改变推理网格与重设训练噪声分布混为一谈，复核版用累计信号系数的连乘关系修正。仅有部分候选直接相关，不能把命中数当成支持结论的文献数。
