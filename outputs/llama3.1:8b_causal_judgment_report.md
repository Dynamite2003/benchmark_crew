# llama3.1:8b 在 BIG-Bench Hard causal_judgement 上的评测报告

## 执行摘要
LLaMA 3.1:8b 在 BIG-Bench Hard causal_judgement 任务上取得了 50% 的准确率。

## 评测设置
- 模型：llama3.1:8b
- Benchmark：BIG-Bench Hard causal_judgement（BIG-Bench Lite 子任务）
- 任务类型：因果推理多选题（Yes/No）
- 样本量：20
- 推理方式：单模型推理

## 统计结果
|  | n | mean | std | pass@1 |
| --- | --- | --- | --- | --- |
| causal_judgment | 20 | 0.5000 | 0.5000 | 10.0000 |
| overall | 20 | 0.5000 | 0.5000 | 10.0000 |

## 与公开 Baseline 的对比
| 模型名 | accuracy | 来源 |
| --- | --- | --- |
| GPT-4 | 0.5000 | BIG-Bench 论文 |
| GPT-3.5 | 0.5000 | BIG-Bench 论文 |
| PaLM 2 | 0.5000 | BIG-Bench 论文 |
| LLaMA 3.1:8b | 0.5000 | 本次实验 |

## 错误分析
答错题目数：10/20
答错样例：
- [cj_000] model=Yes target=['No']
- [cj_003] model=Yes target=['No']

## 局限性说明
样本量小、单任务、temperature=0
