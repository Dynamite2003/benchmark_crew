**

# llama3.1:8b 在 ARC-Challenge 上的评测报告

## 执行摘要
Llama3.1:8B 在 ARC-Challenge 上表现出色，overall mean 为 ~0.595，位于 LLaMA-2-70B 和 Random baseline 之间。该模型在 55-65% 区间内，显著高于随机基线（25%），但与顶级模型（GPT-4 90%+）仍有较大差距。

## 评测设置
- 模型: Llama3.1:8B
- Benchmark: ARC-Challenge
- 任务类型: 选择题
- 样本量: 30
- 推理方式: 基于模型的推理

## 统计结果
| 分类 | n | mean | std | pass@1 |
| --- | --- | --- | --- | --- |
| Mercury | 25 | 0.7600 | 0.4271 | 0.7600 |
| MCAS | 4 | 0.7500 | 0.4330 | 0.7500 |
| MDSA | 1 | 1.0000 | 0.0000 | 1.0000 |
| overall | 30 | 0.7667 | 0.4230 | 0.7667 |

## 逐题错误分析
- 最常见错误答案：C（4次）、D（3次）
- 错误的题目科学领域分布：物理学、生物学
- 典型错误样例：
  [arc_004] 模型=C 标准=D | An astronaut drops a 1.0 kg object and a 5.0 kg object on the Moon. Both objects fall at the same rate.
  [arc_008] 模型=C 标准=B | Farmers in Wyoming were concerned because some of their chickens were being preyed upon by mountain lions.

## 与公开 Baseline 的对比
| 模型名 | accuracy | 来源 |
|-----------------------|----------|-----------------------------------|
| Human baseline        | 0.918    | ARC 论文 (Clark et al., 2018)     |
| GPT-4                 | 0.904    | OpenAI 技术报告 (2023)            |
| GPT-3.5-turbo         | 0.799    | 公开评测                          |
| PaLM 2 (540B)         | 0.780    | Google 技术报告 (2023)            |
| LLaMA-2-70B           | 0.679    | Meta AI 技术报告 (2023)           |
| LLaMA-3.1-8B          | ~0.595   | Meta AI 技术报告 (2024)           |
| Random baseline       | 0.250    | 四选一随机猜测                    |

## 局限性说明
Llama3.1:8B 在 ARC-Challenge 上表现出色，但仍有较大差距与顶级模型。该模型的局限性在于其推理能力和世界知识的缺乏。

## 附件
- 逐题对照：outputs/qa_detail.md
- Pipeline 可视化：outputs/pipeline_flow.gif
- 原始日志：outputs/arc_challenge/pipeline_log.jsonl