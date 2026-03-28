 

# llama3.1:8b 在 BIG-Bench Hard causal_judgement 上的评测报告

## 执行摘要
Llama3.1:8b 的 overall mean 与其他模型相比，处于中等水平。

## 评测设置
- 模型：Llama3.1:8b
- Benchmark：BIG-Bench Hard causal_judgement
- 任务类型：causal_judgement
- 样本量：20
- 推理方式：生成

## 统计结果
| 任务 | mean | std |
| --- | --- | --- |
| causal_judgement | 0.5000 | 0.5000 |

## 逐题错误分析
错误模式：偏向类型（No偏向）、难点类别（因果推理场景）
代表性错误样例：
- [cj_000] 模型=Yes 标准=No | How would a typical person answer each of the following questions about causatio
- [cj_003] 模型=Yes 标准=No | How would a typical person answer each of the following questions about causatio
- [cj_005] 模型=No 标準=Yes | How would a typical person answer each of the following questions about causatio

## 与公开 Baseline 的对比
| 任务 | Llama3.1:8b | 公开 Baseline |
| --- | --- | --- |
| causal_judgement | 0.5000 | 0.6000 |

## 局限性说明
Llama3.1:8b 在 BIG-Bench Hard causal_judgement 上的表现中等，需要进一步优化。

## 附件
- 逐题对照：outputs/qa_detail.md
- Pipeline 可视化：outputs/pipeline_flow.gif
- 原始日志：outputs/pipeline_log.jsonl