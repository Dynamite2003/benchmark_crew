from crewai.tools import tool


@tool("BIGBenchBaselineTool")
def get_bigbench_baselines(task_name: str) -> str:
    """返回指定 benchmark 任务的已知公开基线分数，用于横向对比。支持 causal_judgement | arc_challenge。"""
    baselines = {
        "causal_judgement": """
=== BIG-Bench causal_judgment 公开基线 ===
来源: BIG-Bench 论文 (Srivastava et al., 2022) 及后续工作

| 模型                  | Accuracy | 来源                        |
|-----------------------|----------|-----------------------------|
| Human baseline        | 0.670    | BIG-Bench 论文              |
| GPT-4 (few-shot)      | 0.670    | BIG-Bench Hard 论文          |
| GPT-3.5-turbo         | 0.560    | BIG-Bench Hard 论文          |
| PaLM 2 (540B)         | 0.590    | BIG-Bench Hard 论文          |
| LLaMA-2-70B           | 0.530    | 开源评测报告                 |
| LLaMA-3.1-8B          | ~0.500   | 估算（基于同规模模型）       |
| Random baseline       | 0.500    | 二分类随机猜测               |

注: causal_judgment 是 BIG-Bench Hard (BBH) 的 23 个任务之一。
大多数模型在该任务上接近随机水平（~50%），即使是 GPT-4 也仅达到人类水平。
该任务对因果推理能力要求较高，是 LLM 的公认难点。
""",
        "arc_challenge": """
=== ARC-Challenge 公开基线 ===
来源: Clark et al. (2018) Think you have Solved Question Answering? 及后续工作

| 模型                  | Accuracy | 来源                              |
|-----------------------|----------|-----------------------------------|
| Human baseline        | 0.918    | ARC 论文 (Clark et al., 2018)     |
| GPT-4                 | 0.904    | OpenAI 技术报告 (2023)            |
| GPT-3.5-turbo         | 0.799    | 公开评测                          |
| PaLM 2 (540B)         | 0.780    | Google 技术报告 (2023)            |
| LLaMA-2-70B           | 0.679    | Meta AI 技术报告 (2023)           |
| LLaMA-3.1-8B          | ~0.595   | Meta AI 技术报告 (2024)           |
| Random baseline       | 0.250    | 四选一随机猜测                    |

注: ARC-Challenge 包含需要科学推理和世界知识的选择题，
是评估 LLM 推理能力的标准 benchmark 之一。
8B 参数级别模型通常在 55-65% 区间，显著高于随机基线（25%），
但与顶级模型（GPT-4 90%+）仍有较大差距，具有良好的模型区分度。
""",
    }
    key = task_name.lower().replace("-", "_").replace(" ", "_")
    # 兼容两种拼法: causal_judgment / causal_judgement
    if key in ("causal_judgment", "causal_judgement", "big_bench_hard_causal_judgement"):
        key = "causal_judgement"
    elif key in ("arc_challenge", "ai2_arc", "arc"):
        key = "arc_challenge"
    return baselines.get(key, f"未找到 {task_name} 的基线数据。")
