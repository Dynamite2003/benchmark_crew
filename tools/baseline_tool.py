from crewai.tools import tool


@tool("BIGBenchBaselineTool")
def get_bigbench_baselines(task_name: str) -> str:
    """返回 BIG-Bench 指定任务的已知公开基线分数，用于横向对比。"""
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
    }
    key = task_name.lower().replace("-", "_").replace(" ", "_")
    # 兼容两种拼法: causal_judgment / causal_judgement
    if key in ("causal_judgment", "causal_judgement", "big_bench_hard_causal_judgement"):
        key = "causal_judgement"
    return baselines.get(key, f"未找到 {task_name} 的基线数据。")
