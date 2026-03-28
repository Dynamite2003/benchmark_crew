"""
QADetailTool
从原始 BBH 数据集 + results.jsonl 生成逐题对照 Markdown。
"""

import json
import os
from crewai.tools import tool

OUTPUT_MD = "outputs/qa_detail.md"


@tool("QADetailTool")
def generate_qa_detail(results_file: str) -> str:
    """
    读取 results.jsonl 和 BBH causal_judgement 原始数据集，
    生成逐题对照表（完整题目 + 标准答案 + ollama 回复 + 对错），
    保存到 outputs/qa_detail.md，并返回错误题目的模式分析。
    """
    if not os.path.exists(results_file):
        return f"ERROR: 找不到结果文件 {results_file}"

    # 加载推理结果
    with open(results_file, encoding="utf-8") as f:
        results = [json.loads(l) for l in f if l.strip()]

    # 加载原始数据集（完整题目）
    try:
        from datasets import load_dataset
        ds = load_dataset("lukaemon/bbh", "causal_judgement", split="test")
        originals = list(ds)[:len(results)]
    except Exception as e:
        return f"ERROR: 无法加载 BBH 数据集: {e}"

    os.makedirs("outputs", exist_ok=True)

    rows = []
    for orig, res in zip(originals, results):
        rows.append({
            "id":           res["question_id"],
            "question":     orig["input"],
            "target":       orig["target"],
            "model_raw":    res["model_raw"],
            "model_answer": res["model_answer"],
            "correct":      res["score"] == 1.0,
            "latency_s":    res["latency_s"],
        })

    # 写 Markdown
    correct_n = sum(1 for r in rows if r["correct"])
    lines = [
        f"# llama3.1:8b × BIG-Bench Hard causal_judgement — 逐题对照\n",
        f"共 {len(rows)} 题，正确 {correct_n} 题，"
        f"准确率 {correct_n/len(rows)*100:.0f}%\n",
        "---\n",
    ]
    for r in rows:
        status = "✅" if r["correct"] else "❌"
        lines.append(f"## {r['id']}  {status}  ({r['latency_s']}s)\n")
        lines.append(f"**题目：**\n```\n{r['question']}\n```\n")
        lines.append(
            f"| 字段 | 值 |\n|---|---|\n"
            f"| 标准答案 | `{r['target']}` |\n"
            f"| Ollama 原始回复 | `{r['model_raw']}` |\n"
            f"| 提取答案 | `{r['model_answer']}` |\n\n"
        )
        lines.append("---\n")

    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # 错误分析摘要
    errors = [r for r in rows if not r["correct"]]
    yes_bias = sum(1 for r in errors if r["model_answer"] == "Yes")
    no_bias  = sum(1 for r in errors if r["model_answer"] == "No")
    samples  = "\n".join(
        f"  [{r['id']}] 模型={r['model_answer']} 标准={r['target']} | "
        + r['question'][:80].replace('\n', ' ')
        for r in errors[:3]
    )

    return (
        f"逐题对照已写入 {OUTPUT_MD}\n\n"
        f"=== 错误分析 ===\n"
        f"总错误数: {len(errors)}/{len(rows)}\n"
        f"答 Yes 但应为 No: {yes_bias} 题\n"
        f"答 No 但应为 Yes: {no_bias} 题\n"
        f"{'Yes偏向' if yes_bias>no_bias else 'No偏向' if no_bias>yes_bias else '无明显偏向'}\n\n"
        f"错误样例（前3条）:\n{samples}"
    )
