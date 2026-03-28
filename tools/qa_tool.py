"""
QADetailTool
从原始数据集 + results.jsonl 生成逐题对照 Markdown。
支持 causal_judgement (BBH) 和 arc_challenge (ARC-Challenge)。
输出路径派生自 results_file 所在目录：outputs/{benchmark}/qa_detail.md
"""

import json
import os
from crewai.tools import tool


def _output_md(results_file: str) -> str:
    benchmark = os.path.basename(os.path.dirname(results_file))
    return os.path.join("outputs", benchmark, "qa_detail.md")


def _write_causal_judgement(results: list, output_md: str) -> str:
    from datasets import load_dataset
    ds = load_dataset("lukaemon/bbh", "causal_judgement", split="test")
    originals = list(ds)[:len(results)]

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

    correct_n = sum(1 for r in rows if r["correct"])
    lines = [
        f"# llama3.1:8b × BIG-Bench Hard causal_judgement — 逐题对照\n",
        f"共 {len(rows)} 题，正确 {correct_n} 题，准确率 {correct_n/len(rows)*100:.0f}%\n",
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

    with open(output_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    errors = [r for r in rows if not r["correct"]]
    yes_bias = sum(1 for r in errors if r["model_answer"] == "Yes")
    no_bias  = sum(1 for r in errors if r["model_answer"] == "No")
    samples  = "\n".join(
        f"  [{r['id']}] 模型={r['model_answer']} 标准={r['target']} | "
        + r['question'][:80].replace('\n', ' ')
        for r in errors[:3]
    )
    return (
        f"逐题对照已写入 {output_md}\n\n"
        f"=== 错误分析 ===\n"
        f"总错误数: {len(errors)}/{len(rows)}\n"
        f"答 Yes 但应为 No: {yes_bias} 题\n"
        f"答 No 但应为 Yes: {no_bias} 题\n"
        f"{'Yes偏向' if yes_bias>no_bias else 'No偏向' if no_bias>yes_bias else '无明显偏向'}\n\n"
        f"错误样例（前3条）:\n{samples}"
    )


def _write_arc_challenge(results: list, output_md: str) -> str:
    correct_n = sum(1 for r in results if r["score"] == 1.0)
    lines = [
        f"# llama3.1:8b × ARC-Challenge — 逐题对照\n",
        f"共 {len(results)} 题，正确 {correct_n} 题，准确率 {correct_n/len(results)*100:.0f}%\n",
        "---\n",
    ]
    for r in results:
        status = "✅" if r["score"] == 1.0 else "❌"
        lines.append(f"## {r['question_id']}  {status}  ({r['latency_s']}s)\n")
        lines.append(f"**题目：**\n```\n{r['question']}\n```\n")
        choices = r.get("choices", {})
        choices_str = "  ".join(f"{k}: {v}" for k, v in choices.items())
        lines.append(f"**选项：** {choices_str}\n\n")
        target = r["targets"][0] if r.get("targets") else "?"
        lines.append(
            f"| 字段 | 值 |\n|---|---|\n"
            f"| 标准答案 | `{target}` ({r.get('correct_text', '')}) |\n"
            f"| Ollama 原始回复 | `{r['model_raw']}` |\n"
            f"| 提取答案 | `{r['model_answer']}` |\n\n"
        )
        lines.append("---\n")

    with open(output_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    errors = [r for r in results if r["score"] != 1.0]
    from collections import Counter
    wrong_answers = Counter(r["model_answer"] for r in errors)
    top_wrong = wrong_answers.most_common(2)
    samples = "\n".join(
        f"  [{r['question_id']}] 模型={r['model_answer']} 标准={r['targets'][0] if r.get('targets') else '?'} | "
        + r['question'][:80].replace('\n', ' ')
        for r in errors[:3]
    )
    return (
        f"逐题对照已写入 {output_md}\n\n"
        f"=== 错误分析 ===\n"
        f"总错误数: {len(errors)}/{len(results)}\n"
        f"最常见错误答案: {', '.join(f'{k}({v}次)' for k,v in top_wrong)}\n\n"
        f"错误样例（前3条）:\n{samples}"
    )


@tool("QADetailTool")
def generate_qa_detail(results_file: str) -> str:
    """
    读取 results.jsonl（causal_judgement 或 arc_challenge），
    生成逐题对照表（完整题目 + 标准答案 + ollama 回复 + 对错），
    保存到 outputs/{benchmark}/qa_detail.md，并返回错误题目的模式分析。
    """
    if not os.path.exists(results_file):
        return f"ERROR: 找不到结果文件 {results_file}"

    with open(results_file, encoding="utf-8") as f:
        results = [json.loads(l) for l in f if l.strip()]

    if not results:
        return "ERROR: 结果文件为空"

    output_md = _output_md(results_file)
    os.makedirs(os.path.dirname(output_md), exist_ok=True)

    task = results[0].get("task", "causal_judgement")

    try:
        if task == "arc_challenge":
            return _write_arc_challenge(results, output_md)
        else:
            return _write_causal_judgement(results, output_md)
    except Exception as e:
        return f"ERROR: 生成逐题对照失败: {e}"
