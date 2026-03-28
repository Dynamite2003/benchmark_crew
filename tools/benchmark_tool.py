"""
BenchmarkRunnerTool
支持多个 benchmark：causal_judgement | arc_challenge
若结果文件已存在则跳过推理，直接返回摘要。
"""

import json
import os
import re
import time
from crewai.tools import tool

MODEL_NAME   = "llama3.1:8b"
MAX_SAMPLES  = 30

SYSTEM_PROMPTS = {
    "causal_judgement": (
        "You are an expert in causal reasoning. "
        "Answer the question. Respond with ONLY 'Yes' or 'No', nothing else."
    ),
    "arc_challenge": (
        "You are a science expert. "
        "Answer the multiple-choice question. "
        "Respond with ONLY the letter of the correct answer (A, B, C, or D), nothing else."
    ),
}


# ── 答案提取 ──────────────────────────────────────────────────────────────────

def _extract_yes_no(text: str) -> str:
    m = re.search(r'\b(Yes|No)\b', text, re.IGNORECASE)
    return m.group(1).capitalize() if m else text[:3].capitalize()


def _extract_abcd(text: str) -> str:
    text = text.strip()
    m = re.search(r'\b([A-D])\b', text, re.IGNORECASE)
    return m.group(1).upper() if m else text[:1].upper()


# ── 推理核心 ──────────────────────────────────────────────────────────────────

def _run_causal_judgement() -> str:
    from datasets import load_dataset
    from ollama import chat

    data_dir = os.path.join("data", "causal_judgement")
    out_file = os.path.join(data_dir, "results.jsonl")
    os.makedirs(data_dir, exist_ok=True)

    ds      = load_dataset("lukaemon/bbh", "causal_judgement", split="test")
    samples = list(ds)[:MAX_SAMPLES]
    system  = SYSTEM_PROMPTS["causal_judgement"]

    results, correct = [], 0
    for i, s in enumerate(samples):
        question = s["input"]
        target   = s["target"]

        t0 = time.time()
        try:
            from ollama import chat
            resp = chat(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": f"{question}\n\nAnswer only Yes or No."},
                ],
                options={"temperature": 0.0},
            )
            raw    = resp.message.content.strip()
            answer = _extract_yes_no(raw)
        except Exception as e:
            raw, answer = "ERROR", "ERROR"

        elapsed    = round(time.time() - t0, 2)
        is_correct = answer == target
        score      = 1.0 if is_correct else 0.0
        correct   += int(is_correct)

        results.append({
            "question_id":  f"cj_{i:03d}",
            "category":     "causal_judgement",
            "task":         "causal_judgement",
            "question":     question[:300],
            "targets":      [target],
            "model_answer": answer,
            "model_raw":    raw[:100],
            "mapped_answer":answer,
            "score":        score,
            "latency_s":    elapsed,
            "num_choices":  2,
        })

    with open(out_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    acc = correct / len(results) * 100
    return (f"causal_judgement 推理完成。{len(results)} 条，"
            f"正确 {correct}，准确率 {acc:.1f}%。写入 {out_file}")


def _run_arc_challenge() -> str:
    from datasets import load_dataset
    from ollama import chat

    data_dir = os.path.join("data", "arc_challenge")
    out_file = os.path.join(data_dir, "results.jsonl")
    os.makedirs(data_dir, exist_ok=True)

    ds      = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    samples = list(ds)[:MAX_SAMPLES]
    system  = SYSTEM_PROMPTS["arc_challenge"]

    results, correct = [], 0
    for i, s in enumerate(samples):
        question    = s["question"]
        labels      = s["choices"]["label"]
        texts       = s["choices"]["text"]
        answer_key  = s["answerKey"]

        # 构造选项文本
        choices_str = "\n".join(f"{l}: {t}" for l, t in zip(labels, texts))
        prompt      = f"{question}\n\n{choices_str}\n\nAnswer with only the letter (A, B, C, or D)."

        t0 = time.time()
        try:
            resp = chat(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": prompt},
                ],
                options={"temperature": 0.0},
            )
            raw    = resp.message.content.strip()
            answer = _extract_abcd(raw)
        except Exception as e:
            raw, answer = "ERROR", "E"

        elapsed    = round(time.time() - t0, 2)
        is_correct = answer == answer_key
        score      = 1.0 if is_correct else 0.0
        correct   += int(is_correct)

        # 记录错误时，记下模型答错了哪个选项及正确选项文本
        correct_idx = labels.index(answer_key) if answer_key in labels else -1
        correct_text = texts[correct_idx] if correct_idx >= 0 else ""

        results.append({
            "question_id":   f"arc_{i:03d}",
            "category":      s.get("id", f"arc_{i:03d}").split("_")[0],
            "task":          "arc_challenge",
            "question":      question,
            "choices":       dict(zip(labels, texts)),
            "targets":       [answer_key],
            "correct_text":  correct_text,
            "model_answer":  answer,
            "model_raw":     raw[:100],
            "mapped_answer": answer,
            "score":         score,
            "latency_s":     elapsed,
            "num_choices":   4,
        })

    with open(out_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    acc = correct / len(results) * 100
    return (f"arc_challenge 推理完成。{len(results)} 条，"
            f"正确 {correct}，准确率 {acc:.1f}%。随机基准 25%。写入 {out_file}")


# ── Tool 入口 ─────────────────────────────────────────────────────────────────

def _load_summary(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        records = [json.loads(l) for l in f if l.strip()]
    n       = len(records)
    correct = sum(1 for r in records if r.get("score", 0) == 1.0)
    acc     = correct / n * 100 if n else 0
    task    = records[0].get("task", "unknown") if records else "unknown"
    num_ch  = records[0].get("num_choices", 2) if records else 2
    random_b = round(100 / num_ch, 1)
    return (f"{task} results.jsonl 已存在，{n} 条，"
            f"正确 {correct}，准确率 {acc:.1f}%"
            f"（随机基准 {random_b}%），无需重新推理。")


@tool("BenchmarkRunnerTool")
def run_or_load_benchmark(benchmark: str = "arc_challenge") -> str:
    """
    检查指定 benchmark 的结果文件是否存在：
    - 若不存在：用 ollama llama3.1:8b 运行推理并写入 data/{benchmark}_results.jsonl
    - 若已存在：直接返回文件摘要
    支持: causal_judgement | arc_challenge
    """
    benchmark = benchmark.strip().lower()
    if benchmark not in ("causal_judgement", "arc_challenge"):
        benchmark = "arc_challenge"

    out_file = os.path.join("data", benchmark, "results.jsonl")

    if os.path.exists(out_file):
        return _load_summary(out_file)

    if benchmark == "causal_judgement":
        return _run_causal_judgement()
    else:
        return _run_arc_challenge()
