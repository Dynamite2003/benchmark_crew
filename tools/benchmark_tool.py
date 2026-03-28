"""
BenchmarkRunnerTool
若 results.jsonl 不存在则自动运行 ollama 推理并写入；已存在则直接返回摘要。
"""

import json
import os
import re
import time
from crewai.tools import tool


MODEL_NAME  = "llama3.1:8b"
TASK_NAME   = "causal_judgement"
MAX_SAMPLES = 20
OUTPUT_FILE = "data/results.jsonl"

SYSTEM_PROMPT = """You are an expert in causal reasoning.
Answer the following question.
Respond with ONLY 'Yes' or 'No', nothing else."""


def _extract_answer(text: str) -> str:
    m = re.search(r'\b(Yes|No)\b', text, re.IGNORECASE)
    return m.group(1).capitalize() if m else text[:3].capitalize()


def _run_inference() -> str:
    from datasets import load_dataset
    from ollama import chat

    os.makedirs("data", exist_ok=True)
    ds = load_dataset("lukaemon/bbh", TASK_NAME, split="test")
    samples = list(ds)[:MAX_SAMPLES]

    results = []
    correct = 0
    for i, sample in enumerate(samples):
        question   = sample["input"]
        target_str = sample["target"]
        targets    = [target_str]
        user_prompt = f"{question}\n\nAnswer only Yes or No."

        t0 = time.time()
        try:
            resp = chat(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
                options={"temperature": 0.0},
            )
            model_raw    = resp.message.content.strip()
            model_answer = _extract_answer(model_raw)
        except Exception as e:
            model_raw    = "ERROR"
            model_answer = "ERROR"

        elapsed    = round(time.time() - t0, 2)
        is_correct = model_answer in targets
        score      = 1.0 if is_correct else 0.0
        correct   += int(is_correct)

        results.append({
            "question_id":   f"cj_{i:03d}",
            "category":      "causal_judgment",
            "task":          TASK_NAME,
            "question":      question[:200],
            "targets":       targets,
            "model_answer":  model_answer,
            "model_raw":     model_raw[:100],
            "mapped_answer": model_answer,
            "score":         score,
            "latency_s":     elapsed,
        })

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    acc = correct / len(results) * 100
    return (f"推理完成。共 {len(results)} 条样本，"
            f"正确 {correct} 条，准确率 {acc:.1f}%。"
            f"结果写入 {OUTPUT_FILE}")


@tool("BenchmarkRunnerTool")
def run_or_load_benchmark(dummy: str = "") -> str:
    """
    检查 data/results.jsonl 是否存在：
    - 若不存在：用 ollama llama3.1:8b 对 BIG-Bench Hard causal_judgement 跑推理并写入文件；
    - 若已存在：直接返回文件摘要。
    传入任意字符串作为 dummy 参数即可触发。
    """
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, encoding="utf-8") as f:
            records = [json.loads(l) for l in f if l.strip()]
        n       = len(records)
        correct = sum(1 for r in records if r.get("score", 0) == 1.0)
        acc     = correct / n * 100 if n else 0
        return (f"results.jsonl 已存在，共 {n} 条记录，"
                f"正确 {correct} 条，准确率 {acc:.1f}%，无需重新推理。")
    return _run_inference()
