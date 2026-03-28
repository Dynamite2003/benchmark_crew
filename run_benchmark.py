"""
Step 1: 跑 BIG-Bench Lite 的 causal_judgment 任务
用本地 ollama llama3.1:8b 推理，把结果写成 data/results.jsonl
不需要 GPU，本地 CPU 即可跑通
"""

import json
import os
import re
import time

# ── 依赖检查 ──────────────────────────────────────────────────────────────────
try:
    from datasets import load_dataset
except ImportError:
    raise SystemExit("请先安装: pip install datasets")

try:
    from ollama import chat
except ImportError:
    raise SystemExit("请先安装: pip install ollama  并确保 ollama 已启动")

# ── 配置 ──────────────────────────────────────────────────────────────────────
MODEL_NAME   = "llama3.1:8b"
TASK_NAME    = "causal_judgement"
MAX_SAMPLES  = 20          # 只取前20条，快速演示
OUTPUT_FILE  = "data/results.jsonl"

SYSTEM_PROMPT = """You are an expert in causal reasoning.
Answer the following question.
Respond with ONLY 'Yes' or 'No', nothing else."""

os.makedirs("data", exist_ok=True)

def letter_to_idx(letter: str) -> int:
    return {"a": 0, "b": 1, "c": 2, "d": 3}.get(letter.lower(), -1)

def extract_answer(text: str) -> str:
    text = text.strip()
    m = re.search(r'\b(Yes|No)\b', text, re.IGNORECASE)
    return m.group(1).capitalize() if m else text[:3].capitalize()

def main():
    print(f"加载 BIG-Bench Hard: {TASK_NAME} ...")
    # bigbench 原版需要自定义 loading script（已废弃），改用 lukaemon/bbh
    ds = load_dataset("lukaemon/bbh", TASK_NAME, split="test")
    samples = list(ds)[:MAX_SAMPLES]
    print(f"共取 {len(samples)} 条样本，开始推理...\n")

    results = []
    correct = 0

    for i, sample in enumerate(samples):
        # lukaemon/bbh 字段: input (str), target (str, e.g. "Yes"/"No")
        question   = sample["input"]
        target_str = sample["target"]                # e.g. "Yes" or "No"
        targets    = [target_str]                    # 保持列表格式与原逻辑兼容

        # 构造用户 prompt
        user_prompt = f"{question}\n\nAnswer only Yes or No."

        print(f"[{i+1:02d}/{len(samples)}] 推理中...", end=" ", flush=True)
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
            model_answer = extract_answer(model_raw)
        except Exception as e:
            print(f"ERROR: {e}")
            model_raw    = "ERROR"
            model_answer = "ERROR"

        elapsed = time.time() - t0

        # 直接对比 Yes/No
        is_correct   = model_answer in targets
        score        = 1.0 if is_correct else 0.0
        correct     += int(is_correct)
        mapped       = model_answer

        # 提取 category（前几个词）
        first_line = question.split("\n")[0][:60]
        category   = "causal_judgment"

        record = {
            "question_id":    f"cj_{i:03d}",
            "category":       category,
            "task":           TASK_NAME,
            "question":       question[:200],   # 截短，节省空间
            "targets":        targets,
            "model_answer":   model_answer,
            "model_raw":      model_raw[:100],
            "mapped_answer":  mapped,
            "score":          score,
            "latency_s":      round(elapsed, 2),
        }
        results.append(record)

        status = "✓" if is_correct else "✗"
        print(f"{status}  model={model_answer}  target={targets}  ({elapsed:.1f}s)")

    # 写 jsonl
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    acc = correct / len(results) * 100
    print(f"\n完成！准确率 {correct}/{len(results)} = {acc:.1f}%")
    print(f"结果已写入: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
