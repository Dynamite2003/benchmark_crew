import json
import math
import os
from collections import defaultdict, Counter
from crewai.tools import tool


@tool("JSONParseTool")
def parse_results(file_path: str) -> str:
    """读取 benchmark 结果 jsonl 文件，返回数据结构摘要供 LLM 理解。"""
    if not os.path.exists(file_path):
        return f"ERROR: 文件不存在 → {file_path}"

    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return "ERROR: 文件为空"

    n = len(records)
    keys = list(records[0].keys())

    # category 分布
    cats = Counter(r.get("category", "unknown") for r in records)

    # score 分布
    scores = [r["score"] for r in records if isinstance(r.get("score"), (int, float))]
    s_mean = sum(scores) / len(scores) if scores else 0

    # latency
    lats = [r["latency_s"] for r in records if isinstance(r.get("latency_s"), (int, float))]
    l_mean = sum(lats) / len(lats) if lats else 0

    # 3 条样例
    examples = []
    for r in records[:3]:
        examples.append(
            f"  [{r['question_id']}] score={r['score']}  "
            f"model={r.get('model_answer','?')}  target={r.get('targets','?')}"
        )

    lines = [
        f"=== 数据文件解析结果 ===",
        f"总记录数: {n}",
        f"字段列表: {keys}",
        f"category 分布: {dict(cats)}",
        f"score 均值: {s_mean:.4f}",
        f"平均推理延迟: {l_mean:.2f}s/条",
        f"\n样例记录（前3条）:",
    ] + examples

    return "\n".join(lines)


@tool("StatsTool")
def compute_stats(file_path: str) -> str:
    """对 jsonl 结果文件做完整统计分析，返回分 category 的精确数字。"""
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return "ERROR: 文件为空"

    # 按 category 分组
    by_cat = defaultdict(list)
    for r in records:
        cat   = r.get("category", "unknown")
        score = r.get("score")
        if isinstance(score, (int, float)):
            by_cat[cat].append(float(score))

    all_scores = [float(r["score"]) for r in records
                  if isinstance(r.get("score"), (int, float))]
    by_cat["__overall__"] = all_scores

    def stats(scores):
        n    = len(scores)
        mean = sum(scores) / n
        var  = sum((s - mean) ** 2 for s in scores) / n
        std  = math.sqrt(var)
        pass1 = sum(1 for s in scores if s >= 0.5) / n
        return {"n": n, "mean": mean, "std": std, "pass@1": pass1,
                "min": min(scores), "max": max(scores)}

    lines = ["=== 分维度统计结果 ===\n"]
    result_map = {}
    for cat, sc in by_cat.items():
        st = stats(sc)
        result_map[cat] = st

    # 先输出非 overall
    for cat, st in result_map.items():
        if cat == "__overall__":
            continue
        lines.append(
            f"[{cat}] n={st['n']} | mean={st['mean']:.4f} | "
            f"std={st['std']:.4f} | pass@1={st['pass@1']:.4f} | "
            f"min={st['min']:.1f} max={st['max']:.1f}"
        )

    ov = result_map["__overall__"]
    lines.append(
        f"\n[overall] n={ov['n']} | mean={ov['mean']:.4f} | "
        f"std={ov['std']:.4f} | pass@1={ov['pass@1']:.4f}"
    )

    # 强弱分析（排除 overall）
    sub = {k: v for k, v in result_map.items() if k != "__overall__"}
    if sub:
        ranked = sorted(sub.items(), key=lambda x: x[1]["mean"], reverse=True)
        lines.append(f"\n最强: {ranked[0][0]}  mean={ranked[0][1]['mean']:.4f}")
        lines.append(f"最弱: {ranked[-1][0]}  mean={ranked[-1][1]['mean']:.4f}")

    # 错误分析
    errors = [r for r in records if r.get("score", 1) == 0.0]
    lines.append(f"\n答错题目数: {len(errors)}/{len(records)}")
    if errors:
        lines.append("答错样例（前2条）:")
        for e in errors[:2]:
            lines.append(
                f"  [{e['question_id']}] model={e.get('model_answer','?')} "
                f"target={e.get('targets','?')}"
            )

    return "\n".join(lines)
