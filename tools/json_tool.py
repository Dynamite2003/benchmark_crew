"""
JSONParseTool — 读取 benchmark 结果的 jsonl 文件，返回结构化摘要。
职责：数据读取与初步统计，不做任何解读，只返回事实。
"""

import json
import os
from collections import Counter
from crewai.tools import tool


@tool("JSONParseTool")
def parse_results(file_path: str) -> str:
    """
    读取 benchmark 结果的 jsonl 文件，返回结构化摘要字符串。
    输入: jsonl 文件路径（每行一个 JSON 对象）
    输出: 供 LLM 阅读的文本摘要，包含记录数、字段、分布、样例
    """
    # 文件存在性检查
    if not os.path.exists(file_path):
        return f"ERROR: 文件不存在 → {file_path}\n请检查路径是否正确。"

    # 逐行读取
    records = []
    parse_errors = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                parse_errors += 1

    if not records:
        return "ERROR: 文件为空或无法解析任何记录。"

    lines = []
    lines.append(f"=== 数据文件解析结果 ===")
    lines.append(f"文件路径: {file_path}")
    lines.append(f"总记录数: {len(records)}")
    if parse_errors > 0:
        lines.append(f"解析失败行数: {parse_errors}（已跳过）")

    # 字段列表
    all_keys = set()
    for r in records:
        all_keys.update(r.keys())
    lines.append(f"\n字段列表: {sorted(all_keys)}")

    # category 分布
    if any("category" in r for r in records):
        cats = Counter(r.get("category", "unknown") for r in records)
        lines.append(f"\ncategory 分布:")
        for cat, cnt in sorted(cats.items(), key=lambda x: -x[1]):
            lines.append(f"  {cat}: {cnt} 条 ({cnt/len(records)*100:.1f}%)")
    else:
        lines.append("\n注意: 未找到 'category' 字段，跳过分类统计。")

    # score 基础统计
    scores = []
    for r in records:
        s = r.get("score")
        if s is not None:
            try:
                scores.append(float(s))
            except (TypeError, ValueError):
                pass

    if scores:
        lines.append(f"\nscore 字段统计（共 {len(scores)} 条有效值）:")
        lines.append(f"  min = {min(scores):.4f}")
        lines.append(f"  max = {max(scores):.4f}")
        lines.append(f"  mean = {sum(scores)/len(scores):.4f}")
    else:
        lines.append("\n注意: 未找到有效的 'score' 字段。")

    # 前 3 条样例
    lines.append(f"\n样例记录（前3条）:")
    for i, r in enumerate(records[:3]):
        lines.append(f"  [{i}] question_id={r.get('question_id', '?')} | "
                     f"category={r.get('category', '?')} | "
                     f"score={r.get('score', '?')}")
        if "model_answer" in r:
            ans = str(r["model_answer"])[:80]
            lines.append(f"      model_answer: {ans}{'...' if len(str(r['model_answer'])) > 80 else ''}")

    return "\n".join(lines)
