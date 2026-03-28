"""
VisualizeTool
读取 pipeline_log.jsonl，以 subprocess 方式生成动画 GIF。
subprocess 隔离避免 pydantic 的 warnings.warn patch 干扰 matplotlib。
"""

import json
import os
import subprocess
import sys
from crewai.tools import tool


@tool("VisualizeTool")
def generate_pipeline_gif(log_file: str) -> str:
    """
    读取 pipeline 日志文件（JSONL），生成动画 GIF 到 outputs/pipeline_flow.gif，
    展示各 agent 的泳道时间线和实时事件日志滚动。
    """
    if not os.path.exists(log_file):
        return f"ERROR: 找不到日志文件 {log_file}"

    with open(log_file, encoding="utf-8") as f:
        count = sum(1 for l in f if l.strip())
    if count == 0:
        return "ERROR: 日志文件为空"

    out_gif = os.path.join(os.path.dirname(log_file), "pipeline_flow.gif")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    # _viz_worker.py 与本文件同级（项目根目录）
    worker = os.path.join(os.path.dirname(os.path.dirname(__file__)), "_viz_worker.py")
    if not os.path.exists(worker):
        return f"ERROR: 找不到 _viz_worker.py ({worker})"

    result = subprocess.run(
        [sys.executable, worker, log_file, out_gif],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return f"GIF 生成失败:\n{result.stderr[-500:]}"

    size_kb = os.path.getsize(out_gif) // 1024 if os.path.exists(out_gif) else 0
    return f"GIF 已生成: {out_gif}  ({size_kb} KB，{count} 条日志事件)"
