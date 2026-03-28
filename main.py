import os
import json
import time
from dotenv import load_dotenv
from crewai import Crew, Process
from agents import create_agents
from tasks import create_tasks
from pipeline_logger import logger

load_dotenv()
os.makedirs("outputs", exist_ok=True)

MODEL_NAME     = "llama3.1:8b"
BENCHMARK_NAME = "BIG-Bench Hard causal_judgement"
RESULTS_FILE   = "data/results.jsonl"
LOG_FILE       = "outputs/pipeline_log.jsonl"

AGENT_ROLES = [
    "Benchmark Runner",
    "Benchmark Data Parser",
    "Statistical Analyst",
    "QA Detail Reviewer",
    "Comparative Research Analyst",
    "Report Publisher",
]


def main():
    # 清空旧日志
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)

    # 安装 stdout 拦截器（实时捕获 crewai verbose 输出）
    interceptor = logger.install_stdout_interceptor()

    runner, parser, analyst, qa_reviewer, comparator, publisher = create_agents()

    run_task, parse_task, stats_task, qa_task, compare_task, report_task = create_tasks(
        runner, parser, analyst, qa_reviewer, comparator, publisher,
        file_path=RESULTS_FILE,
        log_file=LOG_FILE,
    )

    tasks = [run_task, parse_task, stats_task, qa_task, compare_task, report_task]

    for i, (task, role) in enumerate(zip(tasks, AGENT_ROLES)):
        logger.log_task_start(i, task.description, role)

    crew = Crew(
        agents=[runner, parser, analyst, qa_reviewer, comparator, publisher],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        task_callback=logger.make_task_callback(),
    )

    print("\n" + "="*60)
    print(f"  Benchmark: {BENCHMARK_NAME}")
    print(f"  Model:     {MODEL_NAME}")
    print(f"  Log:       {LOG_FILE}")
    print("="*60 + "\n")

    t0 = time.time()
    result = crew.kickoff(inputs={
        "model_name":     MODEL_NAME,
        "benchmark_name": BENCHMARK_NAME,
    })
    elapsed = round(time.time() - t0, 1)
    logger.restore_stdout(interceptor)

    summary = {
        "model":           MODEL_NAME,
        "benchmark":       BENCHMARK_NAME,
        "total_elapsed_s": elapsed,
        "log_entries":     len(logger.entries),
        "outputs": {
            "report":    "outputs/llama3.1_8b_causal_judgment_report.md",
            "qa_detail": "outputs/qa_detail.md",
            "gif":       "outputs/pipeline_flow.gif",
            "log":       LOG_FILE,
        },
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open("outputs/pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"  报告:      outputs/llama3.1_8b_causal_judgment_report.md")
    print(f"  逐题对照:  outputs/qa_detail.md")
    print(f"  GIF:       outputs/pipeline_flow.gif")
    print(f"  日志:      {LOG_FILE}  ({len(logger.entries)} 条事件)")
    print(f"  耗时:      {elapsed}s")
    print("="*60)


if __name__ == "__main__":
    main()
