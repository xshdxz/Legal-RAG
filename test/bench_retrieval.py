"""检索链路性能基准：验证「减少重排候选数」这类优化到底省了多少时间。

只跑检索、不调用大模型写答案，所以又快又便宜（每题只花一次 Query 改写调用）。
进程内先跑一题热身，把模型加载时间排除在统计之外。

用法：
    python test/bench_retrieval.py            # 评估集前 5 题
    python test/bench_retrieval.py --limit 8
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retriever import retrieve_documents     # noqa: E402

EVAL_SET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_set.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    cases = json.load(open(EVAL_SET, encoding="utf-8"))[:args.limit]
    questions = [c["question"] for c in cases]

    print("热身（加载向量库、BM25、重排模型）...")
    retrieve_documents(questions[0])

    timings = []
    print()
    print("%-40s %9s %8s" % ("问题", "耗时(s)", "返回条数"))
    print("-" * 62)
    for question in questions:
        started = time.perf_counter()
        docs = retrieve_documents(question)
        elapsed = time.perf_counter() - started
        timings.append(elapsed)
        print("%-40s %9.2f %8d" % (question[:38], elapsed, len(docs)))

    print("-" * 62)
    print("题数 %d ｜ 平均 %.2fs ｜ 中位数 %.2fs ｜ 最慢 %.2fs"
          % (len(timings), statistics.fmean(timings), statistics.median(timings), max(timings)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
