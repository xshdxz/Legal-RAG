"""重排分数阈值校准：用数据决定 SCORE_THRESHOLD，而不是凭感觉。

两个设计要点：

  1. **排序与阈值分离**：重排是最贵的一步（CPU 上逐条精读）。
     如果每个阈值都重新跑一遍检索，30 题 × 9 个阈值要跑半小时。
     所以这里只跑一次 rank_candidates，把带分数的候选**缓存到磁盘**，
     之后调整阈值只需读缓存，秒出结果。

  2. **看三个量，而不是只看命中率**：
     - 法律命中率：该题的正确法律有没有被留下（能不能答对）
     - 空结果题数：有多少题会因为全部低于阈值而变成「知识库未收录」
     - 平均返回条数：给模型多少噪声（条数越多、prompt 越长、越容易分散注意力）

用法：
    python test/tune_threshold.py                # 首次跑会缓存候选，约 5 分钟
    python test/tune_threshold.py --refresh      # 强制重新检索
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retriever import TOP_K, rank_candidates  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_SET = os.path.join(ROOT, "eval_set.json")
CACHE = os.path.join(ROOT, "docs", "reports", "threshold_cache.json")

# 从很宽的范围扫，才能看出「从哪里开始掉」
THRESHOLDS = (0.02, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)


def collect(cases: list[dict], refresh: bool) -> list[dict]:
    """跑（或读缓存）检索结果。"""
    if os.path.exists(CACHE) and not refresh:
        data = json.load(open(CACHE, encoding="utf-8"))
        if len(data) == len(cases):
            print("复用缓存 " + CACHE + "（加 --refresh 可强制重跑）\n")
            return data

    print("对 %d 道题各跑一次检索与重排（约 %d 分钟）...\n"
          % (len(cases), max(1, len(cases) * 9 // 60)))
    collected = []
    for case in cases:
        ranked = rank_candidates(case["question"])
        collected.append({
            "id": case["id"],
            "question": case["question"],
            "gold_laws": case["gold_laws"],
            "ranked": [{"score": float(score),
                        "law": (doc.metadata or {}).get("law", ""),
                        "article": (doc.metadata or {}).get("article", "")}
                       for score, doc in ranked],
        })
        print("  #%-2s 候选 %2d 条，最高分 %.4f | %s"
              % (case["id"], len(ranked), ranked[0][0] if ranked else 0.0, case["question"][:28]))
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    json.dump(collected, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("候选已缓存到 " + CACHE + "，后续调阈值可秒出结果。\n")
    return collected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--refresh", action="store_true", help="忽略缓存，重新检索一遍")
    args = parser.parse_args()

    cases = [c for c in json.load(open(EVAL_SET, encoding="utf-8")) if c.get("gold_laws")]
    if args.limit:
        cases = cases[:args.limit]
    collected = collect(cases, args.refresh)

    print("%-8s %10s %12s %12s %10s" % ("阈值", "空结果题数", "法律命中率", "平均返回条数", "平均最低分"))
    print("-" * 60)
    usable = []
    for threshold in THRESHOLDS:
        empty = hits = 0
        counts, lowest = [], []
        for row in collected:
            gold = set(row["gold_laws"])
            kept = [x for x in row["ranked"] if x["score"] >= threshold][:TOP_K]
            counts.append(len(kept))
            if not kept:
                empty += 1
            else:
                lowest.append(kept[-1]["score"])
            if any(x["law"] in gold for x in kept):
                hits += 1
        rate = 100.0 * hits / len(collected)
        print("%-8.2f %10d %11.1f%% %12.2f %10.2f"
              % (threshold, empty, rate, statistics.fmean(counts),
                 statistics.fmean(lowest) if lowest else 0.0))
        if empty == 0:
            usable.append(threshold)
    print("-" * 60)

    ceiling = sum(1 for row in collected
                  if any(x["law"] in set(row["gold_laws"]) for x in row["ranked"]))
    print("召回上限：重排候选里含有正确法律的题目 %d/%d（%.1f%%）—— 阈值再低也不会更高"
          % (ceiling, len(collected), 100.0 * ceiling / len(collected)))
    if usable:
        print("「不产生空结果」前提下可用的最高阈值：%.2f" % max(usable))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
