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

  3. **缓存要带指纹**：缓存里存的是「这批候选在被某种打分查询下的分数」。
     RERANK_QUERY 一换，同样的候选会得到完全不同的分数分布（实测差一个数量级），
     拿旧缓存去扫阈值必然得出错误结论 —— 而且不会报错，只会给出一张看起来合理的表。
     所以文件里记录打分查询 / 候选上限 / 题数，对不上就自动重跑。

用法：
    python test/tune_threshold.py                # 首次跑会缓存候选，约 5 分钟
    python test/tune_threshold.py --refresh      # 强制重新检索
    RERANK_QUERY=original SCORE_THRESHOLD=0.02 python test/tune_threshold.py --refresh
        # 给另一种打分查询收集候选。注意必须**同时**给 SCORE_THRESHOLD：
        # 换打分查询 = 换一套分数标定，src/rerank_profiles.py 会拒绝「只换查询不给阈值」
        # （那正是历史上把检索打空的组合）。收集候选这一步不看阈值，占位值即可；
        # 标定出结果后，把新组合写进 RERANK_PROFILES 表并注明依据。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retriever import (  # noqa: E402
    RERANK_MAX_CANDIDATES,
    RERANK_QUERY,
    TOP_K,
    rank_candidates,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_SET = os.path.join(ROOT, "eval_set.json")
# 缓存按打分查询分开存：一种模式一个文件。
# 之前是共用一个 threshold_cache.json，于是「当前模式的缓存」和「某个模式的存档」
# 会同时存在、内容还可能相同 —— 既乱又容易看错。现在文件名自带模式，一一对应。
CACHE = os.path.join(ROOT, "docs", "reports", "threshold_cache.%s.json" % RERANK_QUERY)

# 从很宽的范围扫，才能看出「从哪里开始掉」
THRESHOLDS = (0.02, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)


def signature(cases: list[dict]) -> dict:
    """缓存指纹：这些参数一变，缓存里的分数就不再可比。"""
    return {
        "rerank_query": RERANK_QUERY,
        "rerank_max_candidates": RERANK_MAX_CANDIDATES,
        "top_k": TOP_K,
        "cases": len(cases),
    }


def load_cache(cases: list[dict]) -> list[dict] | None:
    """读缓存；指纹对不上就返回 None（让调用方重跑），而不是静默复用。"""
    if not os.path.exists(CACHE):
        return None
    try:
        data = json.load(open(CACHE, encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print("缓存读取失败（将重新检索）: %s\n" % exc)
        return None
    if not isinstance(data, dict) or "signature" not in data:
        print("缓存是旧格式（没有指纹），无法确认它是哪种打分查询产出的 —— 重新检索。\n")
        return None
    if data["signature"] != signature(cases):
        print("缓存指纹不符，重新检索：\n  缓存 = %s\n  当前 = %s\n"
              % (data["signature"], signature(cases)))
        return None
    print("复用缓存 " + CACHE + "（加 --refresh 可强制重跑）\n")
    return data["rows"]


def collect(cases: list[dict], refresh: bool) -> list[dict]:
    """跑（或读缓存）检索结果。"""
    if not refresh:
        cached = load_cache(cases)
        if cached is not None:
            return cached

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
    with open(CACHE, "w", encoding="utf-8") as fh:
        json.dump({"signature": signature(cases), "rows": collected},
                  fh, ensure_ascii=False, indent=1)
    print("候选已缓存到 " + CACHE + "（打分查询 %s），后续调阈值可秒出结果。\n" % RERANK_QUERY)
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
