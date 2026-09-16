"""实验：重排该拿哪个查询给候选打分？

背景（来自阈值校准的实测）：正确法律 **100% 都在这 15 条候选里**，
但只有 96.3% 能排进前 5 —— 瓶颈在排序，不在召回、也不在阈值。

当前实现用「改写后的问题」打分。改写是为了**召回**（把口语扩展成法律术语），
但它由 LLM 生成，可能偏离用户原意；拿它当**排序**依据未必最优。

本实验在同一批候选上比较三种打分查询，从而把「查询选择」这一个变量单独隔离出来：

  A. rewritten —— 当前实现（用改写句打分）
  B. original  —— 用户原话
  C. mean      —— 两者都算取平均（更稳，但重排成本翻倍）

指标：top-5 里是否含标注的正确法律（law_hit@5），以及正确条文的平均排名。

用法：
    python test/exp_rerank_query.py              # 全量标注题（约 8 分钟）
    python test/exp_rerank_query.py --limit 8
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.fusion import doc_key, rrf_fuse  # noqa: E402
from src.retriever import (  # noqa: E402
    RERANK_MAX_CANDIDATES,
    TOP_K,
    find_exact_articles,
    get_reranker,
    get_search_engine,
    rewrite_question,
)

EVAL_SET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_set.json")


def candidates_for(engine, question: str):
    """复现检索链路，拿到「送进重排的那批候选」以及改写句。"""
    rewritten = rewrite_question(question, engine.llm)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        future_a = pool.submit(engine.ensemble.invoke, question)
        future_b = pool.submit(engine.ensemble.invoke, rewritten)
        docs_original, docs_rewritten = future_a.result(), future_b.result()

    fused = rrf_fuse([docs_original, docs_rewritten])
    exact = find_exact_articles(question, engine.store, engine.law_aliases)
    if exact:
        keys = {doc_key(d) for d in exact}
        fused = exact + [d for d in fused if doc_key(d) not in keys]
    return fused[:RERANK_MAX_CANDIDATES], rewritten


def rank_with(reranker, query: str, candidates: list) -> list:
    """用指定查询给候选打分，返回按分降序的文档列表。"""
    if not candidates:
        return []
    scores = reranker.compute_score([[query, d.page_content] for d in candidates], normalize=True)
    if not isinstance(scores, list):
        scores = [scores]
    return [d for _, d in sorted(zip(scores, candidates, strict=False),
                                 key=lambda item: item[0], reverse=True)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    cases = [c for c in json.load(open(EVAL_SET, encoding="utf-8")) if c.get("gold_laws")]
    if args.limit:
        cases = cases[:args.limit]

    engine = get_search_engine()
    reranker = get_reranker()

    print("逐题比较三种打分查询（共 %d 题）...\n" % len(cases))
    print("%-6s %-16s %-16s %-16s" % ("题号", "A 改写句", "B 原问题", "C 平均"))
    print("-" * 58)

    stats = {"rewritten": [], "original": [], "mean": []}
    ranks = {"rewritten": [], "original": [], "mean": []}
    saved: list = []
    for case in cases:
        candidates, rewritten = candidates_for(engine, case["question"])
        gold = set(case["gold_laws"])

        ranked_by = {
            "rewritten": rank_with(reranker, rewritten, candidates),
            "original": rank_with(reranker, case["question"], candidates),
        }
        # C：两次打分取平均（按 doc_key 对齐）
        score_map: dict = {}
        for name in ("rewritten", "original"):
            for position, doc in enumerate(ranked_by[name]):
                score_map.setdefault(doc_key(doc), []).append(1.0 / (position + 1))
        blended = sorted(candidates, key=lambda d: -statistics.fmean(score_map.get(doc_key(d), [0.0])))
        ranked_by["mean"] = blended

        row = []
        rows_for_save = {"id": case["id"], "question": case["question"], "gold_laws": case["gold_laws"]}
        for name in ("rewritten", "original", "mean"):
            ranked = ranked_by[name]
            top = ranked[:TOP_K]
            hit = any((d.metadata or {}).get("law") in gold for d in top)
            hit_rank = next((i + 1 for i, d in enumerate(ranked)
                             if (d.metadata or {}).get("law") in gold), None)
            stats[name].append(1.0 if hit else 0.0)
            if hit_rank:
                ranks[name].append(hit_rank)
            row.append("命中@%d" % hit_rank if hit_rank else "未进候选")
            rows_for_save[name] = {"hit": bool(hit), "rank": hit_rank,
                                   "top5_laws": [(d.metadata or {}).get("law", "") for d in top]}
        saved.append(rows_for_save)
        print("%-6s %-16s %-16s %-16s" % ("#" + str(case["id"]), *row), flush=True)

    print("-" * 58)
    print("%-16s %12s %12s" % ("打分查询", "law_hit@5", "正确项平均排名"))
    for name, label in (("rewritten", "A 改写句（当前）"), ("original", "B 原问题"), ("mean", "C 两者平均")):
        hit_rate = 100.0 * statistics.fmean(stats[name])
        avg_rank = statistics.fmean(ranks[name]) if ranks[name] else float("nan")
        print("%-16s %11.1f%% %12.2f" % (label, hit_rate, avg_rank))

    # 落盘：下次不用重跑就能查「哪个变体漏了哪一题、当时前 5 是哪些法律」
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "docs", "reports", "rerank_query_result.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump({"summary": {name: {"hit_rate": 100.0 * statistics.fmean(stats[name]),
                                  "avg_rank": statistics.fmean(ranks[name]) if ranks[name] else None}
                           for name in stats},
               "rows": saved},
              open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n明细已写入 " + out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
