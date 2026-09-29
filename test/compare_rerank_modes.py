"""重排打分查询模式对照：离线重算，不需要模型。

为什么要有这个脚本：test/exp_rerank_query.py 要跑一次完整检索+重排（约 6 分钟/模式），
而结论所需的全部数据其实都已经躺在 test/tune_threshold.py 的候选缓存里 ——
只要两种模式跑在同一批题上，阈值表、命中率、MRR 都是纯计算，秒级可出。

这个脚本存在的直接原因是一次取样偏差事故：早先比 rewritten vs original 时，
original 跑 55 题、rewritten 只跑 27 题，两组题不一样，得出的「original 命中率更高」
完全来自题目难度差异。所以这里第一件事就是校验题号是否一致，不一致直接报错。

用法：
    python test/compare_rerank_modes.py                                # 打印对照表
    python test/compare_rerank_modes.py --markdown docs/reports/x.md   # 同时写出报告
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "docs", "reports")
TOP_K = 5
THRESHOLDS = (0.02, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)

MODES = (
    ("rewritten", "threshold_cache.rewritten.json", 0.30),   # 第三项 = 该模式实际部署用的阈值
    ("original", "threshold_cache.original.json", 0.02),
)


def load_cache(filename):
    path = os.path.join(REPORTS, filename)
    if not os.path.exists(path):
        raise SystemExit("缺少缓存 %s，先跑 RERANK_QUERY=<模式> SCORE_THRESHOLD=<占位阈值> "
                         "python test/tune_threshold.py --refresh" % path)
    data = json.load(open(path, encoding="utf-8"))
    if not isinstance(data, dict) or "signature" not in data:
        raise SystemExit("%s 是旧格式（无指纹），无法确认它属于哪种模式" % path)
    return data["rows"], data["signature"]


def law_hits(rows, threshold):
    """返回（空结果题数, 命中题数, 平均返回条数）。"""
    empty = hits = 0
    counts = []
    for row in rows:
        gold = set(row["gold_laws"])
        kept = [x for x in row["ranked"] if x["score"] >= threshold][:TOP_K]
        counts.append(len(kept))
        if not kept:
            empty += 1
        elif any(x["law"] in gold for x in kept):
            hits += 1
    return empty, hits, statistics.fmean(counts)


def gold_rank(row, threshold):
    gold = set(row["gold_laws"])
    kept = [x for x in row["ranked"] if x["score"] >= threshold][:TOP_K]
    for index, item in enumerate(kept, 1):
        if item["law"] in gold:
            return index
    return None


def mrr(rows, threshold):
    ranks = [gold_rank(r, threshold) for r in rows]
    return statistics.fmean([1.0 / k if k else 0.0 for k in ranks])


def write_markdown(path, loaded, deployed, safe, at, total):
    header = " | ".join("%s（阈值 %.2f）" % (m, deployed[m]) for m, _f, _t in MODES)
    rows_md = [
        ("法律命中 law_hit@5（主指标）", lambda m: "%.1f%%" % at[m][0]),
        ("MRR（正确法律排名质量）", lambda m: "%.4f" % at[m][1]),
        ("平均返回条数", lambda m: "%.2f" % at[m][2]),
        ("空结果题数", lambda m: "%d" % at[m][3]),
        ("掉出前 5 的题", lambda m: ("、".join("#%s" % i for i in at[m][4]) or "无")),
        ("安全阈值区间（空结果=0）", lambda m: "%.2f ~ %.2f" % safe[m]),
    ]
    lines = [
        "# 重排打分查询对照（rewritten vs original）",
        "",
        "由 test/compare_rerank_modes.py 生成，数据来自两种模式在同一批题上的候选缓存，",
        "纯离线重算，不需要模型。",
        "",
        "| 指标（%d 题，各自按实际部署的阈值计） | %s |" % (total, header),
        "| --- |" + " --- |" * len(MODES),
    ]
    for label, fn in rows_md:
        lines.append("| %s | %s |" % (label, " | ".join(fn(m) for m, _f, _t in MODES)))
    lines += ["", "## 全阈值对照", "",
              "| 阈值 | %s |" % " | ".join(m for m, _f, _t in MODES),
              "| --- |" + " --- |" * len(MODES)]
    for th in THRESHOLDS:
        cells = []
        for _mode, rows in loaded.items():
            empty, hits, avg = law_hits(rows, th)
            cells.append("空 %d / 命中 %.1f%% / %.2f 条" % (empty, 100.0 * hits / len(rows), avg))
        lines.append("| %.2f | %s |" % (th, " | ".join(cells)))
    lines += ["", "## 结论", "",
              "**保持默认 rewritten。** 主指标 law_hit 在全量评估里已到 100%（天花板），",
              "而 original 的 MRR 更差（正确法律被排到更后）、可用阈值区间塌缩到单点 0.02。",
              "完整理由见 AGENTS.md 第 5 节。", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown", default="", help="把报告写到指定路径")
    args = parser.parse_args()

    loaded, deployed = {}, {}
    for mode, filename, threshold in MODES:
        rows, sig = load_cache(filename)
        loaded[mode] = rows
        deployed[mode] = threshold
        print("%-10s 题数=%-3d 部署阈值=%.2f 指纹=%s" % (mode, len(rows), threshold, sig))

    ids = {mode: [r["id"] for r in rows] for mode, rows in loaded.items()}
    first = next(iter(ids.values()))
    for mode, other in ids.items():
        if other != first:
            raise SystemExit("题号不一致（%s 与基准不同），两组样本必须来自同一批题" % mode)

    # 安全区间：不产生空结果的阈值范围 —— 区间越窄，这个模式越「脆」
    safe = {}
    for mode, rows in loaded.items():
        ok = [th for th in THRESHOLDS if law_hits(rows, th)[0] == 0]
        if not ok:
            raise SystemExit("%s 在所有测试阈值下都会产生空结果" % mode)
        safe[mode] = (min(ok), max(ok))

    # 主对照：各自按「实际部署会用」的阈值计。用最高安全阈值来比是错的 ——
    # 那不是部署值，会低估分数分布较宽的那个模式。
    at = {}
    for mode, rows in loaded.items():
        th = deployed[mode]
        empty, hits, avg = law_hits(rows, th)
        at[mode] = (100.0 * hits / len(rows), mrr(rows, th), avg, empty,
                    [r["id"] for r in rows if gold_rank(r, th) is None])
        print("%-10s @部署阈值 %.2f  空结果 %d  命中 %.1f%%  MRR %.4f  平均条数 %.2f  掉出前5: %s"
              % (mode, th, at[mode][3], at[mode][0], at[mode][1], at[mode][2], at[mode][4] or "无"))
    print("安全阈值区间（不产生空结果）: "
          + " | ".join("%s %.2f~%.2f" % (m, safe[m][0], safe[m][1]) for m in loaded))

    print()
    print("%-7s | %-24s | %-24s" % ("阈值", MODES[0][0], MODES[1][0]))
    print("-" * 62)
    for th in THRESHOLDS:
        cells = []
        for _mode, rows in loaded.items():
            empty, hits, avg = law_hits(rows, th)
            cells.append("%2d  %5.1f%%  %4.2f" % (empty, 100.0 * hits / len(rows), avg))
        print("%-7.2f | %-24s | %-24s" % (th, cells[0], cells[1]))

    if args.markdown:
        write_markdown(args.markdown, loaded, deployed, safe, at, len(first))
        print("\n报告已写入 " + args.markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
