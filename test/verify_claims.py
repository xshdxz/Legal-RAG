"""把「未被片段支撑的论断」分成两类：法律上错误的（真幻觉） vs 正确但没被引用的（外溢）。

为什么必须分开：**忠实度指标只回答「有没有依据」，回答不了「对不对」**。
实测（30 条全量评估）38 条未被支撑的论断里，34 条法律上正确 ——
如果一律当成幻觉，就会把「有用的专业补充」和「危险的编造」混为一谈，
既高估了风险，也指不出该改哪里。

这个脚本是 eval_runner 的补充：它消费评估报告里已经存好的 unsupported 论断，
不需要重跑检索与生成，只花几次核查调用。

用法：
    python test/verify_claims.py docs/reports/eval_faithfulness_full.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import get_llm  # noqa: E402

SYSTEM = (
    "你是严谨的法律事实核查员。下面给出若干条法律论断，它们都不在检索到的法条片段中。\n"
    "请依据你自己的中国法律知识，逐条判断该论断本身是否成立：\n"
    '- "wrong"：法律上错误、过时或与现行法不符 —— 这是必须修的幻觉\n'
    '- "uncited"：法律上正确，只是本次检索片段里没有 —— 属于合理的专业补充\n'
    '不确定时判 "wrong"（宁可严一点）。\n'
    '只输出 JSON：{"items": [{"text": "论断原文", "verdict": "wrong" 或 "uncited", "note": "一句话"}]}'
)
BATCH = 12


def classify(llm, items: list[dict]) -> dict:
    verdicts = {}
    for start in range(0, len(items), BATCH):
        batch = items[start:start + BATCH]
        payload = "\n".join("%d. %s" % (i + 1, x["text"]) for i, x in enumerate(batch))
        try:
            raw = llm.invoke([("system", SYSTEM), ("user", payload)]).content
            matched = re.search(r"\{.*\}", raw, re.S)
            parsed = json.loads(matched.group(0))
            for index, entry in enumerate(parsed.get("items", [])):
                if index < len(batch):
                    verdicts[(batch[index]["case"], batch[index]["text"])] = (
                        entry.get("verdict"), entry.get("note", ""))
        except Exception as exc:                   # noqa: BLE001
            print("  批次核查失败（记为未判定）: %s" % exc)
    return verdicts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", help="eval_runner --judge-faithfulness 产出的报告路径")
    args = parser.parse_args()

    data = json.load(open(args.report, encoding="utf-8"))
    items = [{"case": row["id"], "text": text}
             for row in data["results"] for text in (row.get("unsupported") or [])]

    print("待核查论断：%d 条（来自 %s）\n" % (len(items), args.report))
    if not items:
        print("报告里没有被标记为「未被支撑」的论断，无需核查。")
        return 0

    verdicts = classify(get_llm(temperature=0), items)

    wrong = uncited = unknown = 0
    print("%-6s %-8s %s" % ("题号", "判定", "论断"))
    print("-" * 96)
    for item in items:
        verdict, _ = verdicts.get((item["case"], item["text"]), (None, ""))
        label = {"wrong": "错误!", "uncited": "未引用"}.get(verdict, "未判定")
        wrong += verdict == "wrong"
        uncited += verdict == "uncited"
        unknown += verdict is None
        print("%-6s %-8s %s" % ("#" + str(item["case"]), label, item["text"][:62]))
    print("-" * 96)

    total = wrong + uncited + unknown
    print("合计 %d 条：法律上错误 %d 条（真幻觉）｜ 正确但未引用 %d 条｜ 未判定 %d 条"
          % (total, wrong, uncited, unknown))
    if total:
        print("真幻觉占比：%.1f%%　—— 这个数才是「幻觉率」，忠实度指标会把它和「有依据但没引用」混在一起。"
              % (100.0 * wrong / total))
    print("\n提醒：核查员本身也会误判（实测它把「刑事判决上诉期为 10 日」这条正确表述判成了错误）。")
    print("     逐条人工过一遍「错误!」标记的条目再下结论。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
