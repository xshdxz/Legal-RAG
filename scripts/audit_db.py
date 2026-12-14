"""向量库体检脚本：验证「每一条法条都在库里」且元数据完整。

原实现的问题是把「切了多少片」当成正确性，实际必须检查条号是否 1..N 连续、
有没有重复条号、有没有缺失元数据。

用法：
    python scripts/audit_db.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.db_utils import audit_database


def main() -> int:
    result = audit_database()
    print("=" * 92)
    print("向量库体检报告")
    print("=" * 92)
    print("切片总数: %d    缺少元数据的切片: %d" % (result["total_chunks"], result["without_metadata"]))
    print()
    print("%-40s %6s %14s %6s %6s" % ("法律", "条数", "条号范围", "缺失", "重复"))
    print("-" * 92)
    for law, info in result["laws"].items():
        low, high = info["range"]
        print("%-40s %6d %14s %6d %6d" % (
            law[:38], info["chunks"], str(low) + ".." + str(high),
            len(info["missing"]), len(info["duplicates"]),
        ))
        if info["missing"]:
            print("      缺失条号: " + ", ".join(map(str, info["missing"][:20])))
        if info["duplicates"]:
            print("      重复条号: " + ", ".join(map(str, info["duplicates"][:20])))
    print("-" * 92)
    print("缺失条文合计: %d    重复条号合计: %d" % (result["missing_total"], result["duplicate_total"]))
    print()
    if result["ok"]:
        print("[通过] 所有法条完整入库，条号连续且无重复。")
        return 0
    print("[失败] 向量库存在问题，请检查上面的缺失/重复条目。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
