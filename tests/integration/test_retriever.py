"""检索链路冒烟测试：不经过 Agent，直接验证「改写 → 召回 → 重排 → 结构化片段」。

用法：
    python tests/integration/test_retriever.py
    python tests/integration/test_retriever.py "公司不给我交社保，我能告他吗？"
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

# 脚本自己把仓库根目录加进 sys.path，这样在仓库根目录直接 python tests/integration/xxx.py 也能跑
ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.retriever import search_and_rerank  # noqa: E402

DEFAULT_QUESTION = "公司不给我交社保，我能告他吗？"


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION
    print("=== 直接测试检索器 ===")
    print("问题: " + question)
    started = time.perf_counter()
    result = search_and_rerank(question)
    print("\n=== 检索结果（耗时 %.1fs）===" % (time.perf_counter() - started))
    print(result)


if __name__ == "__main__":
    main()
