"""语义缓存的有效性判定：版本是否一致、是否过期。

为什么单独成一个**零依赖**模块：这两条规则原本写在 semantic_cache.py 里，
而那个模块顶层要 import chromadb 与 embedding 模型 —— 于是「缓存什么时候算失效」
这种纯逻辑在 CI 里根本测不了（CI 刻意不装 chromadb / torch）。
可它恰恰是最不能写错的一段：判定错了 → 改了 Prompt 却还在返回旧答案，
或者过期条目永远命中，用户拿到的是与当前版本无关、甚至互相矛盾的法律意见。
抽出来之后 tests/unit/test_cache_policy.py 可以零依赖地覆盖各种边界。
"""
from __future__ import annotations

import time

from src.text_utils import extract_article_numbers


def is_fresh(meta: dict | None, version: str, ttl_seconds: float,
             now: float | None = None) -> bool:
    """缓存条目是否仍有效：**版本一致**且**未过期**，两条都满足才算有效。

    任何一条不满足都返回 False —— 「不确定」时宁可重算一次完整链路，
    也不要拿一个来源不明的答案去回答法律问题。

    容错：`meta` 不是字典、`created_at` 缺失/非数字/<=0，一律视为失效。
    这一点是必须的：`cache_stats()` 会直接遍历库里的元数据调用本函数，
    那里没有 try 兜底，一个脏字段不该让整个统计（乃至页面）崩掉。
    """
    if not isinstance(meta, dict):
        return False
    if meta.get("cache_version") != version:
        return False
    try:
        created_at = float(meta.get("created_at", 0) or 0)
    except (TypeError, ValueError):
        return False
    if created_at <= 0:
        return False
    current = time.time() if now is None else now
    return (current - created_at) < ttl_seconds


def is_compatible_query(query: str, cached_query: str) -> bool:
    """两个问题是否允许复用/覆盖同一条缓存（防跨条号串缓存）。

    实测 BGE 向量下「民法典第402条怎么规定的？」与「民法典第403条怎么规定的？」
    余弦相似度高达 0.9645，纯向量阈值挡不住。只要任一问题点名了具体条号，
    就要求两侧抽取到的条号集合完全一致。
    """
    q_nums = set(extract_article_numbers(query or ""))
    c_nums = set(extract_article_numbers(cached_query or ""))
    if q_nums or c_nums:
        return q_nums == c_nums
    return True
