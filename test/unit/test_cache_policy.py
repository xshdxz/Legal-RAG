"""语义缓存有效性判定单测（零依赖）。

为什么值得单独测：这段判定决定「旧答案还能不能拿出来用」。
写错的后果不是报错，而是**安静地返回过期/旧版本的答案** ——
改了 Prompt 或检索参数、版本号却没生效，或者过期条目永远命中，
用户看到的是与当前版本无关的法律意见，而且没有任何迹象。

用法：python -m pytest test/unit/test_cache_policy.py
"""
from __future__ import annotations

from src.cache_policy import is_fresh

VERSION = "v2"
TTL = 1000.0
NOW = 1_700_000_000.0


def _meta(created_at, version: str = VERSION) -> dict:
    return {"cache_version": version, "created_at": created_at, "response": "答案"}


def test_fresh_when_version_matches_and_not_expired() -> None:
    assert is_fresh(_meta(NOW - 10), VERSION, TTL, now=NOW) is True


def test_stale_when_version_differs() -> None:
    """改了 Prompt / 检索参数就该整体失效 —— 这是版本号的唯一作用。"""
    assert is_fresh(_meta(NOW - 10, version="v1"), VERSION, TTL, now=NOW) is False


def test_stale_when_version_missing() -> None:
    meta = {"created_at": NOW - 10}
    assert is_fresh(meta, VERSION, TTL, now=NOW) is False


def test_stale_at_exact_ttl_boundary() -> None:
    """边界取严：正好等于 TTL 视为过期（实现用的是 <）。"""
    assert is_fresh(_meta(NOW - TTL), VERSION, TTL, now=NOW) is False
    assert is_fresh(_meta(NOW - TTL + 1), VERSION, TTL, now=NOW) is True


def test_stale_when_created_at_missing_or_zero() -> None:
    assert is_fresh({"cache_version": VERSION}, VERSION, TTL, now=NOW) is False
    assert is_fresh(_meta(0), VERSION, TTL, now=NOW) is False


def test_stale_instead_of_raising_on_dirty_metadata() -> None:
    """脏字段必须返回 False 而不是抛异常。

    cache_stats() 直接遍历库里的元数据调用本函数，那里没有 try 兜底 ——
    一个写坏的 created_at 会让整个统计（乃至页面）崩掉。
    """
    for bad in ["昨天", None, [], {}, float("nan")]:
        assert is_fresh({"cache_version": VERSION, "created_at": bad},
                        VERSION, TTL, now=NOW) is False


def test_fresh_accepts_string_number() -> None:
    """元数据从 Chroma 读回来可能是字符串，能解析就照常判定。"""
    assert is_fresh(_meta(str(NOW - 10)), VERSION, TTL, now=NOW) is True


def test_non_dict_meta_is_stale() -> None:
    for bad in [None, [], "v2", 42]:
        assert is_fresh(bad, VERSION, TTL, now=NOW) is False


def test_future_timestamp_counts_as_fresh() -> None:
    """时钟回拨/偏移让 created_at 落在未来：负年龄仍小于 TTL，按有效处理。"""
    assert is_fresh(_meta(NOW + 60), VERSION, TTL, now=NOW) is True


def test_zero_ttl_disables_cache() -> None:
    assert is_fresh(_meta(NOW), VERSION, 0, now=NOW) is False
