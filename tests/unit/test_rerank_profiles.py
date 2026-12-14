"""重排配置单元（打分查询 + 阈值）判定单测（零依赖）。

为什么值得单独测：`RERANK_QUERY`（重排用哪个查询打分）和 `SCORE_THRESHOLD`（阈值）
是**一对耦合参数** —— 换打分查询等于换一套分数标定，旧阈值立刻失效。
实测踩过这个坑：改成 original 后分数分布整体低一个数量级，
0.30 的阈值把所有片段滤掉 → 检索返回空 → 模型答「知识库未收录」，
而且**不报错**，只是安静地答错。
所以这里的判定是「换查询必须连带给阈值」的强制点，写错的后果是那道闸门形同虚设。

用法：python -m pytest tests/unit/test_rerank_profiles.py
"""
from __future__ import annotations

import logging

import pytest

from src.rerank_profiles import (
    ALLOWED_QUERIES,
    RERANK_PROFILES,
    get_rerank_profile,
    resolve_profile,
)

# ------------------------------------------------------------------ 表自身的约束


def test_registered_profiles_are_well_formed() -> None:
    """表里每条 profile 都必须自洽：阈值在 (0, 1]，查询模式是已知的三种之一。

    这是给「往表里加新 profile 的人」的护栏：标定值写错（比如 0.02 写成 0.2、
    query 拼错）应该在单测里炸掉，而不是等到线上检索返回空。
    """
    assert RERANK_PROFILES, "至少要有一条 profile"
    for name, profile in RERANK_PROFILES.items():
        assert name == profile.name
        assert profile.query in ALLOWED_QUERIES
        assert 0.0 < profile.threshold <= 1.0
        assert profile.basis.strip(), "必须写明标定依据（哪次实验、多少题）"


def test_rewritten_profile_keeps_calibrated_values() -> None:
    """默认值是 27 题标定出来的，不能被顺手改掉 —— 改了就必须重新标定并改依据。"""
    profile = resolve_profile()
    assert profile.name == "rewritten"
    assert profile.query == "rewritten"
    assert profile.threshold == 0.30


# ------------------------------------------------------------------ 组合规则


def test_unknown_profile_lists_available() -> None:
    with pytest.raises(ValueError) as excinfo:
        resolve_profile(name="original")     # 未标定，故意不在表里
    message = str(excinfo.value)
    assert "rewritten" in message            # 报错要告诉用户有哪些可用


def test_query_override_without_threshold_is_rejected() -> None:
    """只换打分查询、不给阈值 = 拿旧标定配新分数分布，必须拒绝。

    这正是当初把检索打空的组合（RERANK_QUERY=original + SCORE_THRESHOLD=0.30）。
    """
    with pytest.raises(ValueError) as excinfo:
        resolve_profile(query_override="original")
    message = str(excinfo.value)
    assert "SCORE_THRESHOLD" in message      # 要说清缺哪个
    assert "标定" in message                 # 要说清为什么不让这么干


def test_query_override_matching_profile_is_accepted() -> None:
    """显式写出和 profile 一致的查询不算违规（命令行实验的常见写法）。"""
    profile = resolve_profile(query_override="rewritten")
    assert profile.query == "rewritten"
    assert profile.threshold == 0.30


def test_query_and_threshold_override_allowed_with_warning(caplog) -> None:
    """两个都给 = 实验者清楚自己在干什么，放行，但留下「未经标定」的告警痕迹。"""
    with caplog.at_level(logging.WARNING, logger="src.rerank_profiles"):
        profile = resolve_profile(query_override="original", threshold_override=0.02)
    assert profile.query == "original"
    assert profile.threshold == 0.02
    assert any("未标定" in record.getMessage() for record in caplog.records)


def test_threshold_only_override_allowed_with_warning(caplog) -> None:
    """只调阈值是校准实验的常规操作，放行，但告警「未按标定值使用」。"""
    with caplog.at_level(logging.WARNING, logger="src.rerank_profiles"):
        profile = resolve_profile(threshold_override=0.5)
    assert profile.query == "rewritten"
    assert profile.threshold == 0.5
    assert any("未按标定值" in record.getMessage() for record in caplog.records)


def test_no_override_produces_no_warning(caplog) -> None:
    """默认配置不该刷告警 —— 否则告警会被习惯性忽略，真出事时没人看。"""
    with caplog.at_level(logging.WARNING, logger="src.rerank_profiles"):
        resolve_profile()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# ------------------------------------------------------------------ 数值边界


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5, 2.0])
def test_threshold_out_of_range_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        resolve_profile(threshold_override=bad)


def test_unknown_query_override_is_rejected() -> None:
    with pytest.raises(ValueError):
        resolve_profile(query_override="both2", threshold_override=0.1)


# ------------------------------------------------------------------ 环境变量入口


def test_env_default_is_rewritten_profile(monkeypatch) -> None:
    for key in ("RERANK_PROFILE", "RERANK_QUERY", "SCORE_THRESHOLD"):
        monkeypatch.delenv(key, raising=False)
    profile = get_rerank_profile()
    assert (profile.name, profile.query, profile.threshold) == ("rewritten", "rewritten", 0.30)


def test_env_accepts_case_and_whitespace(monkeypatch) -> None:
    monkeypatch.setenv("RERANK_PROFILE", "  Rewritten  ")
    assert get_rerank_profile().name == "rewritten"


def test_env_query_without_threshold_is_rejected(monkeypatch) -> None:
    monkeypatch.delenv("SCORE_THRESHOLD", raising=False)
    monkeypatch.setenv("RERANK_QUERY", "original")
    with pytest.raises(ValueError):
        get_rerank_profile()


def test_env_query_and_threshold_are_accepted(monkeypatch) -> None:
    monkeypatch.setenv("RERANK_QUERY", "original")
    monkeypatch.setenv("SCORE_THRESHOLD", "0.02")
    profile = get_rerank_profile()
    assert (profile.query, profile.threshold) == ("original", 0.02)


def test_env_non_numeric_threshold_gives_clear_error(monkeypatch) -> None:
    monkeypatch.setenv("SCORE_THRESHOLD", "abc")
    with pytest.raises(ValueError) as excinfo:
        get_rerank_profile()
    assert "SCORE_THRESHOLD" in str(excinfo.value)
