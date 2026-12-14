"""PII 脱敏单测。

这些用例的价值在于把「踩过的坑」固定下来，而不是追求覆盖率：
  - 规则顺序：身份证 18 位落在银行卡 16–19 位区间内，顺序反了就判错类型；
  - 真实写法：案号是「（2023）京0101民初1234号」这种汉字数字交替的形式，
    只允许汉字的字符类会漏掉它（实测漏过）；
  - 本模块不依赖任何第三方库，所以能在 CI 里零成本运行。
"""
from __future__ import annotations

import pytest

from src.security import mask_pii, mask_pii_report


@pytest.mark.parametrize("text, tag", [
    ("我的电话是13800138000", "<PHONE>"),
    ("身份证11010119900307123X", "<ID_CARD>"),
    ("卡号6222021234567890123", "<BANK_CARD>"),
    ("邮箱 zhangsan@example.com", "<EMAIL>"),
    ("案号（2023）京0101民初1234号", "<CASE_NO>"),
])
def test_masks_each_type(text: str, tag: str) -> None:
    masked, hits = mask_pii_report(text)
    assert tag in masked
    assert hits, "命中类型不应为空"


def test_id_card_is_not_mistaken_for_bank_card() -> None:
    """顺序陷阱：身份证必须先于银行卡匹配，否则类型会判错。"""
    masked, hits = mask_pii_report("11010119900307123X")
    assert masked == "<ID_CARD>"
    assert hits == ["身份证号"]


def test_reports_all_hit_types() -> None:
    masked, hits = mask_pii_report("电话13800138000，微信同号，身份证11010119900307123X")
    assert set(hits) == {"手机号", "身份证号"}
    assert "13800138000" not in masked
    assert "11010119900307123X" not in masked


def test_plain_question_untouched() -> None:
    text = "公司不给我交社保，我能告他吗？"
    assert mask_pii(text) == text


def test_empty_input() -> None:
    assert mask_pii("") == ""
    assert mask_pii_report("") == ("", [])
