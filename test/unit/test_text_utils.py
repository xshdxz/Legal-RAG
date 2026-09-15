"""中文数字与条号解析单测（零依赖）。"""
from __future__ import annotations

import pytest

from src.text_utils import cn_to_int, extract_article_numbers


@pytest.mark.parametrize("cn, expected", [
    ("一", 1),
    ("十", 10),
    ("十九", 19),
    ("二十", 20),
    ("一百零三", 103),
    ("四百零二", 402),
    ("三百零六", 306),
    ("一千二百六十", 1260),
])
def test_cn_to_int(cn: str, expected: int) -> None:
    assert cn_to_int(cn) == expected


@pytest.mark.parametrize("text, expected", [
    ("民法典第402条", [402]),
    ("第一百零八条", [108]),
    ("民法典第402条和第一百零八条", [108, 402]),
    ("没有任何条号", []),
])
def test_extract_article_numbers(text: str, expected: list) -> None:
    assert extract_article_numbers(text) == expected


def test_supports_arabic_form_used_by_users() -> None:
    """用户经常写阿拉伯数字，而法条原文是中文数字 —— 必须两种都认。"""
    assert extract_article_numbers("《民法典》第 402 条怎么规定的") == [402]
