"""零依赖的文本工具：中文数字、条号解析。

为什么单独成文件：这些是纯逻辑，但原先散落在 db_utils.py 里，
而 db_utils 顶部 import 了 pymupdf / langchain_chroma ——
想单测一个「四百零二 → 402」的转换，就得先把 PDF 解析库和向量库全装齐。

抽出来之后有两个好处：
  1. retriever 不必为了一次条号转换去拖 PDF 依赖；
  2. tests/unit/ 下的单测可以零依赖运行，于是能放进 CI（CI 里装不起也跑不动模型）。
"""
from __future__ import annotations

import re

# ------------------------------------------------------------------ 中文数字
CN_DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_UNITS = {"十": 10, "百": 100, "千": 1000}
CN_NUM = "零一二三四五六七八九十百千万"


def cn_to_int(text: str) -> int:
    """中文数字转阿拉伯数字。

    >>> cn_to_int("四百零二")
    402
    >>> cn_to_int("一千二百六十")
    1260
    >>> cn_to_int("十九")
    19
    """
    section = 0
    current = 0
    for char in text:
        if char in CN_UNITS:
            section += (current or 1) * CN_UNITS[char]
            current = 0
        elif char in CN_DIGITS:
            current = CN_DIGITS[char]
    return section + current


# ------------------------------------------------------------------ 条号解析
_CN_ARTICLE = re.compile(r"第\s*([" + CN_NUM + r"]+)\s*条")
_AR_ARTICLE = re.compile(r"第\s*(\d+)\s*条")


def extract_article_numbers(text: str) -> list[int]:
    """从任意文本里抽出「第X条」的条号，中文数字和阿拉伯数字都认。

    用途：用户问「民法典第四百零二条怎么规定的」时，要先知道他在问第 402 条，
    才能走元数据精确检索（语义检索对精确条号天然不擅长）。
    同时支持「第402条」这种阿拉伯写法 —— 用户经常这么打，而法条原文是中文数字。

    >>> extract_article_numbers("民法典第402条和第一百零八条")
    [402, 108]
    """
    numbers = [cn_to_int(m) for m in _CN_ARTICLE.findall(text)]
    numbers.extend(int(m) for m in _AR_ARTICLE.findall(text))
    return sorted(set(numbers))
