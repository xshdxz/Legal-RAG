"""法条切分单测：把最严重的那次事故固定成回归测试。

背景：旧实现用 re.split(r"(?=第X条)") 全局切分，把正文里的交叉引用也当成条文边界，
导致民法典第 402 条被腰斩 —— 条头被丢弃，后半截被挂到「第三百九十五条」名下。
结果是：问第 402 条，检索到的却是被错误归属的片段，引用必然出错。
下面的用例就是钉死这个行为。
"""
from __future__ import annotations

from src.db_utils import parse_articles, parse_articles_fallback

# 第三、第四条正文里都含交叉引用
SAMPLE = (
    "中华人民共和国测试法\n"
    "　　第一条 为了测试，制定本法。\n"
    "　　第二条 本法适用于下列情形：\n"
    "　　（一）第一种情形；\n"
    "　　（二）第二种情形。\n"
    "　　第三条 依照本法第二条规定的条件处理。\n"
    "　　第四条 以本法第二条、第三条为依据的，从其规定。\n"
)


def test_splits_articles_at_line_start_only() -> None:
    articles, info = parse_articles(SAMPLE)
    assert [a["article_no"] for a in articles] == [1, 2, 3, 4]
    assert info["sequential"] is True
    assert info["first"] == 1 and info["last"] == 4


def test_cross_reference_stays_inside_article() -> None:
    """核心回归：正文中的「依照本法第二条」不能被当成新条文起点。"""
    articles, _ = parse_articles(SAMPLE)
    third = articles[2]
    assert third["article"] == "第三条"
    assert "依照本法第二条规定的条件处理" in third["content"]
    fourth = articles[3]
    assert "以本法第二条、第三条为依据" in fourth["content"]


def test_multiline_article_keeps_list_items() -> None:
    articles, _ = parse_articles(SAMPLE)
    second = articles[1]
    assert "（一）第一种情形" in second["content"]
    assert "（二）第二种情形" in second["content"]


CHAPTER_SAMPLE = (
    "第一章 总　则\n"
    "　　第一条 总则里的第一条。\n"
    "第二章 分　则\n"
    "　　第二条 分则里的第二条。\n"
)


def test_chapter_metadata_tracks_current_heading() -> None:
    articles, _ = parse_articles(CHAPTER_SAMPLE)
    assert articles[0]["chapter"] == "第一章 总则"
    assert articles[1]["chapter"] == "第二章 分则"


def test_chapter_heading_not_leaked_into_article_text() -> None:
    """章节标题行不是正文，不能被追加到上一条法条末尾。"""
    articles, _ = parse_articles(CHAPTER_SAMPLE)
    assert "第二章" not in articles[0]["content"]
    assert "第一章" not in articles[0]["content"]


def test_fallback_for_single_line_text() -> None:
    """整篇挤在一行时的兜底切分（例如某些 PDF 抽取结果）。

    注意 parse_articles 返回的是 (articles, report) 元组，别拿 len() 当条数用 ——
    这个断言最初就写错过一次。
    """
    flat = "第一条 甲乙丙丁。第二条 戊己庚辛。第三条 壬癸子丑。"
    articles, _ = parse_articles(flat)
    assert len(articles) == 1, "没有换行结构时行首切分只会切出开头那一条"
    assert len(parse_articles_fallback(flat)) == 3
