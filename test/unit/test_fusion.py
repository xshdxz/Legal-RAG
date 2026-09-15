"""RRF 融合单测：验证「按名次融合」确实优于「直接拼接」。

这是把重排候选从 40 条截断到 15 条的前提 —— 排序错了，截断就会把好结果截掉。
"""
from __future__ import annotations

from langchain_core.documents import Document

from src.fusion import doc_key, rrf_fuse


def make(article_no: int, law: str = "中华人民共和国民法典") -> Document:
    return Document(page_content="第%d条 内容" % article_no,
                    metadata={"law": law, "article_no": article_no})


def test_deduplicates_same_article_across_lists() -> None:
    list_a = [make(1), make(2)]
    list_b = [make(2), make(3)]
    fused = rrf_fuse([list_a, list_b])
    assert len(fused) == 3, "同一条法条被两路召回时只应保留一份"
    assert fused[0].metadata["article_no"] == 2, "两路都命中的应排在最前"


def test_rank_fusion_beats_concatenation() -> None:
    """第二路排第 1 的结果，必须排在第一条路排第 3 的结果之前。

    直接拼接会把第二路整体放到后面 —— 一旦按名次截断，第 1 名就被截掉了。
    """
    list_a = [make(10), make(11), make(12)]
    list_b = [make(20), make(21)]
    order = [doc.metadata["article_no"] for doc in rrf_fuse([list_a, list_b])]
    assert order.index(20) < order.index(12)
    naive = [d.metadata["article_no"] for d in list_a + list_b]
    assert naive.index(20) > naive.index(12), "这正是直接拼接会犯的错"


def test_doc_key_falls_back_without_metadata() -> None:
    plain = Document(page_content="没有元数据的片段", metadata={})
    assert doc_key(plain) == ("", "没有元数据的片段")
