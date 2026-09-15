"""多路召回结果融合（Reciprocal Rank Fusion）。

为什么单独成文件：这段是纯算法，只依赖 langchain_core 的 Document，
但原先写在 retriever.py 里，而 retriever 顶部 import 了 FlagEmbedding（要 torch）。
想单测一个排序算法却要先装模型，显然不合理 —— 抽出来之后它在 CI 里秒跑。
"""
from __future__ import annotations

from langchain_core.documents import Document

# RRF 的平滑常数，取 60 是原论文的默认值：
# 分数 = Σ 1/(K + 排名)，排名第 1 得 1/61、第 10 得 1/70。
RRF_K = 60


def doc_key(doc: Document) -> tuple:
    """去重键：优先用 (法名, 条号)；没有元数据时退回文件名 + 正文前缀。

    用「法条身份」而不是「正文内容」做键，是因为同一条法条可能被
    BM25 与向量两路分别召回，正文一模一样但对象不同。
    """
    meta = doc.metadata or {}
    if meta.get("law") and meta.get("article_no") is not None:
        return (meta["law"], int(meta["article_no"]))
    return (meta.get("source", ""), (doc.page_content or "")[:80])


def rrf_fuse(ranked_lists: list[list[Document]], k: int = RRF_K) -> list[Document]:
    """按「名次」融合多路召回结果，返回按融合分降序排列的文档。

    为什么不能直接拼接：原实现是「原句召回的全部结果 + 改写句召回的全部结果」
    首尾相接，于是改写句那一路排第 1 的文档，名次可能还不如原句那一路排第 25 的。
    以前全量重排时无所谓，但一旦要按名次截断取前 N 条，这种排序就是致命的。

    为什么用 RRF 而不是分数加权：BM25 分数和向量相似度的量纲完全不同，
    直接加权需要各自的归一化，而名次天然可比 —— 这正是 RRF 被广泛使用的原因。
    它也是 EnsembleRetriever 内部融合 BM25 与向量时用的同一套算法。
    """
    scores: dict = {}
    documents: dict = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = doc_key(doc)
            documents.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [documents[key] for key, _ in ordered]


def rrf_scores(ranked_lists: list[list[Document]], k: int = RRF_K) -> dict:
    """返回 {去重键: 融合分}，便于调试与阈值分析。"""
    scores: dict = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return scores
