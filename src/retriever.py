"""检索链路：Query 改写 → 混合检索（BM25 + 向量）→ 重排 → 结构化法条片段。

两个设计要点：
  1. 惰性加载。LLM 客户端、向量库、BM25 索引、重排模型原先全部在模块顶层初始化，
     导致 import src.retriever 本身就要几十秒并常驻几百 MB 内存，
     连只想跑个建库脚本或改一句 Prompt 都会被拖住。这里用 lru_cache 做惰性单例。
  2. 结构化出处。返回给模型的是「法名 + 条号 + 章节」，法名来自建库时写入的元数据，
     而不是让模型从文件名（中华人民共和国社会保险法_20181229.txt）去猜法名。
     引用信息由检索层提供、而不是由模型生成，是抑制「编造法条」最有效的一环。
"""
from __future__ import annotations

import concurrent.futures
import os
import time
from functools import lru_cache

import jieba
from FlagEmbedding import FlagReranker
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from src.config import get_llm, get_vectorstore
from src.fusion import rrf_fuse
from src.logging_utils import get_logger
from src.paths import RERANKER_MODEL_DIR

logger = get_logger(__name__)

# ------------------------------------------------------------------ 可调参数
BM25_K = 10                 # BM25 召回条数
VECTOR_K = 15               # 向量召回条数
ENSEMBLE_WEIGHTS = [0.4, 0.6]   # BM25 权重 / 向量权重
SCORE_THRESHOLD = 0.15      # 重排分数阈值，低于它的片段一律不给模型（宁缺毋滥）
TOP_K = 5                   # 最多给模型几条法条
# 送进重排模型的候选上限。重排是 CPU 上逐条精读，成本与候选数近似成正比：
# 实测 40 条候选要 19s、21 条要 4.5s。既然最终只取前 5 条，
# 就没必要把整张候选表都精读一遍 —— 先按名次融合排出优先级，只精读最有希望的一批。
RERANK_MAX_CANDIDATES = int(os.getenv("RERANK_MAX_CANDIDATES", "15"))
NO_RESULT_HINT = "【查询失败】未找到相关法条，请停止重试，告知用户知识库暂无收录。"

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个法律检索助手。把用户的口语化问题改写成严谨的法律术语，只输出改写后的句子，不要解释。\n"
     "【规则】\n"
     "1. 法律简称扩展为全称：社保→社会保险；劳动法→中华人民共和国劳动法；"
     "离婚→解除婚姻关系；净身出户→不分得夫妻共同财产；告他→提起诉讼。\n"
     "2. 阿拉伯数字条号改写成中文条号：第402条→第四百零二条。\n"
     "3. 保留用户给出的关键事实（金额、时间、行为），不要脑补用户没说过的事实。"),
    ("user", "{question}"),
])


# ------------------------------------------------------------------ 惰性单例
@lru_cache(maxsize=1)
def get_reranker() -> FlagReranker:
    """BGE 重排模型。只加载一次，第一次真正要用时才加载。"""
    path = RERANKER_MODEL_DIR
    logger.info("加载重排模型: %s", path)
    return FlagReranker(path, use_fp16=False)


@lru_cache(maxsize=1)
def get_search_engine():
    """返回 (llm, ensemble_retriever)，同样只在第一次检索时构建。"""
    vectorstore = get_vectorstore()
    payload = vectorstore.get(include=["documents", "metadatas"])
    texts = payload.get("documents") or []
    metadatas = payload.get("metadatas") or []
    if not texts:
        raise RuntimeError("向量库为空，请先执行: python rebuild_db.py")

    # metadatas 必须一起传：否则 BM25 召回出来的 Document 元数据是空的，
    # 既拿不到法名/条号（引用退化成「未知来源」），也没法和向量召回的结果去重
    # （同一条法条会以「有元数据」和「无元数据」两种身份各出现一次）。
    bm25 = BM25Retriever.from_texts(
        texts, metadatas=metadatas, preprocess_func=lambda t: list(jieba.cut(t)),
    )
    bm25.k = BM25_K
    vector = vectorstore.as_retriever(search_kwargs={"k": VECTOR_K})
    ensemble = EnsembleRetriever(retrievers=[bm25, vector], weights=ENSEMBLE_WEIGHTS)
    logger.info("检索器就绪：语料 %d 条，BM25 top-%d + 向量 top-%d", len(texts), BM25_K, VECTOR_K)
    return get_llm(), ensemble


# ------------------------------------------------------------------ 各步骤
def rewrite_question(question: str, llm=None) -> str:
    """用 LLM 把口语化问题改写成法律术语。失败时退回原问题，绝不让检索因改写失败而中断。"""
    if llm is None:
        llm, _ = get_search_engine()
    try:
        rewritten = llm.invoke(REWRITE_PROMPT.format_messages(question=question)).content
        rewritten = (rewritten or "").strip().strip('"').strip()
    except Exception as exc:                       # noqa: BLE001 - 检索不该被改写失败拖垮
        logger.warning("Query 改写失败，改用原问题检索: %s", exc)
        return question
    if not rewritten:
        return question
    logger.debug("Query 改写: %s -> %s", question, rewritten)
    return rewritten


def retrieve_documents(question: str, top_k: int = TOP_K) -> list[Document]:
    """检索主流程：改写 → 双路并行召回 → 合并去重 → 重排 → 阈值过滤。"""
    started = time.perf_counter()
    llm, ensemble = get_search_engine()
    rewritten = rewrite_question(question, llm)
    after_rewrite = time.perf_counter()

    # 原句和改写句各召回一次：原句保口语线索，改写句保法律术语线索，谁也替代不了谁
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        future_original = executor.submit(ensemble.invoke, question)
        future_rewritten = executor.submit(ensemble.invoke, rewritten)
        docs_original = future_original.result()
        docs_rewritten = future_rewritten.result()

    # 融合逻辑已抽到 src/fusion.py（纯算法、零重依赖，可在 CI 里单测）
    fused = rrf_fuse([docs_original, docs_rewritten])
    after_recall = time.perf_counter()
    candidates = fused[:RERANK_MAX_CANDIDATES]
    logger.info("召回：原句 %d 条 + 改写句 %d 条 → RRF 融合 %d 条 → 取前 %d 条送重排",
                len(docs_original), len(docs_rewritten), len(fused), len(candidates))
    if not candidates:
        return []

    reranker = get_reranker()
    pairs = [[rewritten, doc.page_content] for doc in candidates]
    scores = reranker.compute_score(pairs, normalize=True)
    if not isinstance(scores, list):        # 只有 1 条候选时 FlagEmbedding 返回标量而不是列表
        scores = [scores]

    # 长度不一致说明 FlagEmbedding 的行为和预期不符（历史上它只有 1 条输入时会返回标量），
    # 与其静默截断，不如留下一条可查的告警。
    if len(scores) != len(candidates):
        logger.warning("重排分数与候选数不一致：%d vs %d", len(scores), len(candidates))
    ranked = sorted(zip(scores, candidates, strict=False), key=lambda item: item[0], reverse=True)
    for rank, (score, doc) in enumerate(ranked[:5], 1):
        meta = doc.metadata or {}
        logger.debug("  重排 #%d 得分=%.4f 《%s》%s", rank, score,
                     meta.get("law", "?"), meta.get("article", ""))

    kept = [doc for score, doc in ranked if score >= SCORE_THRESHOLD]
    after_rerank = time.perf_counter()
    # 分段计时：重排是整条链路里最贵的一步（CPU 上逐条精读），
    # 单独量出来才知道该优化哪里、优化完有没有用。
    logger.info("检索完成：候选 %d → 保留 %d；改写 %.2fs / 召回 %.2fs / 重排 %.2fs",
                len(candidates), len(kept),
                after_rewrite - started, after_recall - after_rewrite, after_rerank - after_recall)
    return kept[:top_k]


def format_snippets(docs: list[Document]) -> str:
    """把法条渲染成带结构化出处的文本，供模型直接引用。"""
    blocks = []
    for index, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        law = meta.get("law") or meta.get("source") or "未知来源"
        head = "【法条片段 %d】《%s》%s" % (index, law, meta.get("article", ""))
        if meta.get("chapter"):
            head += "（%s）" % meta["chapter"]
        # 时效提示：库里的版本不是现行有效时，必须让模型看见并转告用户。
        # status / version_date 来自 legal_docs/_manifest.json，建库时写进元数据。
        if meta.get("status") and meta["status"] != "effective":
            head += "（⚠️ 本库收录的是 %s 版本，该法此后可能已修订，引用前请核实最新版本）" % (
                meta.get("version_date") or "较早")
        blocks.append(head + "\n" + (doc.page_content or ""))
    return "\n\n".join(blocks)


def search_and_rerank(question: str) -> str:
    """对外的检索入口：返回给模型的法条文本，或「查询失败」提示。"""
    docs = retrieve_documents(question)
    if not docs:
        return NO_RESULT_HINT
    return format_snippets(docs)
