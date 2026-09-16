"""检索链路：Query 改写 → 混合检索（BM25 + 向量）→ 精确命中 → 重排 → 结构化法条片段。

四个设计要点：
  1. **惰性加载**。LLM 客户端、向量库、BM25 索引、重排模型原先全在模块顶层初始化，
     导致 import src.retriever 就要几十秒并常驻几百 MB 内存。这里用 lru_cache 做惰性单例。
  2. **结构化出处**。返回给模型的是「法名 + 条号 + 章节 + 时效」，法名来自建库元数据，
     而不是让模型从文件名去猜。引用信息由检索层提供而非模型生成，是抑制编造法条的关键。
  3. **精确命中优先**。用户直接点名「民法典第 402 条」时，条号是精确标识，
     不该靠向量相似度去猜 —— 直接用元数据取回并置顶，且不受重排阈值影响。
  4. **排序与阈值分离**。rank_candidates 只负责产出带分数的候选，
     阈值过滤放在 retrieve_documents 里。这样校准阈值时只需跑一次重排，
     就能离线比较不同阈值的取舍（见 test/tune_threshold.py）。
"""
from __future__ import annotations

import concurrent.futures
import os
import time
from functools import lru_cache
from typing import NamedTuple

import jieba
from FlagEmbedding import FlagReranker
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from src.config import get_llm, get_vectorstore
from src.fusion import doc_key, rrf_fuse
from src.law_names import build_law_aliases, resolve_laws
from src.logging_utils import get_logger
from src.paths import RERANKER_MODEL_DIR
from src.text_utils import extract_article_numbers

logger = get_logger(__name__)

# ------------------------------------------------------------------ 可调参数
BM25_K = 10                 # BM25 召回条数
VECTOR_K = 15               # 向量召回条数
ENSEMBLE_WEIGHTS = [0.4, 0.6]   # BM25 权重 / 向量权重
# 重排分数阈值：低于它的片段一律不给模型（宁缺毋滥）。
#
# 取值依据（test/tune_threshold.py 实测，27 道标注题）：
#   阈值 0.02~0.60 → 法律命中率恒为 96.3%，空结果题数恒为 0
#   阈值 0.70      → 命中率掉到 88.9%，出现 2 道空结果
#   阈值 0.80      → 命中率掉到 85.2%
# 也就是说这个阈值在安全区内基本不起作用（重排的归一化分普遍在 0.77 以上），
# 真正的瓶颈是重排的前 5 名排序 —— 正确法律 100% 都在这 15 条候选里，只是有时排不进前 5。
# 取 0.30：比原来的 0.15 居中一些，距离崩溃点 0.70 仍有两倍余量，同时略减送入模型的噪声。
# 想改这个值，先跑一遍 test/tune_threshold.py，别凭感觉调。
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.30"))
TOP_K = 5                   # 最多给模型几条法条
# 送进重排模型的候选上限。重排是 CPU 上逐条精读，成本与候选数近似成正比：
# 实测 40 条候选要 19s、21 条要 4.5s。既然最终只取前 5 条，
# 就没必要把整张候选表都精读一遍 —— 先按名次融合排出优先级，只精读最有希望的一批。
RERANK_MAX_CANDIDATES = int(os.getenv("RERANK_MAX_CANDIDATES", "15"))
# 一次最多精确取回几条：用户偶尔会在一句话里问好几个条号
MAX_EXACT_ARTICLES = int(os.getenv("MAX_EXACT_ARTICLES", "3"))
# 重排用哪个查询给候选打分。实测见 test/exp_rerank_query.py：
#   27 题：rewritten 26/27、original 27/27、both 27/27（正确项平均排名 1.41 / 1.52 / 1.22）
#   55 题：rewritten 54/55、original 55/55、both 55/55（正确项平均排名 1.31 / 1.44 / 1.24）
#
# ⚠️ 千万不要只凭上面的命中率就把默认值改成 original —— 实测踩过这个坑：
# 原问题是口语化的（「离婚冷静期是多久？」），与法条正文（「第一千零七十七条 自婚姻登记机关…」）
# 字面重合度很低，cross-encoder 给出的分数**整体低一个数量级**
# （同一道题：rewritten 最高 0.667 / 中位 0.184；original 最高 0.029 / 中位 0.008）。
# 而 SCORE_THRESHOLD=0.30 是按 rewritten 的分数标定校准的，于是 original 模式下
# 所有片段都被阈值滤掉 → 检索返回空 → 模型只能答「知识库未收录」。
#
# 教训：**换打分查询 = 换了一套分数标定，阈值必须重新校准**；
# 而 exp_rerank_query 只比较了排序（hit@5），没比较分数绝对值，所以当时没暴露这个问题。
# 结论：保持 rewritten 作为默认（它是经过完整校准的）；想换 original/both，
# 必须先用 test/tune_threshold.py 在新分布上重新定阈值，再跑全量评估验证。
RERANK_QUERY = os.getenv("RERANK_QUERY", "rewritten").strip().lower()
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


class SearchEngine(NamedTuple):
    """检索所需的全部共享资源。字段化返回，比裸 tuple 好读也好加字段。"""
    llm: object
    ensemble: object
    store: object            # 向量库句柄，精确命中要用它查元数据
    law_aliases: dict        # 别名 → 法名全称


# ------------------------------------------------------------------ 惰性单例
@lru_cache(maxsize=1)
def get_reranker() -> FlagReranker:
    """BGE 重排模型。只加载一次，第一次真正要用时才加载。"""
    path = RERANKER_MODEL_DIR
    logger.info("加载重排模型: %s", path)
    return FlagReranker(path, use_fp16=False)


@lru_cache(maxsize=1)
def get_search_engine() -> SearchEngine:
    """构建检索引擎（向量库 / BM25 / 别名表），只在第一次检索时执行。"""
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

    laws = {m.get("law") for m in metadatas if m and m.get("law")}
    aliases = build_law_aliases(laws)
    logger.info("检索器就绪：语料 %d 条 / %d 部法律，BM25 top-%d + 向量 top-%d，法名别名 %d 条",
                len(texts), len(laws), BM25_K, VECTOR_K, len(aliases))
    return SearchEngine(llm=get_llm(), ensemble=ensemble, store=vectorstore, law_aliases=aliases)


# ------------------------------------------------------------------ 各步骤
def rewrite_question(question: str, llm=None) -> str:
    """用 LLM 把口语化问题改写成法律术语。失败时退回原问题，绝不让检索因改写失败而中断。"""
    if llm is None:
        llm = get_search_engine().llm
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


def find_exact_articles(question: str, store, law_aliases: dict,
                        max_articles: int = MAX_EXACT_ARTICLES) -> list[Document]:
    """问题里直接点名「某法第几条」时，用元数据精确取回。

    语义检索对条号天然不擅长：它按语义相似度排序，而「第 402 条」是一个精确标识。
    建库时我们特意写入了 law / article_no 两个字段，之前只用于去重和显示，
    这里终于用在了检索本身上。

    只在「同时识别出法名与条号」时才触发，因此不会影响普通口语提问。
    """
    if not question or store is None:
        return []

    numbers = extract_article_numbers(question)[:max_articles]
    if not numbers:
        return []
    laws = resolve_laws(question, law_aliases or {})
    if not laws:
        return []

    try:
        result = store.get(
            where={"$and": [{"law": {"$in": laws}}, {"article_no": {"$in": numbers}}]},
            include=["documents", "metadatas"],
        )
    except Exception as exc:                       # noqa: BLE001 - 精确命中失败不该影响主链路
        logger.warning("精确检索失败，退回纯语义检索: %s", exc)
        return []

    docs = [Document(page_content=text, metadata=meta or {})
            for text, meta in zip(result.get("documents") or [], result.get("metadatas") or [],
                                  strict=False)]
    if docs:
        logger.info("精确命中 %d 条：%s", len(docs),
                    "、".join("《%s》%s" % (d.metadata.get("law", "?"), d.metadata.get("article", ""))
                              for d in docs))
    return docs


def _retrieve_ranked(question: str) -> tuple[list[tuple[float, Document]], list[Document]]:
    """召回 → 融合 → 精确命中置顶 → 重排。

    返回 (按重排分降序的候选, 精确命中列表)。不做阈值过滤，交给调用方决定。
    """
    started = time.perf_counter()
    engine = get_search_engine()
    rewritten = rewrite_question(question, engine.llm)
    after_rewrite = time.perf_counter()

    # 原句和改写句各召回一次：原句保口语线索，改写句保法律术语线索，谁也替代不了谁
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        future_original = executor.submit(engine.ensemble.invoke, question)
        future_rewritten = executor.submit(engine.ensemble.invoke, rewritten)
        docs_original = future_original.result()
        docs_rewritten = future_rewritten.result()

    # 融合逻辑在 src/fusion.py（纯算法、零重依赖，可在 CI 里单测）
    fused = rrf_fuse([docs_original, docs_rewritten])

    # 精确命中必须置顶：它们不参与名次竞争，否则可能被 RERANK_MAX_CANDIDATES 截掉
    exact = find_exact_articles(question, engine.store, engine.law_aliases)
    if exact:
        exact_keys = {doc_key(doc) for doc in exact}
        fused = exact + [doc for doc in fused if doc_key(doc) not in exact_keys]

    after_recall = time.perf_counter()
    candidates = fused[:RERANK_MAX_CANDIDATES]
    logger.info("召回：原句 %d 条 + 改写句 %d 条 → RRF 融合 %d 条（精确命中 %d 条）→ 取前 %d 条送重排",
                len(docs_original), len(docs_rewritten), len(fused), len(exact), len(candidates))
    if not candidates:
        return [], exact

    reranker = get_reranker()
    # 打分查询的选择见文件头 RERANK_QUERY 的说明
    query_variants = {"rewritten": [rewritten], "original": [question], "both": [rewritten, question]}
    queries = query_variants.get(RERANK_QUERY, [rewritten])
    pairs = [[query, doc.page_content] for query in queries for doc in candidates]
    scores = reranker.compute_score(pairs, normalize=True)
    if not isinstance(scores, list):        # 只有 1 条候选时 FlagEmbedding 返回标量而不是列表
        scores = [scores]

    # 多种查询时按文档取平均：compute_score 返回的顺序是「先第一查询的全部候选，再第二查询的」
    if len(queries) > 1 and len(scores) == len(candidates) * len(queries):
        scores = [sum(scores[index + offset * len(candidates)] for offset in range(len(queries)))
                  / len(queries) for index in range(len(candidates))]

    # 长度不一致说明 FlagEmbedding 的行为和预期不符（历史上它只有 1 条输入时会返回标量），
    # 与其静默截断，不如留下一条可查的告警。
    if len(scores) != len(candidates):
        logger.warning("重排分数与候选数不一致：%d vs %d", len(scores), len(candidates))
    ranked = sorted(zip(scores, candidates, strict=False), key=lambda item: item[0], reverse=True)
    for rank, (score, doc) in enumerate(ranked[:5], 1):
        meta = doc.metadata or {}
        logger.debug("  重排 #%d 得分=%.4f 《%s》%s", rank, score,
                     meta.get("law", "?"), meta.get("article", ""))

    after_rerank = time.perf_counter()
    # 分段计时：重排是整条链路里最贵的一步（CPU 上逐条精读），
    # 单独量出来才知道该优化哪里、优化完有没有用。
    logger.info("检索完成：候选 %d → 重排 %.2fs（改写 %.2fs / 召回 %.2fs）",
                len(candidates), after_rerank - after_recall,
                after_rewrite - started, after_recall - after_rewrite)
    return ranked, exact


def rank_candidates(question: str) -> list[tuple[float, Document]]:
    """带分数的候选（未做阈值过滤）。供阈值校准复用同一次重排结果。"""
    return _retrieve_ranked(question)[0]


def retrieve_documents(question: str, top_k: int = TOP_K) -> list[Document]:
    """检索主流程：召回 → 重排 → 阈值过滤 → 精确命中置顶。"""
    ranked, exact = _retrieve_ranked(question)

    # 精确命中不受阈值约束：它是「用户点名要的那一条」，
    # 重排模型给低分（比如条文很短、字面不相似）也不该丢掉。
    exact_keys = {doc_key(doc) for doc in exact}
    kept = [doc for score, doc in ranked if score >= SCORE_THRESHOLD or doc_key(doc) in exact_keys]

    if exact_keys:
        head = [doc for doc in exact if any(doc_key(doc) == doc_key(x) for x in kept)]
        head_keys = {doc_key(doc) for doc in head}
        kept = head + [doc for doc in kept if doc_key(doc) not in head_keys]

    logger.info("阈值 %.2f 过滤后保留 %d 条，返回前 %d 条", SCORE_THRESHOLD, len(kept), min(len(kept), top_k))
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
