"""语义缓存：命中相似问题时直接复用历史答案，省掉一次「改写 + 检索 + 重排 + 生成」。

原实现有三个真实缺陷，这里逐个处理：
  1. 缓存键只有问题本身，不含上下文。
     「那我能拿多少赔偿」这种追问依赖前文，一旦命中别的会话留下的缓存，
     就会返回一个与当前上下文完全无关的答案。
     → 缓存只对「会话第一轮」的独立提问生效（由 app.py 判断首轮），
       多轮追问一律走完整链路。
  2. 没有过期、没有版本、没有去重、没有上限，只增不减；
     改了 Prompt / 阈值 / 模型之后，旧答案依然会被返回，非常容易误导调参。
     → 元数据里记录 created_at 与 cache_version；写之前先查近重复做覆盖；
       超过上限按时间淘汰最旧的。
  3. 模块导入时就加载 embedding 模型并连接向量库。
     → 改成惰性初始化（和 retriever.py 同样的理由）。
"""
from __future__ import annotations

import os
import time
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import PROJECT_ROOT, get_embeddings
from src.logging_utils import get_logger

logger = get_logger(__name__)

CACHE_COLLECTION = "semantic_cache"
CACHE_VERSION = os.getenv("CACHE_VERSION", "v2")   # 改了 Prompt / 检索参数就把它改掉，整库失效
SIMILARITY_THRESHOLD = 0.88                        # 判定「同一个问题」的相似度门槛
DEDUP_THRESHOLD = 0.96                             # 判重门槛：超过就认为重复，覆盖而不是新增
TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", str(30 * 24 * 3600)))   # 默认 30 天
MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "2000"))


@lru_cache(maxsize=1)
def get_cache_store() -> Chroma:
    """惰性加载缓存库：import 本模块不再顺带把 embedding 模型拉起来。"""
    path = os.path.join(PROJECT_ROOT, "chroma_cache")
    logger.info("加载语义缓存库: %s", path)
    return Chroma(
        collection_name=CACHE_COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=path,
    )


def _is_fresh(meta: dict) -> bool:
    """版本一致且未过期才算有效缓存。"""
    if (meta or {}).get("cache_version") != CACHE_VERSION:
        return False
    created_at = float((meta or {}).get("created_at", 0) or 0)
    if created_at <= 0:
        return False
    return (time.time() - created_at) < TTL_SECONDS


def get_cached_response(query: str, threshold: float = SIMILARITY_THRESHOLD) -> str | None:
    """查缓存。命中且未过期才返回答案，否则返回 None（调用方继续走完整链路）。"""
    try:
        store = get_cache_store()
        results = store.similarity_search_with_relevance_scores(query, k=1)
        if not results:
            return None
        doc, score = results[0]
        meta = doc.metadata or {}
        logger.debug("缓存最高相似度 %.4f（阈值 %.2f，版本 %s）", score, threshold, meta.get("cache_version"))
        if score < threshold:
            return None
        if not _is_fresh(meta):
            logger.info("缓存命中但已失效（版本不符或过期），忽略")
            return None
        logger.info("缓存命中，相似度 %.4f", score)
        return meta.get("response")
    except Exception as exc:                       # noqa: BLE001 - 缓存故障不该影响主流程
        logger.warning("读取缓存失败: %s", exc)
        return None


def update_cache(query: str, response: str) -> None:
    """写入缓存：先做近重复覆盖，再按上限淘汰最旧记录。"""
    if not response or not response.strip():
        return
    try:
        store = get_cache_store()
        payload = {
            "response": response,
            "created_at": time.time(),
            "cache_version": CACHE_VERSION,
        }

        # 1) 近重复覆盖：同一个问题的不同措辞只保留最新答案，避免缓存里堆一堆近似条目
        duplicates = store.similarity_search_with_relevance_scores(query, k=1)
        if duplicates and duplicates[0][1] >= DEDUP_THRESHOLD and duplicates[0][0].id:
            store.delete(ids=[duplicates[0][0].id])

        store.add_documents([Document(page_content=query, metadata=payload)])
        logger.info("已写入语义缓存")

        _prune(store)
    except Exception as exc:                       # noqa: BLE001
        logger.warning("写入缓存失败: %s", exc)


def _prune(store: Chroma) -> None:
    """超过 MAX_ENTRIES 时，按写入时间删掉最旧的那些。"""
    data = store.get(include=["metadatas"])
    ids = data.get("ids") or []
    if len(ids) <= MAX_ENTRIES:
        return
    metas = data.get("metadatas") or []
    ordered = sorted(zip(ids, metas, strict=False),
                    key=lambda item: float((item[1] or {}).get("created_at", 0) or 0))
    stale_ids = [doc_id for doc_id, _ in ordered[:len(ids) - MAX_ENTRIES]]
    if stale_ids:
        store.delete(ids=stale_ids)
        logger.info("缓存超限，已淘汰 %d 条最旧记录", len(stale_ids))


def clear_cache() -> int:
    """清空缓存。改了 Prompt / 阈值 / 模型之后建议执行一次。"""
    store = get_cache_store()
    data = store.get()
    ids = data.get("ids") or []
    if ids:
        store.delete(ids=ids)
    logger.info("已清空语义缓存（%d 条）", len(ids))
    return len(ids)


def cache_stats() -> dict:
    """缓存概况，便于在 UI 或脚本里观察。"""
    store = get_cache_store()
    data = store.get(include=["metadatas"])
    metas = data.get("metadatas") or []
    fresh = sum(1 for m in metas if _is_fresh(m or {}))
    return {
        "total": len(metas),
        "fresh": fresh,
        "stale": len(metas) - fresh,
        "version": CACHE_VERSION,
        "ttl_seconds": TTL_SECONDS,
        "max_entries": MAX_ENTRIES,
    }
