"""公共初始化：LLM 客户端、Embedding、Chroma 向量库。

加载顺序很重要：必须先 load_dotenv() 再读环境变量，
否则 .env 里配的 HF_ENDPOINT、API Key 都不会生效（原实现就是反的）。

改动点：
  - 去掉了未使用的 OpenAI / tenacity 导入；
  - 模型名、base_url、目录都提成常量并支持环境变量覆盖；
  - HF_ENDPOINT 改成 setdefault：只在用户没设置时兜底镜像，
    不再无条件覆盖（Docker 里显式配置的镜像/离线模式会被它覆盖掉）；
  - 向量库加载的 print 改成 logger.debug（原来那行 emoji 日志在 GBK 控制台会直接崩）。
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

from src.logging_utils import get_logger

load_dotenv()

logger = get_logger(__name__)

# HuggingFace 镜像兜底：仅在环境里没有显式配置时生效
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 路径常量统一放在零依赖的 src/paths.py，这里重新导出，保持既有调用方不受影响
from src.paths import (  # noqa: E402  (放在 env 设置之后是有意的)
    CACHE_DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL_DIR,
    LEGAL_DOCS_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    RERANKER_MODEL_DIR,
    VECTOR_DB_DIR,
)

# 显式声明这些名字是「有意重新导出」的：它们来自 src.paths，
# 但历史上一直从这里 import（semantic_cache 等模块就依赖 PROJECT_ROOT），
# 所以保留出口。写进 __all__ 既表明意图，也让静态检查不再报「未使用导入」。
__all__ = [
    "PROJECT_ROOT", "LEGAL_DOCS_DIR", "MODELS_DIR", "EMBEDDING_MODEL_DIR",
    "RERANKER_MODEL_DIR", "VECTOR_DB_DIR", "CACHE_DB_DIR", "COLLECTION_NAME",
    "LLM_MODEL", "LLM_BASE_URL", "get_llm", "get_embeddings", "get_vectorstore",
    "get_retriever",
]

LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")


def get_llm(temperature: float = 0.1) -> ChatOpenAI:
    """返回配置好的大模型客户端。temperature 参数化，方便实验调参。"""
    return ChatOpenAI(
        model=LLM_MODEL,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=LLM_BASE_URL,
        temperature=temperature,
        streaming=True,
        timeout=60,
        max_retries=3,
    )


def get_embeddings() -> HuggingFaceEmbeddings:
    """返回本地中文嵌入模型（bge-small-zh-v1.5）。

    本地文件缺失时直接报错并给出修复命令，而不是让 HuggingFace 去联网下载
    （容器里是离线模式，联网下载只会得到一个更难懂的报错）。
    """
    if not os.path.isdir(EMBEDDING_MODEL_DIR):
        raise FileNotFoundError(
            "缺少本地向量模型：" + EMBEDDING_MODEL_DIR + "，请先执行 python download_models.py"
        )
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_DIR,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore() -> Chroma:
    """加载已有的 Chroma 向量库（绝对路径，与 cwd 无关）。"""
    logger.debug("加载向量库: %s", VECTOR_DB_DIR)
    return Chroma(
        persist_directory=VECTOR_DB_DIR,
        embedding_function=get_embeddings(),
        collection_name=COLLECTION_NAME,
    )


def get_retriever(k: int = 5, search_type: str = "similarity"):
    """纯向量检索器（similarity / mmr）。

    注意：主链路用的是 src/retriever.py 里的混合检索 + 重排，
    这个函数目前只被 docs/experiments 下的归档脚本使用。
    """
    vectorstore = get_vectorstore()
    if search_type == "mmr":
        return vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": 20, "lambda_mult": 0.5},
        )
    return vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})
