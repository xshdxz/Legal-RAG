"""路径常量（零依赖）。

单独成文件的原因：数据/模型路径是纯 os.path 计算，却被放在了 config.py 里，
而 config.py 顶部 import 了 langchain 全家桶 ——
于是任何想用一下 PROJECT_ROOT 的模块（包括单测）都得先把 langchain 装齐。

分层现在是这样：
    paths.py（零依赖） → text_utils.py（零依赖） → config.py（langchain）
    → db_utils.py（chroma，惰性） → retriever.py（模型，惰性） → agent → app
越靠左依赖越少，越容易测。
"""
from __future__ import annotations

import os

# 项目根目录：所有数据、模型路径都基于它，保证与当前工作目录无关
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LEGAL_DOCS_DIR = os.path.join(PROJECT_ROOT, "legal_docs")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
EMBEDDING_MODEL_DIR = os.path.join(MODELS_DIR, "bge-small-zh-v1.5")
RERANKER_MODEL_DIR = os.path.join(MODELS_DIR, "bge-reranker-base")
VECTOR_DB_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
CACHE_DB_DIR = os.path.join(PROJECT_ROOT, "chroma_cache")
EVAL_DIR = os.path.join(PROJECT_ROOT, "eval")
EVAL_SET_PATH = os.path.join(EVAL_DIR, "eval_set.json")

# 向量库集合名：建库与检索必须一致，所以只在这里定义一次
COLLECTION_NAME = "legal_docs"
