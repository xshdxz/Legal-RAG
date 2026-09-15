"""对外暴露给 Agent 的工具。

注意：工具的描述（docstring）就是模型决定「要不要调用它」的依据，
写清楚使用场景比写实现更重要。
"""
from langchain_core.tools import tool

from src.logging_utils import get_logger
from src.retriever import search_and_rerank

logger = get_logger(__name__)


@tool
def super_legal_search(question: str) -> str:
    """检索中国法律条文。

    当用户询问具体的法律条文、法条规定、某个行为是否违法、能主张什么权利、
    需要什么法律依据时，使用此工具。
    输入应是用户的问题本身（口语化表达也可以，工具内部会自动改写为法律术语）。
    """
    # 只记长度，不把用户问题原文写进日志 —— 日志通常长期留存且没有脱敏，
    # 而评估脚本、测试脚本调用本工具时传的是未脱敏的原文。
    # 需要排查具体检索词时把 LOG_LEVEL 调成 DEBUG。
    logger.info("工具调用：检索（%d 字）", len(question))
    logger.debug("检索内容：%s", question)
    result = search_and_rerank(question)
    logger.debug("检索返回 %d 字", len(result))
    return result
