"""会话记忆管理：把久远的历史压缩成摘要，控制上下文长度。

为什么单独成一个模块：这些逻辑原本写在 app.py 里，而 app.py 一 import 就会执行
整个 Streamlit 页面脚本，导致压缩逻辑既没法单测、也没法在脚本里复用。
抽出来之后 test/test_memory.py 可以直接验证「压缩到底有没有真的生效」。
"""
from __future__ import annotations

from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from src.logging_utils import get_logger

logger = get_logger(__name__)

MAX_HISTORY_MESSAGES = 6      # 超过这个条数就触发压缩
KEEP_RECENT_MESSAGES = 4      # 压缩后原样保留的最近消息数

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个对话摘要助手。请把以下法律咨询历史对话总结成 150 字以内的摘要，"
     "保留用户的核心诉求、案件背景和已给出的法律建议。只输出摘要，不要解释。"),
    ("user", "{history}"),
])


def safe_tail(messages: list, keep: int = KEEP_RECENT_MESSAGES) -> list:
    """从最近 keep 条里向前对齐到一条「用户提问」，作为压缩后的起点。

    为什么必须对齐：ReAct 的消息流里 AIMessage(tool_calls) 和紧随其后的 ToolMessage
    是成对的。如果裁剪后第一条正好是 ToolMessage，模型会看到「有工具结果、却没有对应的
    工具调用」，OpenAI 兼容接口会直接报错。从 HumanMessage 开始裁，天然保证回合完整。
    """
    tail = list(messages[-keep:])
    for index, message in enumerate(tail):
        if isinstance(message, HumanMessage):
            return tail[index:]
    return []


def compress_history(agent, config: dict, messages: list,
                     max_messages: int = MAX_HISTORY_MESSAGES,
                     keep_recent: int = KEEP_RECENT_MESSAGES) -> bool:
    """把久远的历史真正「替换」成一条摘要。返回是否执行了压缩。

    这是最容易踩坑的地方：LangGraph 的 messages 通道用的是 add_messages reducer，
    update_state 传入的值会「经过 reducer」而不是直接覆盖 state。
    所以像原来那样传一列新消息进去，结果只是把它们追加到旧历史末尾，旧消息一条不少，
    压缩等于没做、上下文照样无限增长。
    正确做法是带上 RemoveMessage(id=REMOVE_ALL_MESSAGES) 哨兵：
    add_messages 见到它会丢弃该位置之前的全部消息，实现整段替换。
    """
    messages = list(messages or [])
    if len(messages) <= max_messages:
        return False

    tail = safe_tail(messages, keep_recent)
    old_messages = messages[:len(messages) - len(tail)]
    history_text = "\n".join(
        "%s: %s" % (m.type, m.content) for m in old_messages if getattr(m, "content", "")
    )
    # 局部导入：get_llm 要拉 langchain_openai / chromadb 一整套，
    # 而本模块的 safe_tail 是纯逻辑，不该为了它把重依赖挂到模块顶层。
    from src.config import get_llm

    try:
        summary = (SUMMARY_PROMPT | get_llm(temperature=0)).invoke({"history": history_text}).content
    except Exception as exc:                       # noqa: BLE001 - 摘要失败不该影响本轮对话
        logger.warning("历史摘要生成失败，本轮跳过压缩: %s", exc)
        return False

    # 注意：AGENT_PROMPT 不需要写进 state。create_react_agent(prompt=...) 会在每次调用
    # 模型时自动把它拼在最前面，存进 state 只会让系统提示词出现两遍。
    agent.update_state(config, {"messages": [
        RemoveMessage(id=REMOVE_ALL_MESSAGES),
        SystemMessage(content="【历史对话摘要】" + str(summary)),
        *tail,
    ]})
    logger.info("历史压缩完成：%d 条 -> 摘要 + %d 条", len(messages), len(tail))
    return True
