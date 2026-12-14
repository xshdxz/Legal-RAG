"""记忆裁剪单测：验证保留的尾部总是从「用户提问」开始。

为什么重要：ReAct 的消息流里 AIMessage(tool_calls) 与紧随其后的 ToolMessage 是成对的，
裁剪后如果第一条是孤立的 ToolMessage，模型会看到「有工具结果、却没有对应调用」，
OpenAI 兼容接口会直接报错。
"""
from __future__ import annotations

import pytest

pytest.importorskip("langgraph", reason="记忆模块依赖 langgraph，轻量 CI 环境跳过")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from src.memory import safe_tail  # noqa: E402

TOOL_CALL = AIMessage(content="", tool_calls=[{"name": "super_legal_search", "args": {}, "id": "call_1"}])


def build_messages() -> list:
    return [
        HumanMessage("问题1"),
        AIMessage("回答1"),
        HumanMessage("问题2"),
        TOOL_CALL,
        ToolMessage("工具结果", tool_call_id="call_1"),
        AIMessage("回答2"),
    ]


def test_tail_starts_at_human_message() -> None:
    tail = safe_tail(build_messages(), keep=5)
    assert tail, "窗口内存在 HumanMessage 时不应返回空"
    assert isinstance(tail[0], HumanMessage)
    assert tail[0].content == "问题2"


def test_tail_never_starts_with_orphan_tool_message() -> None:
    """窗口里没有用户提问时，宁可返回空，也不要留下孤立的工具结果。"""
    messages = build_messages()
    tail = safe_tail(messages, keep=3)      # 窗口 = [TOOL_CALL, ToolMessage, AIMessage]
    assert tail == []


def test_tail_keeps_all_when_window_covers_everything() -> None:
    messages = build_messages()[:2]
    assert safe_tail(messages, keep=10) == messages
