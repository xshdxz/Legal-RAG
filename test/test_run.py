"""Agent 端到端冒烟测试：打印 ReAct 的节点流转、工具调用与最终回答。

用法：
    python test/test_run.py                        # 默认问题
    python test/test_run.py "试用期被辞退有赔偿吗？"
"""
from __future__ import annotations

import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import ToolMessage     # noqa: E402

from src.agent import get_agent                    # noqa: E402

DEFAULT_QUESTION = "公司不给我交社保，我能告他吗？"


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION
    agent = get_agent()
    # 每次都用全新的 thread_id，避免被上次的记忆干扰
    config = {"configurable": {"thread_id": "smoke_" + uuid.uuid4().hex[:8]}, "recursion_limit": 8}

    print("=== 开始运行 Agent ===")
    print("问题: " + question)

    for event in agent.stream({"messages": [("user", question)]}, config=config, stream_mode="updates"):
        for node_name, state in event.items():
            print("\n--- 节点: %s ---" % node_name)
            for message in state.get("messages", []):
                if isinstance(message, ToolMessage):
                    preview = str(message.content)[:300].replace("\n", " ")
                    print("  🔧 检索返回: " + preview + " ...")
                elif getattr(message, "tool_calls", None):
                    for call in message.tool_calls:
                        print("  🔧 Agent 决定调用工具: %s | 参数: %s" % (call["name"], call["args"]))
                elif getattr(message, "content", ""):
                    print("  💬 Agent 输出: " + str(message.content)[:300] + " ...")


if __name__ == "__main__":
    main()
