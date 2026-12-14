"""Agent 端到端冒烟测试：打印 ReAct 的节点流转、工具调用与最终回答。

用法：
    python tests/integration/test_run.py                        # 默认问题
    python tests/integration/test_run.py "试用期被辞退有赔偿吗？"
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from langchain_core.messages import ToolMessage  # noqa: E402

from src.agent import get_agent  # noqa: E402
from src.memory import delete_thread_checkpoints, make_redis_client  # noqa: E402

DEFAULT_QUESTION = "公司不给我交社保，我能告他吗？"


def cleanup_thread(thread_id: str) -> None:
    """删掉本次冒烟测试创建的会话。

    为什么必须清理：应用的侧边栏列出 Redis 里所有 checkpoint:* 会话，
    而这里每次都新建 thread_id。之前没有清理，跑一次就在用户真实的
    历史列表里多一条测试会话（用户以为是自己的对话）。
    """
    try:
        client = make_redis_client()
        print("\n已清理测试会话 %s（%d 个键）"
              % (thread_id, delete_thread_checkpoints(client, thread_id)))
    except Exception as exc:                                           # noqa: BLE001
        print("\n清理测试会话失败（可忽略）: %s" % exc)


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION
    agent = get_agent()
    # 每次都用全新的 thread_id，避免被上次的记忆干扰
    thread_id = "smoke_" + uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 8}

    print("=== 开始运行 Agent ===")
    print("问题: " + question)

    try:
        for event in agent.stream({"messages": [("user", question)]}, config=config,
                                  stream_mode="updates"):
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
    finally:
        # 即使中途报错也要清理，避免失败路径留下垃圾会话
        cleanup_thread(thread_id)


if __name__ == "__main__":
    main()
