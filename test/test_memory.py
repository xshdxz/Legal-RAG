"""验证「历史压缩」是否真的生效。

这个测试为什么必须存在：
原实现在 update_state 里传一列新消息，看起来像替换，但 LangGraph 的 messages 通道
用的是 add_messages reducer —— 传进去的值会「经过 reducer」而不是覆盖 state，
结果是新消息被追加到旧历史后面，旧消息一条没少，压缩完全没生效，
而代码依然打印「压缩完成」。

所以断言必须落在「压缩后的消息条数」上，而不是看日志。
顺带验证两件事：
  1. 摘要 SystemMessage 出现在最前面（而不是被追加到末尾）；
  2. 保留的尾部从 HumanMessage 开始（否则会出现「孤儿 ToolMessage」，让模型接口报错）。

用法：python test/test_memory.py
"""
from __future__ import annotations

import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import redis                                                            # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage   # noqa: E402

from src.agent import get_agent                                         # noqa: E402
from src.memory import KEEP_RECENT_MESSAGES, compress_history           # noqa: E402


def cleanup(thread_id: str) -> None:
    try:
        client = redis.Redis(host=os.environ.get("REDIS_HOST", "localhost"),
                             port=6379, db=0, decode_responses=True)
        keys = list(client.scan_iter(match="*" + thread_id + "*"))
        if keys:
            client.delete(*keys)
        print("已清理测试会话 %s（%d 个键）" % (thread_id, len(keys)))
    except Exception as exc:                                            # noqa: BLE001
        print("清理测试会话失败（可忽略）: %s" % exc)


def main() -> int:
    agent = get_agent()
    thread_id = "memory_test_" + uuid.uuid4().hex[:6]
    config = {"configurable": {"thread_id": thread_id}}

    # 1) 造 4 轮问答（8 条消息），足以触发压缩
    seeded = []
    for index in range(1, 5):
        seeded.append(HumanMessage("问题%d：公司不给我缴社保，我该怎么办？" % index))
        seeded.append(AIMessage("回答%d：可依据社会保险法第八十三条申请行政复议或提起诉讼。" % index))
    agent.update_state(config, {"messages": seeded})

    before = list(agent.get_state(config).values["messages"])
    print("压缩前消息数: %d（期望 8）" % len(before))

    # 2) 执行压缩
    changed = compress_history(agent, config, before)
    after = list(agent.get_state(config).values["messages"])
    print("压缩后消息数: %d" % len(after))

    expected = 1 + KEEP_RECENT_MESSAGES
    failures = []
    if not changed:
        failures.append("compress_history 返回 False，说明它认为不需要压缩")
    if len(after) != expected:
        failures.append("压缩后应为 %d 条（1 条摘要 + %d 条尾部），实际 %d 条 —— 说明仍然是追加而不是替换"
                        % (expected, KEEP_RECENT_MESSAGES, len(after)))
    if after and not isinstance(after[0], SystemMessage):
        failures.append("第 1 条应为摘要 SystemMessage，实际是 %s" % type(after[0]).__name__)
    if after and isinstance(after[0], SystemMessage) and "历史对话摘要" not in str(after[0].content):
        failures.append("第 1 条 SystemMessage 里没有摘要内容")
    if any("问题1" in str(m.content) for m in after):
        failures.append("最早的「问题1」仍在历史里，说明旧消息没有被删除")
    if len(after) > 1 and not isinstance(after[1], HumanMessage):
        failures.append("保留的尾部应从 HumanMessage 开始（避免孤儿 ToolMessage），实际是 %s"
                        % type(after[1]).__name__)

    print()
    if failures:
        print("[失败] 记忆压缩仍然有问题：")
        for item in failures:
            print("  - " + item)
        cleanup(thread_id)
        return 1

    print("[通过] 记忆压缩真实生效：%d 条 -> 摘要 + %d 条，摘要位于开头，尾部从用户提问开始。"
          % (len(before), KEEP_RECENT_MESSAGES))
    print("       摘要内容: " + str(after[0].content)[:120])
    cleanup(thread_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
