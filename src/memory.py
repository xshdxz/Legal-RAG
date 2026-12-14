"""会话记忆管理：Redis 连接参数、会话清理，以及把久远的历史压缩成摘要。

为什么单独成一个模块：这些逻辑原本写在 app.py 里，而 app.py 一 import 就会执行
整个 Streamlit 页面脚本，导致压缩逻辑既没法单测、也没法在脚本里复用。
抽出来之后 tests/integration/test_memory.py 可以直接验证「压缩到底有没有真的生效」。
"""
from __future__ import annotations

import os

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


DEFAULT_REDIS_PORT = 6379


def redis_settings() -> tuple[str, int, int]:
    """Redis 连接参数（host / port / db），全部可配。

    为什么集中在这里：原来只有 `REDIS_HOST` 可配，端口写死 6379，
    而且连接参数在 agent.py、app.py 和四个测试脚本里各写了一遍 ——
    想把 Redis 换到别的端口就得改六处，漏一处就出现「界面连得上、记忆连不上」
    这种最难查的不一致（检查点写在一个库、界面读另一个库）。
    """
    return (os.environ.get("REDIS_HOST", "localhost"),
            int(os.environ.get("REDIS_PORT", DEFAULT_REDIS_PORT)),
            int(os.environ.get("REDIS_DB", "0")))


def redis_url() -> str:
    """LangGraph 检查点用的 Redis URL。"""
    host, port, db = redis_settings()
    return "redis://%s:%d/%d" % (host, port, db)


def redis_connection_args() -> dict:
    """Redis 连接的健壮性参数（超时 + 不重试）。

    为什么必须显式设置：redis-py 默认**不设任何超时**，失败还会在内部反复重试。
    实测（本机，连一个没人监听的端口）：裸 ping 要 **49.3 秒**才报错。
    后果不是「慢一点」，而是 Redis 一挂，界面侧边栏那次 scan_iter
    会把整个 Streamlit 页面冻住近一分钟，用户以为程序死了。
    加上「连接超时 1s + 单命令超时 5s + 不重试」之后，同样的失败 1.0 秒返回，
    而正常读写毫无影响（实测 ping 8ms、set/get 1ms、scan_iter 正常）。

    顺带说明取值：本机对「连接被拒」的 loopback 连接有约 2 秒的额外延迟
    （裸 socket 也复现），所以超时不能设得太小，1 秒足够区分
    「端口没开」与「网络慢」。
    """
    from redis.backoff import NoBackoff
    from redis.retry import Retry

    return {
        "socket_connect_timeout": float(os.environ.get("REDIS_CONNECT_TIMEOUT", "1.0")),
        "socket_timeout": float(os.environ.get("REDIS_SOCKET_TIMEOUT", "5.0")),
        # 关键：redis-py 默认会重试，把 0.5s 的连接超时放大成 47s
        "retry": Retry(NoBackoff(), 0),
    }


def make_redis_client():
    """建一个 Redis 客户端（decode_responses=True，与界面/脚本的读法一致）。"""
    import redis

    host, port, db = redis_settings()
    return redis.Redis(host=host, port=port, db=db, decode_responses=True,
                       **redis_connection_args())


def delete_keys_matching(redis_client, pattern: str) -> int:
    """按 glob 删除 Redis 键，返回删除数量。

    用 scan_iter 而不是 keys：keys 会一次性阻塞 Redis。
    「键名长什么样」这个约定集中在这里，而不是散落在界面与各个测试脚本里 ——
    抄成多份之后，改一份漏一份就会出现「看着删了、其实没删」。
    """
    keys = list(redis_client.scan_iter(match=pattern))
    if keys:
        redis_client.delete(*keys)
    return len(keys)


def delete_thread_checkpoints(redis_client, thread_id: str) -> int:
    """删除某个会话的全部检查点，返回删除的键数。

    为什么放在这里而不是 app.py：app.py 一 import 就执行整个 Streamlit 页面脚本，
    测试没法复用它；于是 test_memory.py 自己抄了一份清理逻辑，
    界面上的「删除会话」按钮是第三份，eval_runner.py 是第四份，
    而 test_run.py / test_app_smoke.py 干脆没有清理 ——
    跑一次就在用户真实的侧边栏里留下一条测试会话。
    """
    return delete_keys_matching(redis_client, "*" + thread_id + "*")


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

    # 注意：AGENT_PROMPT 不需要写进 state。create_agent(system_prompt=...) 会在每次调用
    # 模型时自动把它拼在最前面，存进 state 只会让系统提示词出现两遍。
    agent.update_state(config, {"messages": [
        RemoveMessage(id=REMOVE_ALL_MESSAGES),
        SystemMessage(content="【历史对话摘要】" + str(summary)),
        *tail,
    ]})
    logger.info("历史压缩完成：%d 条 -> 摘要 + %d 条", len(messages), len(tail))
    return True
