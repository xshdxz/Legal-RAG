"""Agent 装配：ReAct 循环 + 会话记忆 + 提示词安全护栏。

三个要点：
  1. 强制检索：法律问题必须先调用 super_legal_search，不允许模型凭参数记忆作答，
     这是「不编造法条」的第一道闸门。
  2. 引用由检索层提供：【法条片段】的标题里已经带了准确的《法名》+ 条号 + 章节，
     提示词要求模型直接采用，禁止引用片段以外的条号。
     让模型「抄」而不是「生成」引用信息，是抑制引用幻觉最有效的手段。
  3. 记忆后端可降级：Redis 不可用时退回进程内记忆并明确告警，
     而不是让整个应用起不来（原实现 Redis 一挂，Streamlit 直接白屏）。
"""
from __future__ import annotations

import os

from langchain.agents import create_agent

from src.config import get_llm
from src.logging_utils import get_logger
from src.prompts import AGENT_PROMPT
from src.tools import super_legal_search

logger = get_logger(__name__)

# 显式重导出 AGENT_PROMPT，保持既有 from src.agent import AGENT_PROMPT 用法兼容
__all__ = ["AGENT_PROMPT", "MEMORY_TTL_MINUTES", "get_agent"]

# 会话记忆在 Redis 中的保留时长，避免 checkpoints 无限增长
MEMORY_TTL_MINUTES = int(os.getenv("MEMORY_TTL_MINUTES", str(7 * 24 * 60)))


def _build_checkpointer():
    """优先使用 Redis 持久化记忆；连不上则降级为进程内记忆。"""
    # 连接参数统一由 src.memory 提供：之前端口写死在这里，
    # 界面与记忆各连各的，改了 host 忘了端口就会出现两边读数不一致。
    from src.memory import redis_connection_args, redis_url

    url = redis_url()
    try:
        from langgraph.checkpoint.redis import RedisSaver

        saver = RedisSaver(
            url,
            # 连接超时/不重试：否则 Redis 连不上时要 4 秒才降级，界面卡在启动
            connection_args=redis_connection_args(),
            # 给检查点设置过期时间：否则每轮对话都往 Redis 里堆，永不清理
            ttl={"default_ttl": MEMORY_TTL_MINUTES, "refresh_on_read": True},
        )
        saver.setup()          # 建立 LangGraph 需要的 Redis 索引
        logger.info("记忆后端：Redis %s（会话保留 %d 分钟）", url, MEMORY_TTL_MINUTES)
        return saver, "redis"
    except Exception as exc:                       # noqa: BLE001 - 记忆不可用不该让应用起不来
        from langgraph.checkpoint.memory import InMemorySaver

        # 事件留痕：这行是**运维的唯一线索**（必须能按关键字告警）。
        # 之前的措辞是「Redis 不可用（…），已降级为进程内记忆：重启后历史记录会丢失。」，
        # 现在补上 url 与「降级事件」标记，便于日志系统做关键字告警与定位是哪台 Redis。
        logger.warning(
            "降级事件：Redis 不可用（%s: %s），记忆后端降级为进程内（InMemorySaver）。"
            "影响：重启后历史记录会丢失；侧边栏会话列表与「删除会话」不可用；"
            "语义缓存不受影响（它是独立的本地 Chroma 库），因此可能出现"
            "「缓存命中有答案、但会话历史为空」的不一致现象。",
            url, exc)
        return InMemorySaver(), "memory"


def get_agent():
    """构建 ReAct Agent。返回的 agent 可直接 invoke / stream / update_state。"""
    llm = get_llm()
    memory, backend = _build_checkpointer()
    agent = create_agent(
        llm,
        [super_legal_search],
        system_prompt=AGENT_PROMPT,
        checkpointer=memory,
    )
    agent.memory_backend = backend                  # 供 UI 显示当前记忆后端
    return agent
