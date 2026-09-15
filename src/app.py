import hmac
import os
import sys
import uuid

import redis
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import AIMessage, HumanMessage

from src.agent import get_agent
from src.logging_utils import get_logger
from src.memory import compress_history
from src.security import mask_pii_report
from src.semantic_cache import get_cached_response, update_cache

logger = get_logger(__name__)

# ================= 1. 页面全局配置与 CSS 深度美化 =================
st.set_page_config(page_title="AI 法律顾问", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
        <style>
        /* 1. 不要完全隐藏 header，而是让它透明 */
        header { background: transparent !important; }

        /* 2. 美化侧边栏 */
        [data-testid="stSidebar"] {
            background-color: #f9f9f9;
            border-right: 1px solid #ebebeb;
            padding-top: 10px;
        }

        /* 3. 主内容区居中并留出空间 */
        .block-container {
            max-width: 850px;
            padding-top: 3rem;
            padding-bottom: 100px;
            margin-left: auto !important;
            margin-right: auto !important;
        }

        /* 欢迎屏 - 仿 DeepSeek 居中 */
        .welcome-container {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            height: 50vh;
            text-align: center;
        }
        .welcome-title {
            font-size: 28px;
            font-weight: 600;
            color: #1a1a1a;
            margin-top: 20px;
            margin-bottom: 10px;
        }
        .welcome-subtitle {
            font-size: 14px;
            color: #8c8c8c;
        }
        .deepseek-logo {
            font-size: 40px;
            color: #4a6cf7;
        }

        /* 输入区域 */
        [data-testid="stChatInput"] {
            border-radius: 12px;
            border: 1px solid #e0e0e0;
            box-shadow: 0 2px 6px rgba(0,0,0,0.05);
            padding: 8px 15px;
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: #4a6cf7;
            box-shadow: 0 2px 10px rgba(74,108,247,0.15);
        }

        /* 自定义 checkbox 为胶囊样式，模拟 DeepSeek 的深度思考/智能搜索 */
        .pill-checkbox {
            display: inline-block;
            padding: 6px 16px;
            border-radius: 20px;
            border: 1px solid #e0e0e0;
            background-color: #ffffff;
            color: #333333;
            font-size: 14px;
            cursor: pointer;
            transition: all 0.2s;
            margin-right: 10px;
        }
        .pill-checkbox:hover {
            border-color: #4a6cf7;
            color: #4a6cf7;
        }
        .pill-checkbox.active {
            background-color: #eef2ff;
            border-color: #4a6cf7;
            color: #4a6cf7;
        }

        /* 隐藏默认滚动条 */
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-thumb { background-color: #d1d1d1; border-radius: 2px; }
    </style>
""", unsafe_allow_html=True)


# ================= 2. 核心资源初始化 =================
@st.cache_resource
def load_agent():
    return get_agent()


@st.cache_resource
def get_redis_client():
    redis_host = os.environ.get("REDIS_HOST", "localhost")
    return redis.Redis(host=redis_host, port=6379, db=0, decode_responses=True)


agent = load_agent()
redis_client = get_redis_client()

def delete_thread(redis_client, thread_id: str) -> None:
    """删除某个会话在 Redis 里的全部检查点。

    原实现只能「新建会话」，没有任何删除入口，checkpoint 只增不减；
    配合 agent.py 里的 TTL 之后，这里再补上手动清理能力。
    """
    try:
        keys = list(redis_client.scan_iter(match="*" + thread_id + "*"))
        if keys:
            redis_client.delete(*keys)
        logger.info("已删除会话 %s（%d 个键）", thread_id, len(keys))
    except Exception as exc:                       # noqa: BLE001
        st.error(f"删除会话失败: {exc}")


def require_password() -> bool:
    """可选的访问口令。

    为什么需要：应用一旦监听 0.0.0.0，任何能访问到这个端口的人都能直接用，
    而它背后是按量付费的 DeepSeek API —— 等于把自己的 API 额度公开出去。
    设置了环境变量 APP_PASSWORD 就启用口令；不设置则直接放行（本机自用）。
    校验必须放在渲染侧边栏之前，否则会话列表会先泄漏出去。
    """
    expected = os.getenv("APP_PASSWORD", "").strip()
    if not expected or st.session_state.get("authenticated"):
        return True

    st.markdown("<h2 style='text-align:center;'>⚖️ AI 法律顾问</h2>", unsafe_allow_html=True)
    st.caption("该服务已启用访问口令，请输入后再使用。")
    password = st.text_input("访问口令", type="password", key="password_input")
    if st.button("进入", use_container_width=True):
        # compare_digest 做常数时间比较，避免用响应时间逐位试探口令
        if hmac.compare_digest(password or "", expected):
            st.session_state.authenticated = True
            st.session_state.login_failures = 0
            st.rerun()
        st.session_state.login_failures = st.session_state.get("login_failures", 0) + 1
        if st.session_state.login_failures >= 5:
            st.error("口令错误次数过多，请刷新页面后重试。")
        else:
            st.error("口令错误。")
    return False


if not require_password():
    st.stop()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []

# ================= 3. 左侧边栏 =================
with st.sidebar:
    # 3.1 顶部 Logo 和 新建对话按钮
    st.markdown("<h2 style='text-align: center; font-size: 20px;'>⚖️ 法律顾问</h2>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("➕ 开启新对话", use_container_width=True):
        st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")

    # 3.2 历史记录列表
    st.markdown("<div class='history-title'>📜 历史记录</div>", unsafe_allow_html=True)
    if getattr(agent, "memory_backend", "redis") != "redis":
        st.warning("Redis 未连接，当前使用进程内记忆：重启应用后历史会丢失。")

    thread_ids = []
    try:
        # 用 scan_iter 而不是 keys：keys 会阻塞 Redis；而且原实现把这次查询放在了
        # try 之外，Redis 一挂就直接抛未捕获异常，整个页面崩掉。
        for key in redis_client.scan_iter(match="checkpoint:*"):
            parts = key.split(":")
            if len(parts) > 1:
                thread_ids.append(parts[1])
        thread_ids = sorted(set(thread_ids))
    except Exception as e:
        st.error(f"⚠️ Redis 未连接，历史记录不可用: {e}")

    if not thread_ids:
        st.caption("暂无历史记录")
    else:
        for tid in thread_ids[:10]:
            col_open, col_del = st.columns([5, 1])
            with col_open:
                if st.button("💬 会话 " + tid[-4:], key="open_" + tid, use_container_width=True):
                    with st.spinner("加载中..."):
                        st.session_state.thread_id = tid
                        try:
                            state = agent.get_state({"configurable": {"thread_id": tid}})
                            all_msgs = state.values.get("messages", [])
                            recent_msgs = all_msgs[-20:] if len(all_msgs) > 20 else all_msgs
                            st.session_state.messages = [
                                {"role": "user" if m.type == "human" else "assistant", "content": m.content}
                                for m in recent_msgs if m.type in ("human", "ai") and m.content
                            ]
                        except Exception as e:
                            st.error(f"读取历史失败: {e}")
                    st.rerun()
            with col_del:
                if st.button("🗑️", key="del_" + tid, help="删除这段会话记忆"):
                    delete_thread(redis_client, tid)
                    if st.session_state.thread_id == tid:
                        st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"
                        st.session_state.messages = []
                    st.rerun()

    st.markdown("---")
    backend = "Redis" if getattr(agent, "memory_backend", "redis") == "redis" else "进程内"
    st.markdown(
        "<div style='position: fixed; bottom: 20px; font-size: 12px; color: #999;'>"
        "🤖 deepseek-chat ｜ 记忆后端: " + backend + "</div>",
        unsafe_allow_html=True)

# ================= 4. 主聊天区域 =================
# 4.1 欢迎屏
if not st.session_state.messages:
    st.markdown("""
        <div class='welcome-container'>
            <div class='deepseek-logo'>⚖️</div>
            <div class='welcome-title'>你好，让我们开始聊天吧</div>
            <div class='welcome-subtitle'>我是您的专属 AI 法律顾问，基于全量法律知识库为您提供专业解答。</div>
        </div>
    """, unsafe_allow_html=True)

# 4.2 渲染历史对话
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# 4.3 流式输出（记忆压缩逻辑已抽到 src/memory.py，便于脱离 Streamlit 单独测试）
def stream_agent_response(prompt: str, config: dict):
    state = agent.get_state(config)
    messages = list(state.values.get("messages", [])) if state else []

    # 只有「会话第一轮」才查缓存：追问（例如「那我能拿多少赔偿」）的答案依赖上下文，
    # 一旦被跨会话复用就是错的。这个判断必须放在调用方，而不是藏在缓存模块里。
    if not messages:
        cached_answer = get_cached_response(prompt)
        if cached_answer:
            # 缓存命中也要写回会话记忆：否则界面上有这轮对话、Redis 里却没有，
            # 切走再切回来就「丢消息」，下一轮追问也会缺上下文。
            try:
                agent.update_state(config, {"messages": [HumanMessage(prompt), AIMessage(cached_answer)]})
            except Exception as exc:               # noqa: BLE001
                logger.warning("缓存命中写回记忆失败: %s", exc)
            yield from cached_answer
            return

    compress_history(agent, config, messages)

    full_answer = ""
    # 按「消息 id」分段累计：ReAct 每一步都会出一条 AIMessage，
    # 模型在调用工具前常常先吐一句过渡语（例如 I'll search the law first.）。
    # 界面上流式显示这些过渡语没问题，但**缓存不能存它** ——
    # 否则下次命中缓存时，用户会看到一句莫名其妙的前言接在答案前面。
    # 所以要缓存的是「最后一个 agent 步骤」的输出，也就是真正的回答。
    step_text: dict = {}
    for msg, metadata in agent.stream(
            {"messages": [("user", prompt)]}, config=config, stream_mode="messages"
    ):
        if metadata.get("langgraph_node") == "agent" and msg.content:
            full_answer += msg.content
            step_text[msg.id] = step_text.get(msg.id, "") + msg.content
            yield msg.content

    final_answer = list(step_text.values())[-1] if step_text else full_answer
    if final_answer:
        update_cache(prompt, final_answer)


# ================= 5. 底部输入区域 =================
# 5.1 模拟 DeepSeek 的胶囊按钮（⚠️ 注意：这里是用 columns 模拟，并非真正在输入框内）
st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
col1, col2 = st.columns([1, 1])
with col1:
    # UI 占位控件：此前是可点的复选框但没有任何逻辑，容易让人误以为真的生效
    st.checkbox("🔮 深度思考", value=False, disabled=True, help="暂未接入（UI 占位）")
with col2:
    st.checkbox("🌐 智能搜索", value=False, disabled=True, help="暂未接入（UI 占位）")

# 5.2 输入框
if prompt := st.chat_input("给 AI 法律顾问发送消息"):
    # 先脱敏，再落任何状态：送进模型的和存进会话状态的必须是同一份文本。
    # 原来存的是原文，等于把未脱敏的内容留在了界面状态里 ——
    # 将来一旦做「导出会话记录」或「上报 bad case」，泄露的就是原文。
    safe_prompt, pii_hits = mask_pii_report(prompt)
    st.session_state.messages.append({"role": "user", "content": safe_prompt})
    with st.chat_message("user"):
        st.markdown(safe_prompt)

    if pii_hits:
        st.info("🛡️ 检测到" + "、".join(pii_hits) + "，已自动脱敏后送入模型。")

    with st.chat_message("assistant"):
        with st.spinner("正在查阅法条，思考中..."):
            config = {
                "configurable": {"thread_id": st.session_state.thread_id},
                "recursion_limit": 8
            }
            try:
                answer = st.write_stream(stream_agent_response(safe_prompt, config))
            except Exception as exc:               # noqa: BLE001 - 原实现会让异常直接冒成红色报错页
                logger.exception("生成回答失败")
                st.error(
                    "抱歉，生成回答时出错：" + str(exc) +
                    "\n\n请重试；若持续失败，请检查 .env 中的 DEEPSEEK_API_KEY 与网络连接。"
                )
                answer = None

    if answer:
        # 输出侧再兜一道：模型有可能把用户输入里的敏感信息复述回来。
        # 注意回答是流式直接显示的，这里只能保证「落进会话状态」的那份是脱敏的；
        # 一旦真的命中，说明模型复述了敏感信息，记一条 warning 以便发现。
        safe_answer, answer_hits = mask_pii_report(answer)
        if answer_hits:
            logger.warning("模型输出中检测到 %s，已从会话记录中脱敏", "、".join(answer_hits))
        st.session_state.messages.append({"role": "assistant", "content": safe_answer})
