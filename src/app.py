import hmac
import os
import sys
import uuid

import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agent import get_agent
from src.logging_utils import get_logger
from src.memory import compress_history, delete_thread_checkpoints, make_redis_client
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
    # 连接参数与检查点共用一份（src.memory），避免界面和记忆连到不同的库
    return make_redis_client()


agent = load_agent()
redis_client = get_redis_client()

def delete_thread(redis_client, thread_id: str) -> None:
    """删除某个会话在 Redis 里的全部检查点。

    原实现只能「新建会话」，没有任何删除入口，checkpoint 只增不减；
    配合 agent.py 里的 TTL 之后，这里再补上手动清理能力。

    键扫描/删除的实现在 src/memory.py，界面和测试共用同一份 —— 这里只负责把
    失败反馈到界面上（st.error 是 UI 行为，不该混进可测试的存储逻辑里）。
    """
    try:
        count = delete_thread_checkpoints(redis_client, thread_id)
        logger.info("已删除会话 %s（%d 个键）", thread_id, count)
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


def load_history(agent, thread_id: str) -> list:
    """从 LangGraph 检查点读取会话历史。

    为什么不再用 st.session_state 另存一份：
    那份 UI 状态和模型实际记得的内容会分叉 —— 记忆压缩之后，
    后端只剩「摘要 + 最近 4 条」，界面却还显示全部历史，
    用户看到的和模型记得的不是同一回事。
    改成只从检查点渲染，两边永远一致；代价只是每轮多一次 Redis 读（毫秒级）。
    """
    try:
        state = agent.get_state({"configurable": {"thread_id": thread_id}})
        return list(state.values.get("messages", [])) if state else []
    except Exception as exc:                       # noqa: BLE001
        logger.warning("读取会话历史失败: %s", exc)
        return []


def session_title(agent, thread_id: str) -> str:
    """用首轮提问当会话标题（截断到 14 字）。

    原来侧边栏只显示 thread_id 后四位，用户根本认不出哪条会话是哪个话题。
    """
    for message in load_history(agent, thread_id):
        if isinstance(message, HumanMessage) and message.content:
            text = " ".join(str(message.content).split())
            return text[:14] + ("…" if len(text) > 14 else "")
    return "空会话"


if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"

# 这里**不再**维护 st.session_state.messages（原因见 load_history 的说明）

# ================= 3. 左侧边栏 =================
with st.sidebar:
    # 3.1 顶部 Logo 和 新建对话按钮
    st.markdown("<h2 style='text-align: center; font-size: 20px;'>⚖️ 法律顾问</h2>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("➕ 开启新对话", use_container_width=True):
        st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"
        st.rerun()

    st.markdown("---")

    # 3.2 历史记录列表
    st.markdown("<div class='history-title'>📜 历史记录</div>", unsafe_allow_html=True)
    if getattr(agent, "memory_backend", "redis") != "redis":
        st.warning("Redis 未连接，当前使用进程内记忆：重启应用后历史会丢失。")

    # 3.2 的「历史列表」不在这里渲染 —— 它必须排在聊天处理之后，原因见脚本末尾。

# ================= 4. 主聊天区域 =================
# 先把历史读出来：欢迎屏和渲染都要用它（顺序不能颠倒，否则会 NameError）
_history = load_history(agent, st.session_state.thread_id)

# 4.1 欢迎屏
if not _history:
    st.markdown("""
        <div class='welcome-container'>
            <div class='deepseek-logo'>⚖️</div>
            <div class='welcome-title'>你好，让我们开始聊天吧</div>
            <div class='welcome-subtitle'>我是您的专属 AI 法律顾问，基于全量法律知识库为您提供专业解答。</div>
        </div>
    """, unsafe_allow_html=True)

# 4.2 渲染历史对话 —— 直接来自检查点，与模型实际记得的内容永远一致
for _message in _history:
    if isinstance(_message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(str(_message.content))
    elif isinstance(_message, SystemMessage) and str(_message.content).startswith("【历史对话摘要】"):
        # 压缩后的摘要也如实展示，用户能看见「更早的对话被折叠了」
        with st.chat_message("assistant"):
            with st.expander("📝 更早的对话已被压缩成摘要（点击展开）"):
                st.markdown(str(_message.content))
    elif isinstance(_message, AIMessage) and _message.content:
        with st.chat_message("assistant"):
            st.markdown(str(_message.content))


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
    # 先脱敏再送模型：原始提问不进入 agent、也不进入检查点。
    safe_prompt, pii_hits = mask_pii_report(prompt)
    # 不再手动往 session_state 里塞消息：这一轮的问答由 agent 写进检查点。
    # 侧边栏的历史列表之所以能立刻显示出这条新会话，是因为它排在脚本最后渲染
    # （见文件末尾第 6 节的说明）—— 不依赖「下次渲染」。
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
        # 回答是流式直接显示的，这里没法回溯脱敏 —— 只能检测并告警，
        # 这条 warning 就是排查线索（命中说明模型确实复述了敏感信息）。
        _, answer_hits = mask_pii_report(answer)
        if answer_hits:
            logger.warning("模型输出中检测到 %s（回答已流式展示，无法回溯脱敏）", "、".join(answer_hits))

# ================= 6. 侧边栏的历史列表（必须放在脚本最后）=================
# 为什么不能跟其他侧边栏内容放在一起：
# 这一块要列出 Redis 里已有的会话，而**「刚问完的这一条」是在上面的聊天处理里
# 才写进检查点的**。如果按直觉放在前面，用户就会看到「问了问题、也拿到了回答，
# 但侧边栏的历史记录里没有这条会话」—— 像是没记住（实测复现过）。
# 放到脚本末尾渲染，列表每次都是最新状态，且不需要额外 st.rerun() 造成整页闪烁。
with st.sidebar:
    thread_ids = []
    try:
        # 用 scan_iter 而不是 keys：keys 会阻塞 Redis；而且原实现把这次查询放在了
        # try 之外，Redis 一挂就直接抛未捕获异常，整个页面崩掉。
        for key in redis_client.scan_iter(match="checkpoint:*"):
            parts = key.split(":")
            if len(parts) > 1:
                thread_ids.append(parts[1])
        thread_ids = sorted(set(thread_ids))
    except Exception as e:                         # noqa: BLE001
        st.error(f"⚠️ Redis 未连接，历史记录不可用: {e}")

    if not thread_ids:
        st.caption("暂无历史记录")
    else:
        for tid in thread_ids[:10]:
            col_open, col_del = st.columns([5, 1])
            with col_open:
                # 标题用首轮提问 —— 原来只显示 thread_id 后四位，用户根本认不出哪条是哪条。
                # 切换会话只需改 thread_id，历史由检查点渲染，不必再搬一份到 session_state。
                if st.button("💬 " + session_title(agent, tid), key="open_" + tid,
                             use_container_width=True, help=tid):
                    st.session_state.thread_id = tid
                    st.rerun()
            with col_del:
                # 图标用 Streamlit 自带的 Material 图标，而不是 emoji：
                # 🗑️(U+1F5D1) 在部分客户端的 emoji 字体里没有字形，实际渲染成一个「豆腐块」，
                # 用户看到的是一个认不出的方框（旁边 💬 能正常显示，所以问题很隐蔽）。
                # Material 图标由 Streamlit 自己提供字体，不依赖客户端环境。
                if st.button("", icon=":material/delete:", key="del_" + tid,
                             help="删除这段会话记忆"):
                    delete_thread(redis_client, tid)
                    if st.session_state.thread_id == tid:
                        st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"
                    st.rerun()

    st.markdown("---")
    _backend = "Redis" if getattr(agent, "memory_backend", "redis") == "redis" else "进程内"
    st.markdown(
        "<div style='position: fixed; bottom: 20px; font-size: 12px; color: #999;'>"
        "🤖 deepseek-chat ｜ 记忆后端: " + _backend + "</div>",
        unsafe_allow_html=True)
