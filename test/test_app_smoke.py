"""Streamlit 界面冒烟测试：用官方 AppTest 在无浏览器环境下真实执行 app.py。

为什么需要它：app.py 是仓库里唯一「import 就会执行整个页面脚本」的模块，
语法检查通过并不代表运行时不报错（Streamlit API 用法、缓存资源初始化、
会话状态初始化都可能出问题）。AppTest 会把脚本真正跑一遍并暴露 exception。

用法：
    python test/test_app_smoke.py          # 只验证页面能正常渲染
    python test/test_app_smoke.py --ask    # 额外模拟一次真实提问（会调用 LLM，约 20s）
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.memory import delete_thread_checkpoints, make_redis_client  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "app.py")


def cleanup_thread(thread_id: str | None) -> None:
    """删掉本次冒烟测试创建的会话。

    为什么必须清理：应用的侧边栏列出 Redis 里所有 checkpoint:* 会话，
    而每次 --ask 都会新建一个 thread_id。之前没有清理，
    跑一次测试用户的侧边栏就多一条「公司不给我交社保…」——
    测试污染了真实数据，用户以为是自己的会话。
    """
    if not thread_id:
        return
    try:
        client = make_redis_client()
        print("       已清理测试会话 %s（%d 个键）" % (thread_id, delete_thread_checkpoints(client, thread_id)))
    except Exception as exc:                                       # noqa: BLE001
        print("       清理测试会话失败（可忽略）: %s" % exc)


def _check_answer(app) -> int:
    """检查提问后的渲染结果。抽成函数是为了让清理逻辑走 finally。"""
    if app.exception:
        print("[失败] 提问过程中抛出异常:")
        for exc in app.exception:
            print("  - " + str(exc.value))
        return 1
    # 从「渲染出来的对话气泡」里取答案。
    # 不能再去读 session_state["messages"]：那份状态已随状态统一被删除，
    # 对话历史改为直接由 LangGraph 检查点渲染（见 app.load_history）。
    # 这正说明改了实现必须同步改测试，否则测试会替一个不存在的实现作证。
    # app.chat_message 只包含 st.chat_message 产生的气泡，不会混进侧边栏 HTML。
    bubbles = list(app.chat_message)
    texts: list[str] = []
    for bubble in bubbles:
        for md in bubble.markdown:
            if md.value:
                texts.append(md.value)
    if len(bubbles) < 2 or not texts:
        print("[失败] 提问后没有渲染出「提问 + 回答」两个气泡（气泡数: %d）" % len(bubbles))
        return 1
    answer = texts[-1]
    print("[通过] 问答链路走通，渲染气泡 %d 个，回答前 200 字:" % len(bubbles))
    print("       " + answer[:200].replace("\n", " "))
    return 0


def main() -> int:
    ask = "--ask" in sys.argv

    app = AppTest.from_file(APP, default_timeout=180)
    app.run()

    if app.exception:
        print("[失败] 页面渲染抛出异常:")
        for exc in app.exception:
            print("  - " + str(exc.value))
        return 1

    buttons = [b.label for b in app.sidebar.button]
    print("[通过] app.py 成功执行，页面无异常")
    print("       侧边栏按钮: " + (", ".join(buttons[:6]) if buttons else "(无)"))
    print("       输入框占位: " + (app.chat_input[0].placeholder if app.chat_input else "(未找到)"))
    print("       警告信息: " + (str([w.value for w in app.warning]) if app.warning else "(无)"))

    if not ask:
        return 0

    print("\n模拟一次真实提问（会调用 LLM，请稍候）...")
    app.chat_input[0].set_value("公司不给我交社保，我能告他吗？").run()

    try:
        thread_id = app.session_state["thread_id"]
    except Exception:                                              # noqa: BLE001
        thread_id = None

    try:
        return _check_answer(app)
    finally:
        cleanup_thread(thread_id)


if __name__ == "__main__":
    raise SystemExit(main())
