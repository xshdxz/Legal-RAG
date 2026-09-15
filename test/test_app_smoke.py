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

from streamlit.testing.v1 import AppTest      # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "app.py")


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
    if app.exception:
        print("[失败] 提问过程中抛出异常:")
        for exc in app.exception:
            print("  - " + str(exc.value))
        return 1
    # 从会话状态里取答案（直接读 markdown 元素会混进侧边栏的 HTML 片段）
    messages = app.session_state["messages"]
    answer = messages[-1]["content"] if messages else "(无输出)"
    print("[通过] 问答链路走通，回答前 200 字:")
    print("       " + answer[:200].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
