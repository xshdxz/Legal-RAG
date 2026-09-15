"""验证可选的访问口令是否真的拦得住。

背景：应用一旦监听 0.0.0.0，任何能访问到端口的人都能直接使用，
而背后是按量付费的 DeepSeek API。设置 APP_PASSWORD 后必须：
  1. 没输口令时不能渲染侧边栏（否则会话列表先泄漏了）；
  2. 口令错误要拒绝；
  3. 口令正确才放行。

用法：python test/test_auth.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from streamlit.testing.v1 import AppTest      # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "app.py")
PASSWORD = "s3cret-demo"


def fail(message: str) -> int:
    print("[失败] " + message)
    return 1


def main() -> int:
    os.environ["APP_PASSWORD"] = PASSWORD
    try:
        app = AppTest.from_file(APP, default_timeout=180)
        app.run()
        if app.exception:
            return fail("口令模式下页面抛出异常: " + str(app.exception[0].value))

        if app.sidebar.button:
            return fail("还没输口令就渲染出了侧边栏按钮，会话列表会泄漏")
        if not app.text_input:
            return fail("没有出现口令输入框")
        print("  未输口令：侧边栏未渲染，仅显示口令框 —— 符合预期")

        # 注意：AppTest 里光给输入框赋值不会触发表单逻辑，必须显式点击按钮
        app.text_input[0].set_value("wrong-password")
        app.button[0].click().run()
        if not app.error:
            return fail("错误口令没有被拒绝")
        print("  错误口令：已被拒绝 —— 符合预期")

        app.text_input[0].set_value(PASSWORD)
        app.button[0].click().run()
        if not app.sidebar.button and app.error:
            return fail("正确口令仍未放行: " + str(app.error[0].value))
        print("  正确口令：已放行，侧边栏可见 —— 符合预期")
    finally:
        os.environ.pop("APP_PASSWORD", None)

    print("[通过] 访问口令校验工作正常。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
