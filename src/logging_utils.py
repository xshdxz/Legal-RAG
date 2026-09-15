"""统一日志出口。

解决两个真实问题：
  1. Windows 控制台默认 GBK(936)，代码里的 emoji 会让 Python 直接抛
     UnicodeEncodeError: 'gbk' codec can't encode character ... 进程崩溃。
     这里把 stdout/stderr 重配成 UTF-8 且 errors="replace"，最差也只是显示成问号。
  2. 全项目散落的 print 没有级别、没有时间、没法按需静音。
     统一走 logging 后，用环境变量 LOG_LEVEL=DEBUG 就能打开详细检索日志。

用法：
    from src.logging_utils import get_logger
    logger = get_logger(__name__)
    logger.info("召回 %d 条", n)
"""
from __future__ import annotations

import logging
import os
import sys

_ROOT_NAME = "legal_agent"
_configured = False


def _configure() -> None:
    global _configured
    if _configured:
        return
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")   # type: ignore[union-attr]
        except Exception:                                            # pragma: no cover
            pass
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    ))
    root = logging.getLogger(_ROOT_NAME)
    root.handlers[:] = [handler]
    root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    root.propagate = False
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """取一个挂在 legal_agent 命名空间下的 logger。"""
    _configure()
    short = name.split(".")[-1] if name else "app"
    return logging.getLogger(_ROOT_NAME + "." + short)
