"""构建前预检：requirements.txt 里固定版本的包，在 Dockerfile 那个 Python 版本上有没有 wheel。

为什么需要它：Docker 构建最贵的失败方式是「跑到一半才失败」。
本项目踩过两次这类坑，都是能在几秒内提前发现的：
  1. requirements.txt 从本机 Python 3.11 冻结，而 Dockerfile 写的 3.10 ——
     numpy / pandas / scipy / scikit-learn / onnxruntime 只有 cp311+ 的 wheel，
     pip 只能去编译源码，构建卡死在装依赖那一步。
  2. Dockerfile 用 --index-url 指向 PyTorch 索引，把 PyPI 整个替换掉了 ——
     typing-extensions 在那个索引上只有源码包，构建源码包需要的 flit_core 又不在那里。

这个脚本从 Dockerfile 的 FROM 行读出目标 Python 版本，逐个去 PyPI 查该版本是否有可用 wheel，
所以「改 Dockerfile 忘了改依赖」或反过来，都会在这里立刻暴露。

用法：
    python scripts/check_docker_deps.py
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIREMENTS = os.path.join(ROOT, "requirements.txt")
DOCKERFILE = os.path.join(ROOT, "Dockerfile")
PIN = re.compile(r"^([A-Za-z0-9_.\-]+)==([^;\s]+)")
EXTRA_INDEX = re.compile(r"^--extra-index-url\s+(\S+)")
FROM_PY = re.compile(r"^FROM\s+python:(\d+)\.(\d+)", re.MULTILINE)


def target_python() -> tuple[int, int]:
    text = open(DOCKERFILE, encoding="utf-8").read()
    match = FROM_PY.search(text)
    if not match:
        raise SystemExit("没在 Dockerfile 里找到 FROM python:X.Y")
    return int(match.group(1)), int(match.group(2))


def verdict(files: list, major: int, minor: int) -> tuple[str, str]:
    """返回 (等级, 说明)。等级有三档：

    ok            有可用 wheel，直接装
    source        没有可用 wheel，但有源码包 —— 纯 Python 包照样装得上，只是要现场构建
    uninstallable 既没有 wheel 也没有源码包，这才是真的装不上

    区分 source 与 uninstallable 是必须的：不区分就会把 multiprocess、jieba3k
    这类「只有源码包但纯 Python」的包报成失败。工具一旦喊狼来了，就没人信它了。
    """
    if not files:
        return "uninstallable", "无发布文件"
    # 纯 Python 轮子：Python 标签是 py3 / py2.py3，平台标签是 any 或某个 linux 平台都算。
    # 只认 "-py3-none-any.whl" 会漏掉 sqlite-vec 这种 py3-none-manylinux_2_17_x86_64 的包，
    # 报出一堆假的「装不上」—— 会喊狼来了的工具比没有更糟。
    if any(re.search(r"-(py3|py2\.py3)-none-(any|manylinux|musllinux|linux)", f) for f in files):
        return "ok", "纯 Python wheel"
    tag = "cp%d%d" % (major, minor)
    if any(tag in f for f in files):
        return "ok", tag + " wheel"
    # abi3 轮子向前兼容：cp39-abi3 可以装在 3.9 / 3.10 / 3.11 ...
    abi = [int(m.group(1)) for f in files if (m := re.search(r"-cp3(\d+)-abi3-", f))]
    if abi and min(abi) <= minor:
        return "ok", "abi3(cp3%d+) wheel" % min(abi)
    if any(f.endswith((".tar.gz", ".zip")) for f in files):
        return "source", "只有源码包，需现场构建（纯 Python 包可正常安装）"
    tags = sorted({m.group(1) for f in files if (m := re.search(r"(cp3\d+|pp3\d+|py3)", f))})
    return "uninstallable", "既无 wheel 也无源码包，现有: " + ",".join(tags)


def _fetch_extra_index_files(name: str, version: str, extra_indexes: tuple[str, ...]) -> list[str]:
    """从 --extra-index-url 的 PEP 503 simple 页面读取匹配指定版本的包文件名。"""
    normalized = name.lower().replace("_", "-")
    encoded_ver = version.replace("+", "%2B")
    for index_url in extra_indexes:
        url = f"{index_url.rstrip('/')}/{normalized}/"
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                html = response.read().decode("utf-8", errors="ignore")
        except Exception:                                      # noqa: BLE001
            continue
        files = re.findall(r">([^<]+\.(?:whl|tar\.gz|zip))<", html)
        matched = [f for f in files if version in f or encoded_ver in f]
        if matched:
            return matched
    return []


def check(name: str, version: str, major: int, minor: int,
          extra_indexes: tuple[str, ...] = ()) -> tuple:
    if "+" in version:
        extra_files = _fetch_extra_index_files(name, version, extra_indexes)
        if extra_files:
            level, note = verdict(extra_files, major, minor)
            return name, version, level, note + "（extra-index）"
        base_version = version.split("+", 1)[0]
        url = "https://pypi.org/pypi/%s/%s/json" % (name, base_version)
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                files = [f["filename"] for f in json.load(response).get("urls", [])]
        except Exception as exc:                               # noqa: BLE001
            return name, version, "uninstallable", "查询失败: %s" % type(exc).__name__
        level, note = verdict(files, major, minor)
        return name, version, level, note + "（来自 extra-index，按基础版本校验）"

    url = "https://pypi.org/pypi/%s/%s/json" % (name, version)
    try:
        with urllib.request.urlopen(url, timeout=25) as response:
            files = [f["filename"] for f in json.load(response).get("urls", [])]
    except Exception as exc:                                   # noqa: BLE001
        return name, version, "uninstallable", "查询失败: %s" % type(exc).__name__
    level, note = verdict(files, major, minor)
    return name, version, level, note


def main() -> int:
    major, minor = target_python()
    packages = []
    extra_indexes: list[str] = []
    for line in open(REQUIREMENTS, encoding="utf-8"):
        stripped = line.strip()
        if idx_match := EXTRA_INDEX.match(stripped):
            extra_indexes.append(idx_match.group(1))
            continue
        if match := PIN.match(stripped):
            packages.append((match.group(1), match.group(2)))
    print("Dockerfile 目标 Python: %d.%d" % (major, minor))
    print("requirements.txt 固定版本包: %d 个\n" % len(packages))

    hard, soft = [], []
    extra_tuple = tuple(extra_indexes)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for name, version, level, note in pool.map(
            lambda p: check(*p, major, minor, extra_tuple), packages
        ):
            if level == "source":
                soft.append((name, version, note))
            elif level == "uninstallable":
                hard.append((name, version, note))

    if soft:
        print("需要现场构建源码包的（纯 Python 包正常通过，非纯 Python 才会失败）：")
        for name, version, note in soft:
            print("  %-22s %-12s %s" % (name, version, note))
        print()
    if hard:
        print("[失败] 下列包在 Python %d.%d 上装不上：" % (major, minor))
        for name, version, note in hard:
            print("  %-22s %-12s %s" % (name, version, note))
        print()
        print("对策：把 Dockerfile 的 FROM 换成与冻结 requirements.txt 时相同的 Python 版本。")
        return 1
    print("[通过] requirements.txt 里的包在 Python %d.%d 上都能安装。" % (major, minor))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
