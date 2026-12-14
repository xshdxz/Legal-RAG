"""健康检查的汇总逻辑单测（零依赖，可进 CI）。

为什么值得测：`run_checks` 的状态汇总规则（任一 UNHEALTHY → unhealthy；
否则任一 DEGRADED → degraded；否则 healthy）决定了**容器编排是否重启服务**。
规则写反的后果很实际：
  · 把「Redis 降级」算成 unhealthy → 编排器反复重启一个其实能用的容器（自己制造故障）；
  · 把「向量库为空」算成 degraded → 一个实质不可用的服务被判定为健康（真故障被掩盖）。

这里不连真实 Redis、不加载模型，只把各项检查替换成固定返回值来验证汇总规则。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.healthcheck as healthcheck  # noqa: E402


def _stub(*statuses: str):
    """把 run_checks 依赖的检查替换成固定状态。

    注意：用**有状态**的固定值而不是一次性迭代器 —— run_checks 会被同一个测试调用多次
    （先 deep=False 再 deep=True），迭代器会 StopIteration。
    """
    values = list(statuses)
    index = {"i": 0}

    def fake(*args, **kwargs):
        value = values[index["i"]] if index["i"] < len(values) else values[-1] if values else "healthy"
        index["i"] += 1
        return {"name": "stub", "status": value, "detail": ""}

    return fake


def _const(status: str):
    """固定返回同一个状态的桩（用于需要重复调用的场景）。"""
    return lambda *args, **kwargs: {"name": "stub", "status": status, "detail": ""}


def test_all_healthy(monkeypatch) -> None:
    monkeypatch.setattr(healthcheck, "check_redis", _stub("healthy"))
    monkeypatch.setattr(healthcheck, "check_vector_store", _stub("healthy"))
    monkeypatch.setattr(healthcheck, "check_llm_config", _stub("healthy"))
    monkeypatch.setattr(healthcheck, "check_memory_backend", _stub("healthy"))
    assert healthcheck.run_checks(include_memory_backend=True)["status"] == "healthy"


def test_redis_degraded_is_only_degraded_not_unhealthy(monkeypatch) -> None:
    """核心用例：Redis 挂掉只是降级，不该被判定为不可用（否则容器会被反复重启）。"""
    monkeypatch.setattr(healthcheck, "check_redis", _stub("degraded"))
    monkeypatch.setattr(healthcheck, "check_vector_store", _stub("healthy"))
    monkeypatch.setattr(healthcheck, "check_llm_config", _stub("healthy"))
    monkeypatch.setattr(healthcheck, "check_memory_backend", _stub("degraded"))
    assert healthcheck.run_checks(include_memory_backend=True)["status"] == "degraded"


def test_missing_vector_store_is_unhealthy(monkeypatch) -> None:
    """数据缺失是实质不可用，必须能覆盖掉别的降级状态。"""
    monkeypatch.setattr(healthcheck, "check_redis", _stub("degraded"))
    monkeypatch.setattr(healthcheck, "check_vector_store", _stub("unhealthy"))
    monkeypatch.setattr(healthcheck, "check_llm_config", _stub("healthy"))
    monkeypatch.setattr(healthcheck, "check_memory_backend", _stub("healthy"))
    assert healthcheck.run_checks(include_memory_backend=True)["status"] == "unhealthy"


def test_unhealthy_outranks_degraded_regardless_of_order(monkeypatch) -> None:
    monkeypatch.setattr(healthcheck, "check_redis", _stub("healthy"))
    monkeypatch.setattr(healthcheck, "check_vector_store", _stub("degraded"))
    monkeypatch.setattr(healthcheck, "check_llm_config", _stub("unhealthy"))
    monkeypatch.setattr(healthcheck, "check_memory_backend", _stub("degraded"))
    assert healthcheck.run_checks(include_memory_backend=True)["status"] == "unhealthy"


def test_deep_check_is_optional_and_included_when_asked(monkeypatch) -> None:
    monkeypatch.setattr(healthcheck, "check_redis", _const("healthy"))
    monkeypatch.setattr(healthcheck, "check_vector_store", _const("healthy"))
    monkeypatch.setattr(healthcheck, "check_llm_config", _const("healthy"))
    monkeypatch.setattr(healthcheck, "check_memory_backend", _const("healthy"))
    monkeypatch.setattr(healthcheck, "check_vector_store_deep", _const("unhealthy"))

    assert healthcheck.run_checks(deep=False)["status"] == "healthy"
    assert healthcheck.run_checks(deep=True)["status"] == "unhealthy"


def test_llm_config_reports_unhealthy_without_key(monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert healthcheck.check_llm_config()["status"] == "unhealthy"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake-for-test")
    assert healthcheck.check_llm_config()["status"] == "healthy"


def test_vector_store_reports_unhealthy_when_dir_missing(monkeypatch, tmp_path) -> None:
    """向量库目录不存在 / 为空 → unhealthy（这才是真的服务不可用）。"""
    import src.paths as paths

    monkeypatch.setattr(paths, "VECTOR_DB_DIR", str(tmp_path / "not_exists"))
    assert healthcheck.check_vector_store()["status"] == "unhealthy"

    empty = tmp_path / "empty_db"
    empty.mkdir()
    monkeypatch.setattr(paths, "VECTOR_DB_DIR", str(empty))
    assert healthcheck.check_vector_store()["status"] == "unhealthy"

    filled = tmp_path / "filled_db"
    filled.mkdir()
    (filled / "chroma.sqlite3").write_text("x", encoding="utf-8")
    monkeypatch.setattr(paths, "VECTOR_DB_DIR", str(filled))
    assert healthcheck.check_vector_store()["status"] == "healthy"


@pytest.mark.parametrize("overall,expected_exit", [("healthy", 0), ("degraded", 0), ("unhealthy", 1)])
def test_exit_code_semantics(monkeypatch, capsys, overall, expected_exit) -> None:
    """退出码契约：degraded 必须返回 0（服务可用，不该触发重启）。"""
    monkeypatch.setattr(healthcheck, "run_checks", lambda **kwargs: {"status": overall, "checks": []})
    monkeypatch.setattr(sys, "argv", ["healthcheck.py", "--quiet"])
    assert healthcheck.main() == expected_exit
