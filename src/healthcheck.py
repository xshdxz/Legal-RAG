"""健康检查与降级诊断：把「应用活着」和「应用可用」区分开。

为什么需要它（真实缺口）：
  Redis 掉线时，`src/agent.py:_build_checkpointer` 会静默降级为进程内记忆，
  应用照常启动、照常回答 —— 但**外部监控对此完全无感**：
  没有 /health 端点、没有指标导出，唯一线索是启动时的一行 WARNING 和侧边栏一行小字。
  容器编排因此无法感知「容器健康但记忆已失效」这种半死状态。

用法：
    python src/healthcheck.py           # 轻量检查（默认）：Redis + 关键路径，秒级返回 —— 给 docker healthcheck 用
    python src/healthcheck.py --deep    # 深度检查：额外加载向量库并核对条数（需要模型，慢）
    python src/healthcheck.py --json    # 输出机器可读 JSON（给编排器/脚本消费）

退出码：
    0 = healthy / degraded（两者都算「服务可提供」，degraded 由编排器自行决定是否告警）
    1 = unhealthy（关键依赖不可用或数据缺失，服务实质不可用）
    2 = 检查过程本身出错（脚本 bug，需人工看）

设计取舍：**降级（degraded）不算失败**。因为本应用在 Redis 缺失时仍能正常作答，
只是记忆不持久。把 degraded 判成 unhealthy 会导致编排器反复重启一个"其实能用"的容器，
反而制造故障。所以用退出码 0 + 状态字段把判断权交给调用方。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 必须先把 .env 读进来再读环境变量，否则本脚本会误报：
# DEEPSEEK_API_KEY / REDIS_HOST 等都配在 .env 里，只读 os.environ 会全部看不到，
# 于是「配置正常」的服务被健康检查判成 unhealthy —— 监控误报比没有监控更糟。
# 注意顺序：load_dotenv 要在 import src.memory 之前（连接参数是模块导入时读取环境变量的）。
try:
    from dotenv import load_dotenv  # noqa: E402
except ImportError:  # pragma: no cover - CI 轻量单测环境未安装 python-dotenv
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False

load_dotenv()

from src.logging_utils import get_logger  # noqa: E402
from src.memory import redis_settings, redis_url  # noqa: E402

logger = get_logger(__name__)

HEALTHY = "healthy"
DEGRADED = "degraded"
UNHEALTHY = "unhealthy"


def check_redis(timeout: float = 2.0) -> dict:
    """探测 Redis 是否可用。复用 src.memory 的连接参数，绝不自己拼连接。"""
    from src.memory import make_redis_client

    host, port, db = redis_settings()
    result = {"name": "redis", "target": redis_url(), "status": HEALTHY, "detail": ""}
    try:
        client = make_redis_client()
        client.ping()
        # 顺带确认检查点键空间可读（scan_iter 是界面侧边栏用的同一条路径）
        next(iter(client.scan_iter(match="checkpoint:*", count=1)), None)
        result["detail"] = "ping 成功，checkpoint:* 可扫描"
    except Exception as exc:                       # noqa: BLE001 - 健康检查不该抛异常
        result["status"] = DEGRADED
        result["detail"] = "%s: %s" % (type(exc).__name__, str(exc)[:160])
        result["impact"] = ("记忆后端将降级为进程内（重启丢历史）；"
                            "侧边栏会话列表与「删除会话」不可用；语义缓存不受影响")
        result["target"] = "redis://%s:%d/%d" % (host, port, db)
    return result


def check_vector_store(timeout: float = 3.0) -> dict:
    """只检查向量库目录与关键文件是否存在（不加载模型，秒级）。

    条数核对放在 --deep 里：读条数需要 embedding 模型（torch），
    让 docker healthcheck 每 30 秒拉起一次 torch 是不可接受的。
    """
    from src.paths import VECTOR_DB_DIR

    result = {"name": "vector_store", "target": VECTOR_DB_DIR, "status": HEALTHY, "detail": ""}
    if not os.path.isdir(VECTOR_DB_DIR):
        result["status"] = UNHEALTHY
        result["detail"] = "向量库目录不存在，请先执行: python scripts/rebuild_db.py"
        return result
    entries = os.listdir(VECTOR_DB_DIR)
    if not entries:
        result["status"] = UNHEALTHY
        result["detail"] = "向量库目录为空，请先执行: python scripts/rebuild_db.py"
        return result
    result["detail"] = "目录存在，含 %d 个条目" % len(entries)
    return result


def check_vector_store_deep() -> dict:
    """深度检查：真正打开向量库并核对条数（需要模型，慢）。"""
    result = {"name": "vector_store_deep", "status": HEALTHY, "detail": ""}
    try:
        from src.db_utils import audit_database

        report = audit_database()
        result["detail"] = "切片 %d 条，缺元数据 %d 条，缺失条号 %d，重复条号 %d" % (
            report["total_chunks"], report["without_metadata"],
            report["missing_total"], report["duplicate_total"])
        if not report["ok"]:
            result["status"] = UNHEALTHY
    except Exception as exc:                       # noqa: BLE001
        result["status"] = UNHEALTHY
        result["detail"] = "%s: %s" % (type(exc).__name__, str(exc)[:160])
    return result


def check_llm_config() -> dict:
    """只检查 API Key 是否配置（不发起调用，避免健康检查产生费用）。"""
    key = os.getenv("DEEPSEEK_API_KEY") or ""
    result = {"name": "llm_config", "status": HEALTHY, "detail": "DEEPSEEK_API_KEY 已配置（未校验有效性）"}
    if not key.strip():
        result["status"] = UNHEALTHY
        result["detail"] = "DEEPSEEK_API_KEY 未配置，无法生成回答"
    return result


def check_memory_backend() -> dict:
    """当前记忆后端是否可用。

    ⚠️ 这里**刻意不调用** `src.agent._build_checkpointer()`：那个函数会执行
    `saver.setup()`（在 Redis 里建 LangGraph 需要的索引）——**健康检查不该产生副作用**，
    每 30 秒跑一次的探测写成"会建索引"是不能接受的。

    改为**只读探测**：走到 RedisSaver 会依赖的同一批前置条件（连接参数 + LangGraph 索引），
    全程只用读命令（FT._LIST / SCAN / PING），不写任何键。
    """
    result = {"name": "memory_backend", "status": HEALTHY, "detail": ""}
    try:
        from src.memory import make_redis_client, redis_connection_args  # noqa: F401

        client = make_redis_client()
        # 1) 连接可用性
        client.ping()
        # 2) LangGraph 的 Redis 检查点需要 RediSearch 索引；缺索引时 RedisSaver.setup() 会失败，
        #    这里用只读方式看索引是否存在（FT._LIST 是只读命令；官方 redis 镜像带该模块）。
        index_names: list = []
        try:
            raw = client.execute_command("FT._LIST")
            index_names = [item.decode() if isinstance(item, bytes) else str(item) for item in (raw or [])]
        except Exception as exc:                   # noqa: BLE001 - 模块缺失也算降级线索
            result["status"] = DEGRADED
            result["detail"] = ("Redis 可用，但读不到 RediSearch 索引列表（%s）—— "
                                "若为自建 Redis 且未装 RediSearch/RedisJSON，RedisSaver.setup() 会失败并降级"
                                % type(exc).__name__)
            return result

        has_checkpoint_index = any("checkpoint" in name.lower() for name in index_names)
        if has_checkpoint_index:
            result["detail"] = "Redis 可用，LangGraph 检查点索引存在（索引 %d 个）" % len(index_names)
        else:
            result["detail"] = ("Redis 可用，但尚未建立检查点索引（索引 %d 个）—— "
                                "首次对话时 RedisSaver.setup() 会自动创建；若届时失败会降级为进程内记忆"
                                % len(index_names))
        return result
    except Exception as exc:                       # noqa: BLE001
        result["status"] = DEGRADED
        result["detail"] = "Redis 不可用（%s: %s），记忆将降级为进程内" % (
            type(exc).__name__, str(exc)[:120])
        result["impact"] = "重启丢历史；侧边栏会话列表与「删除会话」不可用"
        return result


def run_checks(deep: bool = False, include_memory_backend: bool = True) -> dict:
    """跑一遍全部检查，汇总状态。

    汇总规则：任一 UNHEALTHY → unhealthy；否则任一 DEGRADED → degraded；否则 healthy。
    """
    checks = [check_redis(), check_vector_store(), check_llm_config()]
    if include_memory_backend:
        checks.append(check_memory_backend())
    if deep:
        checks.append(check_vector_store_deep())

    if any(item["status"] == UNHEALTHY for item in checks):
        overall = UNHEALTHY
    elif any(item["status"] == DEGRADED for item in checks):
        overall = DEGRADED
    else:
        overall = HEALTHY

    return {"status": overall, "checks": checks}


def main() -> int:
    parser = argparse.ArgumentParser(description="服务健康检查（区分「活着」与「可用」）")
    parser.add_argument("--deep", action="store_true",
                        help="深度检查：加载向量库核对条数（需要模型，慢）")
    parser.add_argument("--json", action="store_true", help="输出 JSON（供编排器消费）")
    parser.add_argument("--quiet", action="store_true", help="静默模式：只靠退出码表达结果")
    args = parser.parse_args()

    try:
        report = run_checks(deep=args.deep)
    except Exception as exc:                       # noqa: BLE001 - 检查脚本自身出错
        if args.json:
            print(json.dumps({"status": "error", "detail": str(exc)}, ensure_ascii=False))
        else:
            print("[错误] 健康检查自身出错: %s" % exc)
        return 2

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet:
        print("=" * 66)
        print("健康检查结果: %s" % report["status"].upper())
        print("=" * 66)
        for item in report["checks"]:
            print("  [%-9s] %-18s %s" % (item["status"], item["name"], item["detail"]))
            if item.get("impact"):
                print("              影响: %s" % item["impact"])
        print("=" * 66)
        if report["status"] == DEGRADED:
            print("提示：degraded 仍返回退出码 0（服务可提供），由编排器决定是否告警。")

    # degraded 返回 0：服务仍可用，不该触发容器重启
    return 0 if report["status"] in (HEALTHY, DEGRADED) else 1


if __name__ == "__main__":
    raise SystemExit(main())
