"""重排配置单元：打分查询与阈值必须成对出现。

为什么单独成一个模块：
`RERANK_QUERY`（重排用哪个查询打分）和 `SCORE_THRESHOLD`（分数阈值）是**一对耦合参数** ——
换打分查询等于换一套分数标定，旧阈值立刻失效。实测踩过这个坑：
把打分查询换成 original 后，分数分布整体低一个数量级
（同一道题：rewritten 中位 0.184，original 中位 0.008），
0.30 的阈值把所有片段滤掉 → 检索返回空 → 模型只能答「知识库未收录」，
而且**不报错**，只是安静地答错。

在 retriever.py 的注释里写「换查询必须重标定」是防不住的 ——
规矩写在注释里，迟早被绕过。这里把规矩变成判定：

  - 换打分查询、不给新阈值        → 启动报错（这正是当年打空检索的组合）
  - 换打分查询、给了新阈值        → 放行，但告警「未经标定」
  - 只调阈值                      → 放行，但告警「未按标定值使用」
  - profile 名字写错              → 启动报错，并列出可用项

新查询模式想转正，必须先用 scripts/tune_threshold.py 标定出阈值，
然后在 RERANK_PROFILES 里补一条、在 basis 里写明依据 —— 少一步都进不了表。

零依赖（只用标准库 + logging_utils），可在 CI 里单测。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace

from src.logging_utils import get_logger

logger = get_logger(__name__)

# 重排打分查询的合法取值（与 retriever.query_variants 的键一致）
ALLOWED_QUERIES = frozenset({"rewritten", "original", "both"})
DEFAULT_PROFILE = "rewritten"


@dataclass(frozen=True)
class RerankProfile:
    """一组「打分查询 + 阈值」标定值。"""

    name: str          # profile 名，与 query 同名（目前只有 rewritten）
    query: str         # 重排用哪个查询打分：rewritten / original / both
    threshold: float   # 与该查询配套标定的 SCORE_THRESHOLD
    basis: str         # 标定依据：哪次实验、多少题、结论是什么


# 已标定的配置表。**加新条目前必须先标定**，并在 basis 写明依据。
RERANK_PROFILES: dict[str, RerankProfile] = {
    "rewritten": RerankProfile(
        name="rewritten",
        query="rewritten",
        threshold=0.30,
        basis="scripts/tune_threshold.py 27 题标定：阈值 0.02~0.60 法律命中率恒 96.3%、"
              "空结果恒 0，取安全区中部 0.30（距崩溃点 0.70 有两倍余量）",
    ),
    # original / both 故意不在表里：从未完成阈值标定。
    # original 的分数分布低一个数量级，可用阈值只有 0.02 一个点（0.10 就出空结果），
    # 相当于把过滤功能废掉；要启用请先跑 scripts/tune_threshold.py 标定，再补条目。
}


def _normalize(text: str | None) -> str | None:
    return text.strip().lower() if isinstance(text, str) and text.strip() else None


def _check_threshold(value: float) -> float:
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("SCORE_THRESHOLD 必须是数字，收到 %r" % (value,)) from exc
    if not 0.0 < threshold <= 1.0:
        raise ValueError("SCORE_THRESHOLD 必须落在 (0, 1]，收到 %r" % threshold)
    return threshold


def resolve_profile(name: str | None = None,
                    query_override: str | None = None,
                    threshold_override: float | None = None) -> RerankProfile:
    """解析出一组可用的重排配置，非法组合直接抛 ValueError。

    纯函数：参数显式传入，不读环境变量，便于单测。
    环境变量入口见 get_rerank_profile()。
    """
    key = _normalize(name) or DEFAULT_PROFILE
    if key not in RERANK_PROFILES:
        raise ValueError("未知的 RERANK_PROFILE %r，可用：%s"
                         % (key, "、".join(sorted(RERANK_PROFILES))))
    profile = RERANK_PROFILES[key]

    threshold = profile.threshold if threshold_override is None else _check_threshold(threshold_override)

    query = _normalize(query_override)
    if query is not None and query not in ALLOWED_QUERIES:
        raise ValueError("未知的重排打分查询 %r，可用：%s"
                         % (query, "、".join(sorted(ALLOWED_QUERIES))))

    if query is not None and query != profile.query:
        # 核心闸门：换打分查询 = 换分数标定，必须同时给出重新标定的阈值
        if threshold_override is None:
            raise ValueError(
                "换了重排打分查询（%s → %s）会改变分数分布，旧阈值不再适用；"
                "必须同时给出重新标定的 SCORE_THRESHOLD。"
                "请先运行 scripts/tune_threshold.py 为新查询标定阈值，再一起配置。"
                % (profile.query, query))
        logger.warning("重排配置未标定（自定义组合）：query=%s, threshold=%s（仅限实验；"
                       "正式使用前请用 scripts/tune_threshold.py 标定并写入 RERANK_PROFILES）",
                       query, threshold)
    elif threshold_override is not None:
        logger.warning("SCORE_THRESHOLD=%s 未按标定值（%.2f）使用", threshold, profile.threshold)

    return replace(profile, query=query or profile.query, threshold=threshold)


def get_rerank_profile() -> RerankProfile:
    """从环境变量解析重排配置。

    RERANK_PROFILE   选表里的哪一组（默认 rewritten）
    RERANK_QUERY     实验用：覆盖打分查询（换查询必须同时给 SCORE_THRESHOLD）
    SCORE_THRESHOLD  实验用：覆盖阈值
    """
    return resolve_profile(
        name=os.getenv("RERANK_PROFILE"),
        query_override=os.getenv("RERANK_QUERY"),
        threshold_override=_parse_env_threshold(os.getenv("SCORE_THRESHOLD")),
    )


def _parse_env_threshold(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError("环境变量 SCORE_THRESHOLD 必须是数字，收到 %r" % raw) from exc
