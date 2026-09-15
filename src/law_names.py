"""法名识别：把用户口语里的简称对应到库里的法名全称。

为什么要单独做这件事：
用户问「民法典第 402 条怎么规定的」时，条号是**精确标识**，不该靠向量相似度去猜。
识别出「哪部法 + 第几条」之后，就能直接用元数据精确取回（见 retriever.find_exact_articles）。

设计要点：
  1. 别名表从**库里的真实法名**派生（去掉「中华人民共和国」前缀就是简称），
     再叠加少量口语简称（民诉法、社保法等）。这样新增语料时不用改代码。
  2. 匹配时**长别名优先** —— 否则「劳动法」可能抢在「劳动合同法」前面命中。
     （实际上这两个词不构成包含关系，但「仲裁法」是「劳动争议调解仲裁法」的子串，
     长优先能挡住这类情况。）
  3. 本模块零依赖，因此可以在 CI 里单测。
"""
from __future__ import annotations

# 口语简称 → 法名全称。只在对应法律确实存在于库中时才会被采用（见 build_law_aliases）
MANUAL_ALIASES: dict[str, str] = {
    "民诉法": "中华人民共和国民事诉讼法",
    "刑诉法": "中华人民共和国刑事诉讼法",      # 本库未收录，留着以备扩充
    "社保法": "中华人民共和国社会保险法",
    "劳动仲裁法": "中华人民共和国劳动争议调解仲裁法",
    "劳动争议解释": "最高人民法院关于审理劳动争议案件适用法律问题的解释（一）",
    "最高法劳动争议解释": "最高人民法院关于审理劳动争议案件适用法律问题的解释（一）",
}

_PREFIX = "中华人民共和国"


def build_law_aliases(laws) -> dict[str, str]:
    """由库里的法名集合生成「别名 → 全称」映射。"""
    aliases: dict[str, str] = {}
    for law in laws:
        aliases[law] = law
        short = law.replace(_PREFIX, "", 1).strip()
        if short and short != law:
            aliases.setdefault(short, law)
    for alias, full in MANUAL_ALIASES.items():
        if full in aliases:
            aliases.setdefault(alias, full)
    return aliases


def resolve_laws(question: str, aliases: dict[str, str]) -> list[str]:
    """从问题文本里识别出被点名的法律，返回全称列表（按别名长度从长到短匹配）。

    >>> build = {"中华人民共和国民法典": "中华人民共和国民法典", "民法典": "中华人民共和国民法典"}
    >>> resolve_laws("民法典第402条怎么说", build)
    ['中华人民共和国民法典']
    """
    found: list[str] = []
    for alias in sorted(aliases, key=len, reverse=True):
        if alias not in question:
            continue
        full = aliases[alias]
        if full not in found:
            found.append(full)
    return found
