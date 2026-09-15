"""法名识别单测（零依赖）。"""
from __future__ import annotations

from src.law_names import build_law_aliases, resolve_laws

CORPUS = {
    "中华人民共和国民法典",
    "中华人民共和国劳动法",
    "中华人民共和国劳动合同法",
    "中华人民共和国劳动争议调解仲裁法",
    "中华人民共和国社会保险法",
    "中华人民共和国公司法",
}


def test_builds_short_alias_from_full_name() -> None:
    aliases = build_law_aliases(CORPUS)
    assert aliases["民法典"] == "中华人民共和国民法典"
    assert aliases["劳动合同法"] == "中华人民共和国劳动合同法"


def test_only_keeps_manual_aliases_present_in_corpus() -> None:
    aliases = build_law_aliases(CORPUS)
    assert aliases["社保法"] == "中华人民共和国社会保险法"
    assert "刑诉法" not in aliases, "库里没有的法律不该出现在别名表中"


def test_resolves_question_with_article_number() -> None:
    aliases = build_law_aliases(CORPUS)
    assert resolve_laws("民法典第402条怎么规定的", aliases) == ["中华人民共和国民法典"]


def test_longest_alias_wins() -> None:
    """「劳动争议调解仲裁法」里的「仲裁法」不能反过来把整部法认错。"""
    aliases = build_law_aliases(CORPUS)
    assert resolve_laws("劳动争议调解仲裁法第四十三条", aliases) == ["中华人民共和国劳动争议调解仲裁法"]


def test_no_law_mentioned() -> None:
    aliases = build_law_aliases(CORPUS)
    assert resolve_laws("公司不给我交社保怎么办", aliases) == []


def test_multiple_laws_in_one_question() -> None:
    aliases = build_law_aliases(CORPUS)
    found = resolve_laws("民法典和社会保险法都规定了什么", aliases)
    assert set(found) == {"中华人民共和国民法典", "中华人民共和国社会保险法"}
