"""PII 脱敏：在用户提问送进模型之前，把敏感信息替换成占位符。

三条设计约束，都是踩过坑才定下来的：

  1. **规则顺序不能改**。身份证是 18 位，正好落在银行卡 16–19 位的区间里，
     必须先用身份证规则匹配并替换，再扫银行卡；顺序反了，
     身份证会被标成 <BANK_CARD> —— 类型错了，后续想按类型做差异化处理就没法做。

  2. **必须走日志，不能 print emoji**。原来这里是一行
     print("🛡️ [安全护栏] 检测到敏感信息…")，在本机这种 GBK(936) 控制台下
     会直接抛 UnicodeEncodeError 把进程干掉；只有 import 链上恰好先加载了
     logging_utils（它会把 stdout 重配成 UTF-8）时才会侥幸正常 —— 定时炸弹。

  3. **宁可多脱敏**。18 位的统一社会信用代码也会被银行卡规则吃掉。
     隐私场景下，把非敏感数字多打一层码，比漏掉一个真实卡号要好。

  局限（要清醒）：这是正则，覆盖不了姓名、住址、微信号、病历等自由文本里的敏感信息。
  它是「降低泄露面」的措施，不是「保证不泄露」的保证。
"""
from __future__ import annotations

import re

from src.logging_utils import get_logger

logger = get_logger(__name__)

# (中文名, 占位符, 正则)  —— 顺序即匹配顺序，见文件头第 1 条
PII_RULES: tuple[tuple[str, str, str], ...] = (
    ("手机号", "<PHONE>", r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    ("身份证号", "<ID_CARD>", r"(?<!\d)\d{17}[\dXx](?!\d)"),
    ("银行卡号", "<BANK_CARD>", r"(?<!\d)\d{16,19}(?!\d)"),
    ("邮箱", "<EMAIL>", r"[\w.+-]+@[\w-]+\.[\w.-]{2,}"),
    # 案号形如「（2023）京0101民初1234号」——汉字与数字是交替出现的，
    # 字符类必须同时允许两者；只写 [\u4e00-\u9fa5] 会漏掉真实写法（实测漏了）。
    ("案号", "<CASE_NO>", r"[（(]\d{4}[)）][\u4e00-\u9fa5\d]{2,20}号"),
)


def mask_pii_report(text: str) -> tuple[str, list[str]]:
    """脱敏并返回命中的类型。

    调用方靠返回的类型列表来提示用户「检测到手机号，已脱敏」，
    比原来自行比较 masked != original 要准确 —— 后者只能知道「变了」，
    不知道变的是哪一类。
    """
    if not text:
        return text, []

    hits: list[str] = []
    for label, placeholder, pattern in PII_RULES:
        text, count = re.subn(pattern, placeholder, text)
        if count:
            hits.append(label)

    if hits:
        # 只记录命中的类型，绝不把原文（或脱敏后的文本）写进日志
        logger.info("PII 脱敏：命中 %s", "、".join(hits))
    return text, hits


def mask_pii(text: str) -> str:
    """只返回脱敏后的文本（保留旧接口，兼容既有调用方与测试）。"""
    masked, _ = mask_pii_report(text)
    return masked
