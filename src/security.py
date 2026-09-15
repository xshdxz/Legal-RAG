import re

def mask_pii(text: str) -> str:
    """
    对输入的文本进行敏感信息脱敏。
    目前支持：中国大陆手机号、18位身份证号、银行卡号。
    """
    if not text:
        return text

    original_text = text

    # 1. 脱敏手机号（中国大陆：1开头的11位数字）
    text = re.sub(r'(?<!\d)1[3-9]\d{9}(?!\d)', '<PHONE>', text)

    # 2. 脱敏身份证号（18位，最后一位可能是X）
    text = re.sub(r'(?<!\d)\d{17}[\dXx](?!\d)', '<ID_CARD>', text)

    # 3. 脱敏银行卡号（16-19位纯数字）
    text = re.sub(r'(?<!\d)\d{16,19}(?!\d)', '<BANK_CARD>', text)

    if text != original_text:
        print("  🛡️ [安全护栏] 检测到敏感信息，已自动脱敏。")

    return text