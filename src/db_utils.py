r"""
建库工具：把 legal_docs/ 下的法律原文解析成「一条法条 = 一条向量记录」。

v2 解析策略（重写原因）：
  1. 法律文本有强结构先验：正式条文独占一行且位于行首，编号从「第一条」严格连续递增。
     实测本仓库 14 部法律全部满足「行首编号 1..N 严格连续」。
  2. 所以切分依据是「行首 + 编号 == 上一条编号 + 1」，
     而不是「文本中任意位置出现的 第X条」。
     旧实现先用 re.sub(r"\s+", " ") 把换行折叠掉，再用 re.split(r"(?=第X条)") 全局切分，
     等于主动丢掉了最可靠的边界信号，于是把正文里的交叉引用
     （例如「第四百零二条 以本法第三百九十五条…」中的「第三百九十五条」）
     也当成了条文边界：条文被腰斩，后半截被挂到被引用的条号上，
     条头又因为长度不足 15 字被丢弃 —— 结果就是引用错法条。
  3. 每条记录带 法名 / 条号 / 章节 / 时效 元数据，检索结果可以直接生成
     不需要模型猜测的准确引用，并能在法律已被修订时给出提示。
"""
from __future__ import annotations

import gc
import glob
import json
import os
import re
import shutil
from typing import Any

# 重依赖一律改成局部导入：pymupdf 只在解析 PDF 时用，chromadb 与向量模型更重
# （chromadb 会拉进一整套 Rust 绑定，模型要 torch）。
# 本模块最核心的 parse_articles 其实是纯文本处理，把它做成「可被单测」
# 才是关键 —— 而 CI 里装不起也跑不动这些模型。
# 于是模块级只保留 langchain_core 这种轻依赖。
from langchain_core.documents import Document

from src.paths import COLLECTION_NAME, LEGAL_DOCS_DIR, VECTOR_DB_DIR
from src.text_utils import CN_NUM as _CN_NUM
from src.text_utils import cn_to_int

# ------------------------------------------------------------------ 常量与正则

# 行首条文，例如「　　第四百零二条 以本法…」。负向断言避免把「第六十三条之一」截成「第六十三条」
ARTICLE_RE = re.compile(r"^[\s\u3000]*第([" + _CN_NUM + r"]+)条(?!之)")
# 行首标题，例如「第一编 总　则」「第一分编 通则」「第一章 基本规定」「第三节 期间计算」
# 注意「分编」要排在「编」前面，否则 "第一分编" 会被当成普通正文
HEADING_RE = re.compile(r"^[\s\u3000]*第([" + _CN_NUM + r"]+)(分编|编|章|节)[\s\u3000]*(.*)$")
# 标题层级由粗到细，用于在切换章节时清掉更细的层级
HEADING_LEVELS = ("编", "分编", "章", "节")
# 兜底切分：仅当整篇文本没有换行结构时启用（例如某些 PDF 抽取结果是一整行）
FALLBACK_RE = re.compile(r"(?<=[。！？；])\s*(?=第[" + _CN_NUM + r"]+条)")
# 法名识别：文件名兜底时用来判断像不像一部法律的标题
_TITLE_TAILS = ("法典", "法", "条例", "规定", "解释", "宪法", "通则", "办法")
# 语料清单：记录每部法律的版本与时效，放在 legal_docs/ 下
MANIFEST_NAME = "_manifest.json"

# ------------------------------------------------------------------ 基础工具
# 说明：cn_to_int 已抽到 src/text_utils.py（零依赖，便于单测与复用），
# 这里重新导出是为了不破坏既有调用方（from src.db_utils import cn_to_int）。
__all__ = ["cn_to_int", "read_text", "read_pdf", "detect_law_title",
           "parse_articles", "parse_articles_fallback", "load_manifest",
           "load_documents", "rebuild_database", "audit_database", "MANIFEST_NAME"]


def read_text(path: str) -> str:
    """读取法律原文：优先 UTF-8，失败回退 GBK。

    实测本仓库 9 个文件里 8 个是 GBK、1 个（民法典.txt）是 UTF-8，
    所以这个回退不是「防御性代码」，而是必须的。
    """
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(path, encoding="gbk") as f:
            return f.read()


def read_pdf(path: str) -> str:
    """用 PyMuPDF 抽取 PDF 文本，对中文法律 PDF 比较友好。"""
    try:                     # PyMuPDF 新版去掉了 fitz 别名，这里做兼容
        import pymupdf
    except ImportError:      # pragma: no cover - 老版本
        import fitz as pymupdf

    text = ""
    doc = pymupdf.open(path)
    try:
        for page in doc:
            text += page.get_text("text") + "\n"
    finally:
        doc.close()
    return text


def detect_law_title(text: str, file_name: str) -> str:
    """识别法名：优先取正文开头的标题行，取不到就用文件名去掉日期后缀。"""
    for line in text.split("\n")[:8]:
        line = line.strip().strip("\u3000")
        if not line or line.startswith("第"):
            continue
        if len(line) <= 40 and line.endswith(_TITLE_TAILS):
            return line
    stem = os.path.splitext(file_name)[0]
    return re.sub(r"_\d{8}$", "", stem)


# ------------------------------------------------------------------ 核心解析
def parse_articles(text: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """把一部法律的原文切分成条文列表。

    返回 (articles, report)：
        articles: [{"article": "第四百零二条", "article_no": 402, "chapter": "...", "content": "..."}]
        report:   解析统计，用于建库时打印与审计
    """
    articles: list[dict[str, Any]] = []
    suspicious: list[str] = []      # 行首出现但不是「上一条+1」的行（正文交叉引用跨行等情况）
    headings: dict[str, str] = {}   # 当前生效的 编/章/节
    current: dict[str, Any] | None = None
    expected = 1

    def flush() -> None:
        if current is None:
            return
        body = " ".join(line.strip() for line in current["lines"] if line.strip())
        body = re.sub(r"[\s\u3000]+", " ", body).strip()
        # 清掉原文里的页码残留（例如「－6－」），否则会污染最后一条法条的向量
        body = re.sub(r"[\uFF0D\u2010-\u2015]\s*\d{1,3}\s*[\uFF0D\u2010-\u2015]", " ", body)
        body = re.sub(r"\s{2,}", " ", body).strip()
        if body:
            current["content"] = body
            articles.append({k: v for k, v in current.items() if k != "lines"})

    for raw_line in text.split("\n"):
        head = ARTICLE_RE.match(raw_line)
        if head:
            number = cn_to_int(head.group(1))
            if number == expected:
                flush()
                current = {
                    "article": "第" + head.group(1) + "条",
                    "article_no": number,
                    "chapter": " / ".join(headings[level] for level in HEADING_LEVELS if level in headings),
                    "lines": [raw_line],
                }
                expected += 1
                continue
            # 编号对不上 → 这是正文（例如某段以「第三百九十五条…」开头），不是新条文
            suspicious.append(raw_line.strip()[:40])
        else:
            heading = HEADING_RE.match(raw_line)
            if heading:
                level = heading.group(2)                      # 编 / 分编 / 章 / 节
                # 只保留「当前生效」的各级标题，而不是把所有出现过的标题都堆起来
                name = re.sub(r"[\s\u3000]+", "", heading.group(3)).strip()
                headings[level] = "第" + heading.group(1) + level + (" " + name if name else "")
                for deeper in HEADING_LEVELS[HEADING_LEVELS.index(level) + 1:]:
                    headings.pop(deeper, None)
                # 标题行不是法条正文。必须 continue，否则它会被追加到上一条法条末尾
                # （实测症状：社会保险法第八十三条的正文后面挂着「第十一章 法律责任」）。
                continue
        if current is not None:
            current["lines"].append(raw_line)

    flush()
    report = {
        "articles": len(articles),
        "first": articles[0]["article_no"] if articles else 0,
        "last": articles[-1]["article_no"] if articles else 0,
        "suspicious": suspicious,
        "sequential": [a["article_no"] for a in articles] == list(range(1, len(articles) + 1)),
    }
    return articles, report


def parse_articles_fallback(text: str) -> list[dict[str, Any]]:
    """兜底解析：文本没有换行结构时，按「句末标点后的 第X条」粗略切分。

    只在 parse_articles 一条都切不出来时使用，并会在报告中标注，避免静默降级。
    """
    flat = re.sub(r"\s+", " ", text)
    pieces = [p.strip() for p in FALLBACK_RE.split(flat) if p.strip()]
    out = []
    for piece in pieces:
        m = ARTICLE_RE.match(piece)
        if not m:
            continue
        out.append({
            "article": "第" + m.group(1) + "条",
            "article_no": cn_to_int(m.group(1)),
            "chapter": "",
            "content": piece,
        })
    return out


# ------------------------------------------------------------------ 语料装载
def load_manifest(docs_dir: str) -> dict[str, dict]:
    """读取 legal_docs/_manifest.json 里的版本与时效信息。

    清单是可选的：读不到就返回空 dict，建库照常进行（只是少了时效元数据），
    这样新增语料时不会因为忘了写清单而卡住建库流程。
    """
    path = os.path.join(docs_dir, MANIFEST_NAME)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            return (json.load(handle) or {}).get("files", {}) or {}
    except Exception as exc:                       # noqa: BLE001
        print("  [警告] 语料清单解析失败，本次将不带时效元数据: " + str(exc))
        return {}


def load_documents(docs_dir: str | None = None) -> tuple[list[Document], dict[str, Any]]:
    """遍历 legal_docs/，返回可直接写入向量库的 Document 列表与逐文件报告。"""
    docs_dir = docs_dir or LEGAL_DOCS_DIR
    paths: list[str] = []
    for pattern in ("*.txt", "*.pdf"):
        paths.extend(sorted(glob.glob(os.path.join(docs_dir, pattern))))

    manifest = load_manifest(docs_dir)
    documents: list[Document] = []
    report: dict[str, Any] = {}

    for path in paths:
        file_name = os.path.basename(path)
        try:
            text = read_pdf(path) if path.lower().endswith(".pdf") else read_text(path)
        except Exception as exc:                       # noqa: BLE001 - 单个文件失败不该中断建库
            report[file_name] = {"error": str(exc)}
            print("  [跳过] 读取失败: " + file_name + " -> " + str(exc))
            continue

        if not text.strip():
            report[file_name] = {"error": "empty"}
            print("  [跳过] 内容为空: " + file_name)
            continue

        # 法名优先取清单（人工确认过的），没有清单条目时再从未知文本里猜
        spec = manifest.get(file_name, {})
        law = spec.get("law") or detect_law_title(text, file_name)
        articles, info = parse_articles(text)
        # 兜底判据不能只看「切出 0 条」：整篇挤成一行时（某些 PDF 抽取结果），
        # 行首切分仍会切出开头那一条 —— 于是不返回空、兜底永远不触发，
        # 结果是把整部法律塞进一条向量记录里，而且悄无声息。
        # 这里用「文中条号出现次数」与「实际切出条数」做比值体检：
        # 正文里的交叉引用会让前者略大于后者（实测 14 部真实语料比值在 1.00~1.14），
        # 一旦超过 2 就说明切分明显失败了。
        article_hits = len(re.findall(r"第[" + _CN_NUM + r"]+条", text))
        if not articles or (article_hits >= 5 and len(articles) * 2 < article_hits):
            articles = parse_articles_fallback(text)
            info["fallback"] = True
            print("  [警告] " + file_name + " 条号出现 " + str(article_hits)
                  + " 次却只切出 " + str(len(articles)) + " 条，已启用兜底切分，请人工抽查。")

        for art in articles:
            documents.append(Document(
                page_content=art["content"],
                metadata={
                    "source": file_name,          # 兼容旧数据：仍然保留文件名
                    "law": law,                   # 法名，用于生成准确引用
                    "article": art["article"],    # 中文条号，如「第四百零二条」
                    "article_no": art["article_no"],  # 阿拉伯条号，便于过滤/统计
                    "chapter": art["chapter"],    # 章节路径，如「第二编 物权 / 第十七章 抵押权」
                    # 时效字段：status 不是 effective 时，检索结果会提示「可能已被修订」
                    "version_date": spec.get("version_date", ""),
                    "effective_date": spec.get("effective_date", ""),
                    "status": spec.get("status", "unknown"),
                    "issuer": spec.get("issuer", ""),
                },
            ))

        info["law"] = law
        info["in_manifest"] = bool(spec)
        report[file_name] = info

    return documents, report


# ------------------------------------------------------------------ 建库
def _build_vectorstore(documents: list[Document], target_dir: str) -> int:
    """在独立作用域里建库，返回实际写入条数。

    作用域很关键：函数返回后就不再有任何变量引用这个 Chroma 客户端，
    Windows 才能释放它打开的 sqlite / 索引文件句柄。
    （上一版把 del 写在辅助函数里是无效的 —— 那只删掉了参数名，
     调用方仍然持有对象，句柄照样不释放。）
    """
    # 局部导入：chromadb 与向量模型都只在真正建库时才需要，见文件头说明
    from langchain_chroma import Chroma

    from src.config import get_embeddings

    store = Chroma.from_documents(
        documents=documents,
        embedding=get_embeddings(),
        persist_directory=target_dir,
        collection_name=COLLECTION_NAME,
    )
    count = store._collection.count()
    try:
        from chromadb.api.client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception as exc:                       # noqa: BLE001
        print("  [警告] 清理 Chroma 客户端缓存失败: " + str(exc))
    del store
    gc.collect()
    return count


def rebuild_database(docs_dir: str | None = None, db_dir: str | None = None) -> dict[str, Any]:
    """全量重建向量库。

    与旧实现的区别：先建到临时目录，成功后再整体替换，失败则保留旧库，
    不会出现「删了旧库、新库又没建成」的空窗。
    """
    db_dir = db_dir or VECTOR_DB_DIR
    docs_dir = docs_dir or LEGAL_DOCS_DIR

    print("=" * 78)
    print("开始重建法律知识库")
    print("  语料目录: " + docs_dir)
    print("  目标目录: " + db_dir)
    print("=" * 78)

    if not os.path.isdir(docs_dir):
        raise FileNotFoundError("语料目录不存在: " + docs_dir)

    documents, report = load_documents(docs_dir)
    print()
    for file_name, info in report.items():
        if "error" in info:
            print("  " + file_name + " -> " + info["error"])
            continue
        flag = "" if info["sequential"] else "  <-- 条号不连续，请检查!"
        extra = "  兜底切分" if info.get("fallback") else ""
        print("  " + file_name + " -> " + str(info["articles"]) + " 条，条号 "
              + str(info["first"]) + ".." + str(info["last"]) + flag + extra)
        for line in info["suspicious"][:3]:
            print("       [正文中的引用，未作为条文边界] " + line)

    if not documents:
        raise RuntimeError("没有解析到任何法条，已中止重建（旧库未被破坏）。")

    total = len(documents)
    print()
    print("共 " + str(total) + " 条法条，开始向量化（首次会加载本地 embedding 模型）...")

    # 1) 先建到临时目录：中途失败也不会动到正在用的旧库
    tmp_dir = db_dir + ".tmp"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    stored = _build_vectorstore(documents, tmp_dir)
    if stored != total:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError("写入数量不一致：期望 " + str(total) + "，实际 " + str(stored) + "，已保留旧库。")

    # 2) 换库：旧库改名让位 -> 新库复制过去 -> 删掉临时目录。
    #    全程不重命名「本进程正在使用」的目录，这正是上一版在 Windows 上
    #    报 WinError 5（拒绝访问）的原因。
    backup_dir = db_dir + ".bak"
    if os.path.exists(backup_dir):
        shutil.rmtree(backup_dir, ignore_errors=True)
    try:
        if os.path.exists(db_dir):
            os.rename(db_dir, backup_dir)
            print("旧库已备份到: " + backup_dir)
        shutil.copytree(tmp_dir, db_dir)
    except OSError as exc:
        # 最常见的原因：Streamlit / 其他进程还开着旧库，导致目录被占用
        if not os.path.exists(db_dir) and os.path.exists(backup_dir):
            os.rename(backup_dir, db_dir)
            print("[回滚] 换库失败，已恢复旧库。")
        raise RuntimeError(
            "换库失败（" + str(exc) + "）。请先停止正在运行的 Streamlit / 其他使用向量库的进程，再重试。"
        ) from exc
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print("[完成] 知识库重建成功，共 " + str(stored) + " 条法条。")
    print("       旧库备份: " + backup_dir + "（确认无误后可自行删除）")
    return {"documents": stored, "report": report}


# ------------------------------------------------------------------ 审计
def audit_database(db_dir: str | None = None) -> dict[str, Any]:
    """审计向量库：逐法检查条号是否 1..N 连续、是否有重复或缺失元数据。

    这是判断「建库是否真的正确」的唯一可信手段，可用 scripts/audit_db.py 直接运行。
    """
    # 局部导入：审计同样要向量库与模型，但那是运行期才需要的东西
    from langchain_chroma import Chroma

    from src.config import get_embeddings

    db_dir = db_dir or VECTOR_DB_DIR
    store = Chroma(
        persist_directory=db_dir,
        embedding_function=get_embeddings(),
        collection_name=COLLECTION_NAME,
    )
    data = store.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    by_law: dict[str, dict[str, Any]] = {}
    no_meta = 0
    for meta in metadatas:
        if not meta or "article_no" not in meta:
            no_meta += 1
            continue
        key = meta.get("law") or meta.get("source") or "未知"
        item = by_law.setdefault(key, {"numbers": [], "duplicates": [], "sources": set()})
        item["numbers"].append(int(meta["article_no"]))
        item["sources"].add(meta.get("source", ""))

    summary: dict[str, Any] = {}
    total_missing = 0
    total_dup = 0
    for law, item in sorted(by_law.items()):
        numbers = sorted(item["numbers"])
        gaps = [n for n in range(1, max(numbers) + 1) if n not in set(numbers)]
        dups = sorted({n for n in numbers if numbers.count(n) > 1})
        total_missing += len(gaps)
        total_dup += len(dups)
        summary[law] = {
            "chunks": len(numbers),
            "range": (numbers[0], numbers[-1]),
            "missing": gaps,
            "duplicates": dups,
            "sources": sorted(s for s in item["sources"] if s),
        }

    return {
        "total_chunks": len(metadatas),
        "without_metadata": no_meta,
        "laws": summary,
        "missing_total": total_missing,
        "duplicate_total": total_dup,
        "ok": total_missing == 0 and total_dup == 0 and no_meta == 0,
    }
