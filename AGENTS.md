# AGENTS.md

本文件为 AI 编码代理及维护者提供本仓库的工程约定与红线，所有说明均基于本机实测。

## 1. 项目概览

**Legal RAG Agent（法律问答智能体）**：基于 LangChain `create_agent`（LangGraph）+ 混合 RAG 的中国法律问答系统，内置《民法典》《公司法》《劳动合同法》《民事诉讼法》等 **14 部**法律法规全文（**2747 条**法条）。

核心链路：
`Streamlit UI → PII 脱敏 → 首轮语义缓存（余弦空间 + 条号防串）→ ReAct Agent → super_legal_search → Query 改写 → BM25 + 向量双路并行召回 → RRF 融合 → 元数据精确命中置顶 → BGE 重排 → 结构化法条片段 → 带引用回答 → Redis 记忆（带 TTL，可降级进程内）`

## 2. 运行环境

| 项 | 值 |
| --- | --- |
| **正确解释器** | 项目虚拟环境 `.venv\Scripts\python.exe`（**Python 3.11.18**）或 conda 环境 `legal_agent`（Python 3.11.16） |
| 错误解释器 | 裸 `python` 可能指向 base（Python 3.14），缺少 `langchain` / `torch` / `FlagEmbedding` 等依赖 |
| 控制台编码 | Windows 默认 **936 (GBK)**，`src/logging_utils.py` 导入时自动重配为 UTF-8 |
| Docker 镜像 | `python:3.11-slim`（必须与 `requirements.txt` 的 3.11 一致，否则部分科学计算包无 wheel）；全部依赖统一收口在 `requirements.txt`（顶部通过 `--extra-index-url` 固定 CPU 版 `torch`） |

```powershell
.venv\Scripts\Activate.ps1   # 或使用 .venv\Scripts\python.exe / conda activate legal_agent
```

## 3. 目录结构

```
src/                         核心生产代码（严禁破坏底层零/轻依赖分层）
  paths.py                   零依赖：项目路径与集合名常量
  text_utils.py              零依赖：中文数字与条号解析
  law_names.py               零依赖：法名别名识别
  prompts.py                 零依赖：系统提示词 AGENT_PROMPT
  cache_policy.py            零依赖：缓存有效性判定 + 跨条号防串缓存（is_compatible_query）
  rerank_profiles.py         零依赖：重排打分查询与阈值耦合表（非法组合启动即报错）
  logging_utils.py           零依赖：UTF-8 安全日志出口
  security.py                零依赖：五类 PII 正则脱敏
  fusion.py                  轻依赖：RRF 名次融合与去重键（仅 langchain_core）
  db_utils.py                建库与审计（行首+连续条号切分；pymupdf/chroma 惰性导入）
  config.py                  LLM / Embedding / 向量库工厂
  retriever.py               混合检索 + 精确命中 + BGE 重排（惰性加载）+ 结构化片段
  tools.py                   对外工具 super_legal_search
  memory.py                  Redis 参数唯一来源 + 会话清理 + 历史压缩（REMOVE_ALL_MESSAGES）
  agent.py                   create_agent + Redis/进程内检查点降级 + 重导出 AGENT_PROMPT
  semantic_cache.py          余弦语义缓存：TTL + 版本号 + 去重覆盖 + 上限淘汰
  healthcheck.py             健康检查（Redis 掉线报 degraded 并返回 0）
  app.py                     Streamlit UI：历史直接由检查点渲染、流式输出
scripts/                     建库、下载模型、体检、Docker 预检、评估与阈值校准脚本
  download_models.py         下载本地 BGE 模型（走 hf-mirror）
  rebuild_db.py              重建本地 Chroma 向量库
  audit_db.py                向量库体检（条号 1..N 连续性/元数据完整性）
  check_docker_deps.py       Dockerfile / requirements 变更后的 wheel 预检
  eval_runner.py             分层评估（支持 --eval-set / --judge / --judge-faithfulness）
  verify_claims.py           将未被片段支撑的论断区分为真幻觉与专业补充
  bench_retrieval.py         检索分段耗时基准
  tune_threshold.py          重排阈值离线校准（结果缓存到 eval/threshold_cache.<query>.json）
tests/
  unit/                      零重依赖单元测试（CI 自动执行，秒级完成）
  integration/               依赖模型/Redis/API Key 的冒烟与端到端测试（test_app_smoke/memory/retriever/run）
eval/                        评估数据集（eval_set.json）与 60 题基线报告（baseline_60q.json）
legal_docs/                  14 部法律全文 + _manifest.json（版本与时效元数据）
models/                      本地 BGE 模型目录（gitignored）
chroma_db/ / chroma_cache/   向量库与语义缓存库目录（gitignored，单副本独占）
```

## 4. 常用命令

```powershell
streamlit run src/app.py                          # Web UI: http://localhost:8501
python src/healthcheck.py                         # 轻量健康检查（0=healthy/degraded, 1=unhealthy, 2=脚本异常）
python src/healthcheck.py --deep --json           # 深度检查（加载向量库核对条数）
python scripts/download_models.py                 # 下载本地模型
python scripts/rebuild_db.py                      # 重建向量库（先停掉 Streamlit）
python scripts/audit_db.py                        # 向量库体检（建库后必跑）
python scripts/check_docker_deps.py               # 构建前检查依赖 wheel
python scripts/eval_runner.py --limit 5           # 分层评估（--eval-set 可换题集）
python scripts/bench_retrieval.py                 # 检索耗时基准
python tests/integration/test_retriever.py        # 检索冒烟
python tests/integration/test_run.py              # Agent 端到端冒烟
python tests/integration/test_memory.py           # 验证记忆压缩是否真正替换历史
python tests/integration/test_app_smoke.py        # Streamlit 页面渲染冒烟（--ask 真实提问）
python -m pytest                                  # 单元测试（tests/unit/，秒级完成）
python -m ruff check src tests scripts            # 静态检查
docker compose up -d --build                      # 启动容器（app:8501 + redis:6379）
```

- **Redis 掉线语义**：健康检查将 Redis 不可用判为 `degraded`（退出码仍为 `0`），防止编排器反复重启可用容器。
- **禁止 `--scale app=2`**：`chroma_db/` 与 `chroma_cache/` 为目录挂载的单副本本地库，多实例并发写入会导致目录锁与索引损坏。

## 5. 关键参数

- **LLM**：`deepseek-chat`，`temperature=0.1`，`streaming=True`，`timeout=60`，`max_retries=3`（`LLM_MODEL` / `LLM_BASE_URL` 可覆盖）。
- **检索与重排**（`src/retriever.py` + `src/rerank_profiles.py`）：
  - `BM25_K=10`（0.4）+ `VECTOR_K=15`（0.6）→ 原句/改写句双路并行召回 → RRF 融合（`RRF_K=60`）→ 精确命中置顶 → 截断前 `RERANK_MAX_CANDIDATES=15` 送 BGE 重排 → 阈值过滤 → `TOP_K=5`。
  - **打分查询与阈值耦合**：`RERANK_QUERY="rewritten"` 与 `SCORE_THRESHOLD=0.30` 成对定义在 `RERANK_PROFILES`（对照实验已结案，`original` 分数低一个数量级、`both` 延迟翻倍且主指标无提升）。`get_rerank_profile()` 启动时强制校验：只换 `RERANK_QUERY` 不给新阈值直接报错。
  - **精确命中**：同时识别到法名与条号时走元数据精确取回并置顶，不受阈值约束。
- **语义缓存**（`src/semantic_cache.py` + `src/cache_policy.py`）：
  - 使用显式 `{"hnsw:space": "cosine"}` 的 `semantic_cache_cosine` 集合（不复用旧 L2 集合），命中阈值 `0.88`、判重阈值 `0.94`、跨条号一致性防串缓存（`is_compatible_query`）、TTL 30 天、上限 2000 条、默认 `CACHE_VERSION="v3"`。
  - **改动 Prompt / 检索阈值 / 嵌入模型 / 距离空间后，必须递增 `CACHE_VERSION` 或调用 `clear_cache()`。**
- **记忆与递归上限**：`MAX_HISTORY_MESSAGES=6` 触发压缩，保留尾部从 `HumanMessage` 对齐的 `KEEP_RECENT_MESSAGES=4` 条；Redis TTL 默认 7 天（`MEMORY_TTL_MINUTES`），`recursion_limit=8`。

## 6. 核心陷阱与工程纪律

1. **依赖分层（CI 秒跑的前提）**：CI（`.github/workflows/ci.yml`）只装 `ruff pytest langchain-core langgraph`。纯逻辑必须留在零/轻依赖模块（如 `prompts.py`、`cache_policy.py`、`rerank_profiles.py`、`fusion.py`），重依赖（`torch`、`FlagEmbedding`、`chromadb`、`pymupdf`、`dotenv`）严禁在共享单测路径的顶层强依赖导入。
2. **UTF-8 日志纪律**：不要在生产代码里直接 `print` emoji（GBK 控制台会抛 `UnicodeEncodeError`）；统一用 `src.logging_utils.get_logger`，且日志只记类型/长度，严禁打印用户未脱敏原文。
3. **法条切分规则不可退回全局正则**：`db_utils.parse_articles` 必须按「行首 + 条号连续递增」切分，否则正文交叉引用会腰斩条文并丢失法条。
4. **Windows 重建向量库前先停 Streamlit**：目录被占用会导致换库失败（脚本会回滚旧库）。
5. **改历史必须带 `REMOVE_ALL_MESSAGES`**：LangGraph `messages` 使用 `add_messages` reducer，不带哨兵只会追加而非替换。
6. **唯一历史来源 & 语义缓存范围**：`app.py` 只从检查点渲染历史，不再维护 `session_state.messages`；语义缓存仅对会话首轮生效，多轮追问禁止查缓存。
7. **Redis 参数唯一来源**：连接参数、1s 建连超时与 `Retry(NoBackoff(), 0)` 不重试策略统一在 `src/memory.py`，任何地方（包括 `docker-compose.yml` 环境变量）都不得绕过，否则 Redis 掉线会冻住页面近 50 秒。
8. **Agent 节点名约定**：项目已迁移至 `langchain.agents.create_agent`（`system_prompt=`），其模型节点名为 `"model"`（旧 `create_react_agent` 为 `"agent"`），流式输出过滤必须兼容 `"model"`。
9. **UI 占位控件 & 公网安全**：不可用的 UI 控件必须把原因写进标签本身；应用无内置鉴权，默认仅绑定 `127.0.0.1` 本机使用，对外暴露前需在外层反向代理配置鉴权与限流。
10. **测试数据自清理 & LangSmith 代理**：集成测试与评估脚本新建的 Redis `thread_id` 必须在 `try/finally` 中复用 `src.memory.delete_thread_checkpoints()` 清理；开启 LangSmith 若遇上传超时，在 `.env` 配置 `NO_PROXY` 让其绕开本地代理。

## 7. 改动与提交前自检

- 增删 `legal_docs/` 语料需同步更新 `legal_docs/_manifest.json`，运行 `python scripts/rebuild_db.py` 与 `python scripts/audit_db.py`，并核对 `eval/eval_set.json` 的 `gold_laws`。
- 调整 `AGENT_PROMPT` → `src/prompts.py`；调整检索/重排耦合参数 → `src/rerank_profiles.py`（先用 `scripts/tune_threshold.py` 标定）。
- 提交前自检：`python -m ruff check src tests scripts`、`python -m pytest`、并按改动范围运行 `scripts/audit_db.py` 或 `tests/integration/test_app_smoke.py`。
