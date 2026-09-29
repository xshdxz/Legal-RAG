# AGENTS.md

本文件为 AI 编码代理（以及新加入的开发者）提供本仓库的工作约定。**所有说明均已在本机实测**。

## 1. 项目概览

**Legal RAG Agent（法律问答智能体）**：基于 LangGraph + RAG 的中国法律问答系统，内置《民法典》《公司法》《劳动合同法》《民事诉讼法》等 **14 部**法律法规全文语料（共 **2747 条**法条）。

核心链路：

`Streamlit UI → PII 脱敏 → 语义缓存（仅会话首轮）→ ReAct Agent → super_legal_search 工具 → Query 改写 → BM25 + 向量混合检索 → BGE 重排 → 结构化法条片段 → 带引用回答 → Redis 记忆（带 TTL）`

仓库已 `git init` 并有首个 commit（若需以你自己的身份提交，先 `git config user.name / user.email`）。

## 2. 运行环境（最容易踩坑的地方）

| 项 | 值 |
| --- | --- |
| **正确解释器** | conda 环境 `legal_agent` → `E:\Anaconda\envs\legal_agent\python.exe`（**Python 3.11.16**，依赖齐全） |
| 错误解释器 | 裸 `python` 指向 Anaconda base（Python 3.14），**缺少** langchain / torch / FlagEmbedding / redis / pymupdf / rank_bm25 |
| 控制台代码页 | **936 (GBK)**，由 `src/logging_utils.py` 在导入时重配为 UTF-8 |
| Docker 镜像 | `python:3.11-slim`（**必须与本地一致**：`requirements.txt` 是从 3.11 冻结的，换成 3.10 会因为 numpy / pandas / scipy / scikit-learn / onnxruntime 没有 wheel 而构建失败） |
| 依赖清单 | `requirements.txt` 是 pip freeze 全量快照；**torch 在 `requirements-torch.txt`**（必须从 CPU 源单独装） |

```powershell
conda activate legal_agent                  # 或用上面的全路径解释器
$env:PYTHONPATH = (Get-Location).Path       # test/ 下的脚本已自带 sys.path 处理，其他场景建议设置
$env:PYTHONIOENCODING = 'utf-8'
```

## 3. 目录结构

```
src/                     生产代码（唯一需要维护的代码目录）
  app.py                 Streamlit UI：**历史直接由检查点渲染**（不再维护 session_state 副本）、流式输出、脱敏提示
  agent.py               create_react_agent + Redis 记忆（带 TTL，可降级为进程内）+ AGENT_PROMPT
  retriever.py           混合检索 + BGE 重排（惰性加载）+ 结构化法条片段
  rerank_profiles.py     **零依赖**的重排配置单元：打分查询 + 阈值成对定义，非法组合启动即报错
  tools.py               对外暴露的 LangChain 工具 super_legal_search
  config.py              LLM / Embedding / 向量库工厂（从 paths 取路径，并对外重新导出）
  db_utils.py            建库与体检：按「行首 + 连续条号」切分，写入法名/条号/章节/时效元数据
  semantic_cache.py      语义缓存：TTL + 版本号 + 去重覆盖 + 上限淘汰（判定规则在 cache_policy.py）
  cache_policy.py        **零依赖**的缓存有效性判定（版本一致 + 未过期），便于单测
  logging_utils.py       统一日志出口（UTF-8 安全，LOG_LEVEL 控制级别）
  security.py            PII 脱敏：手机号/身份证/银行卡/邮箱/案号，返回命中类型
  paths.py               **零依赖**的路径常量（分层最底层，便于单测）
  text_utils.py          **零依赖**的中文数字与条号解析
  fusion.py              **轻依赖**的 RRF 融合（只依赖 langchain_core）
  law_names.py           **零依赖**的法名别名识别（简称 → 法名全称）
  memory.py              Redis 连接参数（唯一来源）+ 会话清理（唯一实现）+ 历史压缩（REMOVE_ALL_MESSAGES）
legal_docs/              语料：14 个 .txt 法条全文 + _manifest.json（版本/时效清单）
eval_set.json            评估集：60 题 / 覆盖 11 部法律 / 五类题型（fact 21、reasoning 15、colloquial 11、cross_domain 7、reject 6）
models/                  本地模型：bge-small-zh-v1.5、bge-reranker-base（用 download_models.py 下载）
chroma_db/               向量库（gitignored）；collection legal_docs，2747 条，元数据含 law/article/chapter/status
docs/reports/            评估报告与决策证据的归档（test/ 只放脚本，不放产物；工作缓存不进这里）
docs/archive/            **早期实验代码与草稿**（experiments / stage1_4 / draft_questions.json），
                        只在磁盘上留档、不进版本库；不要在其基础上继续开发
chroma_cache/            语义缓存库（gitignored）
test/
  audit_db.py            向量库体检：条号是否 1..N 连续、有无缺失/重复/缺元数据
  eval_runner.py         分层评估：法律命中 / 引用有据 / 关键词 / 拒答 / 延迟
  bench_retrieval.py     检索耗时基准（分段计时，用于验证优化效果）
  tune_threshold.py      重排阈值校准（跑一次缓存候选，之后调阈值秒出结果；缓存按模式分文件）
  compare_rerank_modes.py **离线**对照两种打分查询（读上面的缓存，秒级、不调模型，含题号一致性校验）
  check_docker_deps.py   构建前预检：固定版本的包在目标 Python 上有没有 wheel
  exp_rerank_query.py    重排打分查询对比实验（需要调模型，每种模式约 6 分钟；结论已定，一般不用再跑）
  verify_claims.py       把「未被支撑的论断」分成真幻觉与专业补充（消费评估报告）
  test_memory.py         验证记忆压缩是否真的替换了历史
  test_auth.py           验证访问口令：未输口令不渲染侧边栏、错口令拒绝、对口令放行
  test_app_smoke.py      Streamlit 页面渲染冒烟（AppTest，无需浏览器；跑完自删测试会话）
  test_retriever.py      检索链路冒烟
  test_run.py            Agent 端到端冒烟（跑完自删测试会话）
  unit/                  **单元测试**（零模型依赖，CI 里跑，秒级完成）
pyproject.toml           ruff 与 pytest 配置
.github/workflows/ci.yml CI：ruff + 语法编译 + 单元测试
download_models.py       下载本地模型（走 hf-mirror 镜像）
rebuild_db.py            重建向量库入口
requirements-torch.txt   torch / torchvision（CPU 源）
requirements-dev.txt     开发依赖（pytest）
environment.yml          conda 环境定义
```

`docs/archive/` 下是**早期实验代码**（被 `.gitignore` 排除、只在磁盘留档），
**不要在其基础上继续开发**；新功能一律进 `src/`。
`docs/reports/` 只放两类东西：① 历史评估报告（`eval_*.json`，改评估口径时用来做离线回归）；
② 决策证据（阈值候选缓存、对照报告）。**可随时重建的工作缓存不要提交**。

## 4. 常用命令

```powershell
streamlit run src/app.py                  # Web UI: http://localhost:8501
python download_models.py                 # 下载 bge 向量/重排模型
python rebuild_db.py                      # 重建向量库（约 2 分钟）
python test/audit_db.py                   # 向量库体检（建库后必须跑）
python test/test_retriever.py             # 只测检索链路
python test/test_run.py                   # Agent 端到端
python test/bench_retrieval.py            # 检索耗时基准（只测检索，不调大模型写答案）
python test/test_memory.py                # 验证记忆压缩是否真的生效
python test/test_auth.py                  # 验证访问口令是否拦得住
python test/test_app_smoke.py             # Streamlit 页面渲染冒烟（--ask 会真实提问一次）
cd test; python eval_runner.py --limit 5  # 评估（可加 --report r.json）
python -m pytest                          # 单元测试（零模型依赖，秒级完成）
python -m ruff check src test             # 静态检查
python test/check_docker_deps.py          # 改 Dockerfile / requirements 后的构建前预检
docker compose up -d --build              # 容器化部署（app:8501 + redis:6379）
```

**两个硬依赖**：① Redis（多轮记忆与历史，未启动会自动降级为进程内记忆并告警）；② `models/` 下的两个 BGE 模型（缺失时 `get_embeddings()` 会给出明确报错）。

## 5. 关键参数

- **LLM**：`deepseek-chat`，`temperature=0.1`，`streaming=True`，`timeout=60`，`max_retries=3`（`LLM_MODEL` / `LLM_BASE_URL` 可覆盖）。
- **检索**（`src/retriever.py`）：`BM25_K=10`（权重 0.4）+ `VECTOR_K=15`（权重 0.6）→ 原句/改写句并行召回 → **RRF 按名次融合**（`RRF_K=60`）→ **精确命中置顶** → **只取前 `RERANK_MAX_CANDIDATES=15` 条**送 BGE 重排 → `SCORE_THRESHOLD` 过滤 → `TOP_K=5`。
  - **精确命中**（`find_exact_articles`）：问题里同时出现「法名 + 条号」（支持「第402条」这种阿拉伯写法）时，直接用元数据 `law`/`article_no` 取回并置顶，**且不受阈值约束**——它是用户点名要的那一条，重排给低分也不能丢。只在两者都识别到时才触发，不影响普通提问。
  - **`SCORE_THRESHOLD=0.30` 的依据**（`test/tune_threshold.py` 实测，27 道标注题；
    现与打分查询**成对**定义在 `src/rerank_profiles.py` 的 `RERANK_PROFILES` 表，改动走那张表）：

    | 阈值 | 空结果题数 | 法律命中率 | 平均返回条数 |
    | --- | --- | --- | --- |
    | 0.02 ~ 0.60 | 0 | 96.3% | 5.00 → 4.48 |
    | 0.70 | 2 | 88.9% | 4.11 |
    | 0.80 | 3 | 85.2% | 3.81 |

    **结论有两点，第二点更重要**：
    1. 阈值在 0.02~0.60 之间基本不起作用（重排归一化分普遍在 0.77 以上），
       所以取安全区中部的 0.30 —— 距崩溃点 0.70 有两倍余量，只是略减噪声。
       **这个旋钮不是瓶颈，别在这里花时间。**
    2. **真正的瓶颈是重排的前 5 名排序**：正确法律 100% 都在那 15 条候选里，
       只是有时排不进前 5。要提升检索质量该动的是排序（换重排模型 / 改用原问题打分 / 提高 TOP_K），而不是阈值。
  - **重排用哪个查询打分**（`RERANK_QUERY`，与阈值成对定义在 `RERANK_PROFILES` 表，默认 `rewritten` —— **这个问题已经用对照实验结案，不要再重复实验**）：

    **结论：保持 `rewritten`。** 早先「original 命中率更高」的观察是**取样偏差**造成的：
    那次 original 跑 55 题、rewritten 只跑 27 题，**两组题不一样，本来就不能比**。
    2026-09-16 用同一批 56 题、指纹校验过缓存、两种模式各跑一次完整候选采集后：

    | 指标（56 题，各自「不产生空结果」的阈值） | rewritten | original |
    | --- | --- | --- |
    | 法律命中 law_hit@5（主指标） | 98.2%（丢 #14） | **100%** |
    | MRR（正确法律的平均排名质量） | **0.9137** | 0.8577 |
    | 逐题名次 | — | 更好 5 题 / **更差 10 题** / 相同 41 题 |
    | 可用阈值区间（空结果=0） | 0.02 ~ 0.50（宽） | **只有 0.02 一个点**，0.10 就开始出空结果 |
    | 平均返回条数（阈值 0.02） | 5.00 | 4.89 |

    **不切换的四条理由**（第一条是决定性的）：
    1. **主指标没有提升空间**：全量 60 题评估里 law_hit 已经是 **100%**、通过率 100%。
       original 就算把检索层的 98.2% 补到 100%，端到端也一分不涨 —— 这是天花板，不是瓶颈。
    2. MRR 明显更差（0.914 → 0.858）：它把**更多题目的正确法律排到了更后面**，
       只修好了 1 道题却让 10 道题变差，片段在 prompt 里的先后顺序也会跟着变。
    3. **阈值安全带从一整段塌缩成一个点**：original 的分数分布整体低一个数量级
       （同一道题 rewritten 最高 0.667 / 中位 0.184，original 最高 0.029 / 中位 0.008），
       只能把 `SCORE_THRESHOLD` 压到 0.02 才不产生空结果。等于把过滤功能废掉，
       换成一个「稍微动一下就崩」的配置。
    4. 换模式必须连带重标定阈值，**同时动两个耦合参数**，风险大于收益。

    `both`（两种查询取平均）也不采纳：实测它排名最好（27 题样本平均名次 1.22 vs rewritten 1.41），
    但代价是重排耗时翻倍（重排约占端到端耗时的一半，P50 11.6s → 约 16s），
    而主指标已在天花板上 —— **为没有可测收益的东西付 50% 延迟，不划算**。

    证据存档：`docs/reports/threshold_cache.original.json`、`threshold_cache.rewritten.json`、
    `docs/reports/rerank_query_compare.md`（含完整对照表，重算不需要再调模型）。

    ⚠️ 遗留的通用教训（仍然有效）：**换打分查询 = 换一套分数标定**。
    任何会改变重排分数分布的改动，都必须重新校准 `SCORE_THRESHOLD`；
    而且**比较两组方案时，样本必须来自同一批题** —— 题集不同，「命中率」的差异可能全部来自题目难度。

    这条规矩**现在由 `src/rerank_profiles.py` 在启动时强制**，不再只靠注释：
    只换 `RERANK_QUERY`、不给重新标定的 `SCORE_THRESHOLD` → 启动直接报错；
    两个都给或只调阈值 → 放行但打「未标定」告警；profile 名写错 → 报错并列出可用项。
    临时实验用 `RERANK_QUERY` / `SCORE_THRESHOLD` 环境变量即可，不必改代码；
    要转正就先 `test/tune_threshold.py` 标定，再往 `RERANK_PROFILES` 表里补条目（含依据）。
  - 为什么要截断：重排是 CPU 上逐条精读，耗时与候选数近似成正比（实测 40 条 19s、21 条 4.5s）。既然只取前 5，就没必要把整张候选表精读一遍。实测平均检索耗时 10.37s → 5.53s，端到端 P50 15.9s → 9.8s，且返回结果不变。
  - 为什么不能直接拼接两路结果：原实现是「原句结果 + 改写句结果」首尾相接，改写句那一路排第 1 的文档名次可能还不如原句那一路排第 25 的；要按名次截断，这种排序是致命的。
- **语义缓存**（`src/semantic_cache.py`）：命中阈值 `0.88`、判重阈值 `0.96`、TTL 30 天、上限 2000 条、版本号 `CACHE_VERSION`。**改了 Prompt / 阈值 / 模型必须改 CACHE_VERSION 或执行 clear_cache()**。
- **记忆压缩**（`src/app.py`）：`MAX_HISTORY_MESSAGES=6` 触发，保留最近 `KEEP_RECENT_MESSAGES=4` 条，其余摘要化。
- **Redis**：连接参数只在 `src/memory.py` 定义 —— `REDIS_HOST`（默认 localhost）、`REDIS_PORT`（6379）、
  `REDIS_DB`（0）、`REDIS_CONNECT_TIMEOUT`（1.0s）、`REDIS_SOCKET_TIMEOUT`（5.0s），
  超时与「不重试」见陷阱 15（不设会冻住页面）。会话 TTL 由 `MEMORY_TTL_MINUTES` 控制，默认 7 天。
- **递归上限**：调用方设置 `recursion_limit: 8`。

## 6. 陷阱与注意事项

1. **用错解释器**：直接 `python xxx.py` 会命中 base 环境的 3.14，报 `ModuleNotFoundError: langchain`。
2. **导入路径**：在仓库根目录执行 `python test/test_xxx.py` 时 `sys.path[0]` 是 `test/`；test 下的脚本已自行插入仓库根目录。`python -m test.xxx` **不可用**——`test` 会被标准库的 `Lib\test` 包遮蔽。
3. **编码**：控制台是 GBK(936)，任何走 `print` 的 emoji 都会抛 `UnicodeEncodeError`。新代码请用 `src.logging_utils.get_logger`（它在导入时把 stdout 重配成 UTF-8），不要直接 print emoji。
4. **建库切分规则不能退回全局正则**：法条边界必须是「行首 + 条号 == 上一条 + 1」。若改回 `re.split(r'(?=第X条)')`，正文里的交叉引用会被当成边界，条文腰斩并错配到被引用条号（历史上民法典第 402 条就是这样丢失的）。
5. **改历史必须用 REMOVE_ALL_MESSAGES**：`messages` 通道是 `add_messages` reducer，`update_state` 传消息是「经过 reducer」而不是覆盖；只传一列新消息只会追加。要整段替换必须带 `RemoveMessage(id=REMOVE_ALL_MESSAGES)`。
6. **重建向量库时不要让其他进程占用它**：Windows 上目录被占用会导致换库失败（脚本会回滚并保留旧库）。重建前请先停掉 Streamlit。
7. **语义缓存只对会话首轮生效**：多轮追问依赖上下文，跨会话复用缓存必然给出错误答案。这个判断在 `app.py`，不要在缓存模块里放开。
8. **保持分层，别把重依赖放回模块顶层**：依赖方向是
   `paths.py / text_utils.py（零依赖）→ fusion.py / db_utils.py（langchain_core）→ config.py（langchain）→ retriever.py（模型）→ agent → app`。
   重依赖（pymupdf / chromadb / torch / FlagEmbedding）一律**在函数内部导入**。
   理由很实际：`import src.db_utils` 曾经会把 chromadb 和 torch 一起拉起来，
   导致「切分算法」这种纯逻辑没法在 CI 里单测。现在 CI 只装 4 个包就能跑完 50 个单测。
9. **UI 占位控件必须写在脸上**：`app.py` 的「🔮 深度思考（未接入）/ 🌐 智能搜索（未接入）」是 `disabled` 的占位控件，未接逻辑
   （底部显示的记忆后端来自 `agent.memory_backend`）。这里走过两段弯路，都记在代码注释里：
   ① 最初是「能点但没有任何逻辑」——开关亮了后台行为却一字未变，**比点不动更糟**；
   ② 改成 `disabled` 后理由只写在 ⓘ 悬浮提示里，不悬停根本看不到，用户只会判断成「坏了」（实测被问到「为什么勾选不了」）。
   **规矩：凡是不可用/未实现的控件，把原因写进标签本身**，别只放 tooltip。
   顺带清掉了与之配套但从未被引用的 `.pill-checkbox` 样式（25 行死代码）——未完成功能的残留要一并清理。
10. **不要把服务裸露到公网**：应用没有内置鉴权，而背后是按量付费的 API。`APP_PASSWORD` 留空 = 不校验（仅限本机）；`docker-compose.yml` 默认只把端口绑到 `127.0.0.1`，要对外必须先设口令再 `APP_BIND=0.0.0.0`。
11. **界面的历史只能有一个来源**：`app.py` 曾经同时维护 `st.session_state.messages` 和 LangGraph 检查点两份历史，
   记忆压缩之后两者必然分叉（后端只剩「摘要 + 最近 4 条」，界面还显示全部），
   用户看到的和模型记得的不是同一回事。现在改为只用 `load_history()` 从检查点渲染，
   代价是每轮多一次 Redis 读（毫秒级），换来的是两边永远一致 —— 顺带把侧边栏标题换成了首轮提问。
12. **评估指标本身也会骗人**：
    - 拒答判定最初用固定短语精确匹配，把「我无法为您起草」这类正确回答判成没拒答。现在用容忍间隔的正则，并且**修改判定规则后要拿历史报告做离线回归**（`eval_report_*.json` 里存着完整回答）。
    - 检索质量以「法律命中」为主指标：同一问题常有多个正确依据，把出题人写的那个条号当唯一答案会让指标虚低。
13. **开启追踪却报 LangSmith 上传失败时，先怀疑代理而不是 key**：
    症状是 `Failed to send compressed multipart ingest ... api.smith.langchain.com`。
    实测（本机开着 Clash Verge）：DNS 被解析成假 IP `198.18.0.42`、TCP 秒连但请求挂死到超时；
    **同一域名直连却只要 0.5~1s 且 6/6 成功** —— 是代理节点访问 LangSmith 不通，不是 key 失效
    （用 `Client().list_projects()` 一测就知道 key 好不好）。
    修法：在 `.env` 里给这几个域名加 `NO_PROXY`（只让它们绕开代理，其余流量不受影响），
    已在 `.env` / `.env.example` 里写好。
    另外注意：追踪上传跑在**后台线程**，它不会阻塞主流程 ——
    评估慢的主因是 CPU 重排（约占一半时间），别把账算到追踪头上。

14. **测试会骗人，而且会污染真实数据**：
    - 界面历史改成「只从检查点渲染」之后 `st.session_state.messages` 就不存在了，
      但 `test_app_smoke.py` 还在读它 —— 测试不是发现了 bug，而是**替一个已经不存在的实现作证**，
      直到它自己 `KeyError` 崩掉才暴露。删掉/改名任何状态、函数或接口之后，**先 grep 一遍测试**。
    - `test_run.py` / `test_app_smoke.py` 每次都新建 `thread_id` 却从不清理，
      而应用侧边栏列出 Redis 里**所有** `checkpoint:*` 会话 —— 跑几轮测试，
      用户真实的历史列表里就多出几条「公司不给我交社保…」，用户会以为是自己问的。
      **测试产生的数据必须由测试自己删掉**（走 `try/finally`，失败路径也要清）。
    - 反过来，**清理逻辑抄成多份同样是坑**：同一段 glob 曾经在 `app.py`、`test_memory.py`、
      `eval_runner.py` 里各写一遍。改约定（例如从 `keys` 换成 `scan_iter`）时漏掉一处，
      那一处就会安静地留下残渣。现在统一在 `src/memory.py`：
      `delete_thread_checkpoints()`（按会话）与 `delete_keys_matching()`（按 glob），界面与各脚本共用。

15. **Redis 掉线会让页面冻住近一分钟 —— 第三方库的默认值要自己设**：
    redis-py 默认**不设任何超时**，失败还在内部反复重试。实测（连一个没人监听的端口）：
    裸 `ping()` 要 **49.3 秒**才报错，只加 `socket_connect_timeout=0.5` 仍有 47 秒
    （超时被内部重试放大了几十倍）；加上 `retry=Retry(NoBackoff(), 0)` 才降到 **1.0 秒**。
    影响不是「慢一点」：界面侧边栏每轮都要 `scan_iter` 列会话，
    Redis 一抽风这一下就把整个 Streamlit 页面冻住，用户以为程序死了。
    现在连接参数统一在 `src/memory.py`：`redis_settings()`（host/port/db）、
    `redis_connection_args()`（超时 + 不重试，界面与检查点共用）、`make_redis_client()`。
    **改 Redis 相关代码时不要绕过这三个函数自己拼连接** —— 绕过就等于把默认值捡回来。
    另外本机对「连接被拒」的 loopback 连接有约 2 秒额外延迟（裸 socket 也复现），
    所以超时不要设得比 1 秒更小。

## 7. 评估与测试

- `python test/audit_db.py`：**建库后必跑**。判定标准是「每部法律条号 1..N 连续、无缺失、无重复、元数据齐全」，而不是「切了多少片」。
- `python test/eval_runner.py`：分层指标 ——
  - 检索层 `law_hit`（主指标，评估集里的 `gold_laws` 是否出现在检索结果中）与 `article_recall`（严格口径，仅参考）；
  - 引用层 `citation_grounding`：回答里引用的《法名》第X条能否在检索结果中找到出处，**必须同时比对法名**，否则把《劳动合同法》某条安到《社会保险法》同号条上也算「有据」；
  - 生成层关键词命中、拒答层、端到端 P50/P90 与工具调用次数；
  - 异常用例单独统计，**不混进分母**（原实现 continue 跳过但分母仍是 30，网络越差数字越低）。
- **改了评估口径之后，先拿 `eval_report_*.json` 里的历史回答做离线回归**，确认新规则对旧数据的判定符合预期，再跑昂贵的全量评估。
- `python -m pytest`：**单元测试**（`test/unit/`）。只覆盖不需要模型、网络与 API Key 的纯逻辑，
   CI 里几秒钟跑完；已把踩过的坑固定成回归用例（法条切分、PII 规则顺序、RRF 排序、记忆裁剪对齐、缓存版本失效）。
- `python test/tune_threshold.py`：**改检索阈值前先跑这个**。它只跑一次重排并把候选缓存到
  `docs/reports/threshold_cache.<打分查询>.json`（**一种模式一个文件**，之前共用一个文件时
  容易出现「当前缓存」与「某模式存档」内容重复、看错对象），之后扫不同阈值是秒级的。
- `python test/compare_rerank_modes.py`：**比较两种打分查询用这个**，不要重跑
  `exp_rerank_query.py`（那要调模型、每种模式约 6 分钟）。它直接读上面两份缓存离线重算，
  秒级出对照表；并且会先校验两组的题号是否一致 —— 题集不同比出来的差异全是题目难度。
- `python test/check_docker_deps.py`：**改 Dockerfile 的 FROM 或动 requirements 之后跑这个**。
  它从 Dockerfile 读出目标 Python 版本，逐个核对 `requirements.txt` 里固定版本的包有没有
  可用 wheel，把「确定装不上」与「需要源码构建」分开报告，避免浪费一次二十分钟的构建。
- `eval_runner.py --judge`：用 LLM 裁判复核拒答判定，并与正则**交叉验证**（实测 5 条 reject 用例一致率 100%）；
  `--judge-faithfulness` 额外评估「结论本身有没有片段支撑」（引用有据只查引用存不存在，这是更进一步的一层）。
  两者默认关闭，因为每条多一次调用。
- **忠实度抓到的真问题，以及一次被证伪的"改进"**：模型会在片段之外补充「法律上正确但没查到」的常识
  （例如上诉逾期后果、申请顺延的条件）。为此 `AGENT_PROMPT` 加了第 6 条，要求这类补充单独成段并标注来源。
  全量复测后 **#28 的忠实度又回到 75%** —— 说明那次"75% → 90%"是**单次波动，不是效果**。
  教训：**不要在 n=1 的观察上改提示词**，改完也要用全量样本复测。
- `python test/verify_claims.py <报告>`：把忠实度报告里的「未被片段支撑的论断」再分成
  **法律上错误（真幻觉）** 与 **正确但未引用（专业补充）**。
  实测 38 条里错误仅 4 条（10.5%）、其余 34 条是正确的专业补充 ——
  **忠实度低不等于幻觉**，两者混在一起会高估风险、也指不出该改哪里。
  注意核查员自己也会误判（实测把「刑事判决上诉期为 10 日」这条正确表述判成了错误），
  「错误!」标记仍需人工过一遍。
- `python test/exp_rerank_query.py`：比较重排打分查询（改写句 / 原问题 / 两者平均）。改排序逻辑前先跑它。
- `python -m ruff check src test`：静态检查。配置在 `pyproject.toml`（忽略了 E501 与 UP031 ——
  全项目统一用 % 格式化，属于有意选择）。
- `test/` 根目录下是**需要模型的手工脚本**（冒烟、体检、评估），不放进 CI。

## 8. 改动指引

- 改检索/重排 → `src/retriever.py`（常量在文件顶部）。
  换重排打分查询 / 调 `SCORE_THRESHOLD` → `src/rerank_profiles.py` 的 `RERANK_PROFILES` 表
  （**先用 `test/tune_threshold.py` 标定**，非法组合会被启动检查拒绝，详见 §5）。
- 改回答风格 / 引用规范 / 安全策略 → `src/agent.py` 的 `AGENT_PROMPT`。引用信息由检索层提供，提示词只要求模型「照抄」。
- 增删语料 → 放进 `legal_docs/` **并在 `legal_docs/_manifest.json` 补一条**（法名/版本/施行日期/status），
  然后 `python rebuild_db.py` **并必须跑** `python test/audit_db.py` 检查条号是否连续。
  语料一旦变化，记得回头核对 `eval_set.json` 的 `gold_laws` —— 新收录的法律可能让某道「拒答题」变成正常可答题。
- 加工具 → `src/tools.py` 用 `@tool` 定义并挂到 `agent.py` 的 tools 列表。
- 改 UI → `src/app.py`（`@st.cache_resource` 缓存的 Agent 与 Redis 客户端在代码变更后需重启 Streamlit）。
- 提交前自检：`python test/audit_db.py` 通过 + `python test/test_retriever.py` 能返回带《法名》+ 条号的片段。
