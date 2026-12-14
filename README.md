# ⚖️ Legal RAG Agent (法律问答智能体)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LangChain](https://img.shields.io/badge/LangChain-v1.x-green)
![LangGraph](https://img.shields.io/badge/LangGraph-v1.x-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![Docker](https://img.shields.io/badge/Deploy-Docker-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)

一个基于 **LangGraph + RAG（检索增强生成）** 技术构建的法律问答系统。内置《民法典》《公司法》《劳动合同法》《民事诉讼法》《社会保险法》等 **14 部法律法规全文（2747 条法条）**。具备 **多轮对话记忆、混合检索、精确条号检索、重排序、语义缓存、引用溯源、PII 脱敏及幻觉防御** 等能力。

> 问「民法典第 402 条怎么规定的」时走的是**元数据精确检索**（我们建库时把法名、条号、章节写进了每条记录的元数据），
> 而不是让向量相似度去猜一个精确的条号。

## 📊 核心评估指标 (Evaluation Metrics)

在 **60 道黄金测试用例**（覆盖 11 部法律：事实类 21 / 口语化 11 / 复杂推理 15 / 跨领域 7 / 拒答防御 6）上的实测结果（报告存档：`eval/baseline_60q.json`），复现方式：`python scripts/eval_runner.py --judge --judge-faithfulness --report eval_report.json`。

| 指标 | 数值 | 含义 |
| --- | --- | --- |
| 综合通过率 | **100% (59/59)** | 分母只算真正跑完的用例；1 条口语化用例因网络超时计为 `skipped`，不再稀释准确率 |
| 检索层法律命中率 | **100%** | 该题「应该用到的法律」是否出现在检索结果里（主指标，见 `eval/eval_set.json` 的 `gold_laws`） |
| 引用有据率 | **95.9%** | 回答里引用的《法名》第 X 条，能否在本轮检索结果中找到出处 —— 衡量有没有编造引用 |
| 检索层条号严格命中 | 66.7% | 仅统计评估集标注了**具体条号**的题目（次要参考指标） |
| 忠实度（LLM 裁判离线复核） | **98.8%** | 回答论断有检索片段支撑的比例（单题达标率 98.1%，`--judge-faithfulness` 离线复核） |
| 端到端延迟 P50 / P90 | **11.62s / 15.37s** | 其中检索占 4–8s（RRF 截断优化前为 10–20s），其余为大模型生成 |
| 平均工具调用次数 | 0.97 次 | ReAct 基本一轮检索即可作答 |

分类型通过率：事实 21/21、口语化 10/10（另 1 条网络超时跳过）、推理 15/15、跨领域 7/7、拒答 6/6。

> **关于"幻觉"的一个实测结论**：在 60 题基线（`eval/baseline_60q.json`）忠实度达 **98.8%**；此前早期 30 题忠实度核查（当时为 87.4%）中，用 LLM 裁判逐条核查「未被检索片段支撑的论断」发现，
> 38 条里有 34 条**法律上是正确的**（属于专业补充），只有 4 条存疑 ——
> 也就是说**忠实度指标低估了可靠性**：它只问「有没有依据」，不问「对不对」。
> 工具：`python scripts/verify_claims.py eval/baseline_60q.json`。
>
> 关于这组通过率的三点说明（**不要当成生产环境的准确率**）：
> 1. 样本规模为 60 条，且判分以「关键词命中 + 引用有据」为主，口径仍偏宽松；
> 2. 旧版 README 的「96.7% / P50 2.55s」来自「命中任意一个关键词即算通过」的评分脚本，延迟也没算上检索与重排，实测无法复现；
> 3. 评估框架本身出过两次错（拒答判定用固定短语漏检、评估会话记忆跨轮污染导致指标虚高），修好后才是现在这组数字。详见 `AGENTS.md` 第 6 节。

## 🏗️ 系统架构 (Architecture)

```mermaid
graph TD
    User[用户提问] --> UI[Streamlit UI]
    UI --> PII[PII 脱敏 安全护栏]
    PII --> Cache{语义缓存 Semantic Cache}
    Cache -- 命中 --> UI
    Cache -- 未命中 --> Agent[LangGraph Agent]
    
    Agent --> Tool[super_legal_search 工具]
    Tool --> Rewrite[Query 改写 LLM]
    Rewrite --> Hybrid[混合检索 EnsembleRetriever]
    
    Hybrid --> BM25[BM25 + Jieba 分词]
    Hybrid --> Vector[Chroma 向量检索]
    
    BM25 --> Merge[合并去重 Merge]
    Vector --> Merge
    
    Merge --> Rerank[Reranker 精排 BGE]
    Rerank --> Filter[分数阈值过滤]
    Filter --> Tool
    
    Tool --> Agent
    Agent --> Memory[(Redis 记忆与摘要压缩)]
    Agent --> UI
```

## 📁 项目结构

```
src/                 核心应用代码（UI / Agent / 混合检索 / 重排 / 语义缓存 / PII / 健康检查）
scripts/             建库、模型下载、向量库体检、Docker 预检、评估与阈值校准脚本
tests/
  unit/              零重依赖单元测试（CI 自动运行，秒级完成）
  integration/       需要模型、Redis 或 API Key 的端到端/冒烟测试
eval/                评估题集（eval_set.json）与当前基线报告（baseline_60q.json）
legal_docs/          14 部法律法规原文 + _manifest.json（版本/时效清单）
models/              本地模型目录（bge-small-zh-v1.5 / bge-reranker-base）
```

## 🚀 本地运行

### 1. 前置条件

| 依赖 | 说明 |
| --- | --- |
| Python 3.11 | 推荐项目本地虚拟环境 `.venv`（或 conda 环境 `legal_agent`）。**Docker 镜像同样是 3.11**（必须一致，原因见下方「Docker 部署」） |
| 本地模型 | `models/bge-small-zh-v1.5` 与 `models/bge-reranker-base`，用 `python scripts/download_models.py` 一键下载 |
| Redis | 多轮记忆与历史记录依赖它：`docker compose up -d redis`（默认 `localhost:6379`） |
| DeepSeek API Key | 写入 `.env` 的 `DEEPSEEK_API_KEY`（参考 `.env.example`） |

### 2. 安装与建库

```bash
# 方式一（推荐）：使用 uv 创建项目本地虚拟环境
uv venv --python 3.11 .venv && .venv\Scripts\activate
# 方式二：使用 conda 创建环境
# conda env create -f environment.yml && conda activate legal_agent

pip install -r requirements.txt       # 已内置 CPU 版 PyTorch 源，一条命令装齐全部依赖
python scripts/download_models.py       # 下载本地模型（走 hf-mirror 镜像）
python scripts/rebuild_db.py            # 解析 legal_docs 并重建向量库
```

### 3. 启动与验证

```bash
streamlit run src/app.py                            # Web UI: http://localhost:8501
python src/healthcheck.py                           # 健康检查：区分「活着」与「可用」（Redis 掉线报 degraded）
python src/healthcheck.py --deep                    # 深度检查：额外加载向量库核对条数（需要模型，慢）
python scripts/audit_db.py                          # 向量库体检：法条是否完整、条号是否连续
python tests/integration/test_retriever.py          # 只测检索链路
python tests/integration/test_run.py                # Agent 端到端
python tests/integration/test_memory.py             # 验证记忆压缩真的替换了历史
python tests/integration/test_app_smoke.py          # Streamlit 页面渲染冒烟（加 --ask 会真实提问一次）
python scripts/bench_retrieval.py                   # 检索耗时基准（分段计时，验证优化效果）
python scripts/eval_runner.py --limit 5             # 评估（分层指标）
python scripts/eval_runner.py --eval-set my.json    # 换一套评估集（不必改代码）
python -m pytest                                    # 单元测试（不需要模型/网络，秒级完成）
python -m ruff check src tests scripts              # 静态检查
```

> 单元测试位于 `tests/unit/`，只覆盖纯逻辑（法条切分、PII 规则、RRF 排序、记忆裁剪、缓存策略、护栏契约），CI 秒级跑完；
> 需要模型与 API Key 的集成测试在 `tests/integration/`，手工执行。

### 4. 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | 无 | 必填 |
| `REDIS_HOST` | `localhost` | 容器内应设为 `redis` |
| `REDIS_PORT` | `6379` | Redis 端口 |
| `REDIS_DB` | `0` | Redis 库号 |
| `REDIS_CONNECT_TIMEOUT` | `1.0` | 建连超时（秒）。Redis 掉线时靠它让页面快速失败，而不是冻住 |
| `REDIS_SOCKET_TIMEOUT` | `5.0` | 单条 Redis 命令超时（秒） |
| `MEMORY_TTL_MINUTES` | `10080`（7 天） | 会话记忆在 Redis 中的保留时间 |
| `CACHE_TTL_SECONDS` | `2592000`（30 天） | 语义缓存有效期 |
| `CACHE_VERSION` | `v3` | 改了 Prompt / 检索参数 / 距离空间后修改它，可让旧缓存整体失效 |
| `LOG_LEVEL` | `INFO` | 设为 `DEBUG` 可看到召回与重排的详细日志 |
| `RERANK_MAX_CANDIDATES` | `15` | 送进重排模型的候选上限（调大更准但更慢） |
| `APP_BIND` | `127.0.0.1` | docker 发布端口绑定的地址，对外提供服务时需设为 `0.0.0.0` |

### 5. 安全须知

这个服务**没有内置的用户体系**，而它背后是按量付费的 DeepSeek API，所以：

- **只在本机用**：保持默认即可（docker 只把 8501 绑到 `127.0.0.1`）。
- **公网/局域网部署**：本服务无内置鉴权，若要通过 `APP_BIND=0.0.0.0` 对外提供服务，务必在外层套反向代理 + HTTPS 并配置鉴权与请求限流，防止 API 额度被刷。
- **隐私**：`mask_pii()` 覆盖**手机号 / 18 位身份证号 / 银行卡号 / 邮箱 / 案号**五类，
  姓名、住址、单位名称等**未做处理**；标注为「宁可多脱敏」，18 位统一社会信用代码也会被银行卡规则吃掉。

## 🐳 Docker 部署

```bash
docker compose up -d --build        # 首次构建约 10~30 分钟（大头是 torch 与 163 个依赖）
docker compose logs -f app          # 看到「记忆后端：Redis redis://redis:6379/0」就是成功了
```

浏览器打开 http://127.0.0.1:8501 。

**构建前必读**（下面每一条都是实际踩过的坑，不是预防性建议）：

- **基础镜像的 Python 版本必须与 `requirements.txt` 一致**（当前两边都是 3.11）。
  该文件是从本机环境冻结出来的，`numpy` / `pandas` / `scipy` / `scikit-learn` / `onnxruntime`
  都只发布了 cp311+ 的 wheel，换成 3.10 会在装依赖那一步卡死。
  改 Dockerfile 的 `FROM` 之前先跑 `python scripts/check_docker_deps.py` 预检，10 秒出结果。
- **国内需要配置镜像加速器**：在 `%USERPROFILE%\.docker\daemon.json` 的 `registry-mirrors`
  里填可用地址并重启 Docker Desktop，否则 `FROM python:3.11-slim` 第一步就拉不下来。
- **CPU 版 PyTorch 已集成进 `requirements.txt`**：文件顶部通过 `--extra-index-url https://download.pytorch.org/whl/cpu`
  显式固定 `+cpu` 版本（约 200 MB），避免 `pip` 拉取数 GB 的 CUDA 版，本地与 Docker 只需单条 `pip install -r requirements.txt`。
- 镜像约 **4.3 GB**。`models/`、`chroma_db/`、`chroma_cache/` 是**挂载**进容器的、不打进镜像，
  所以容器直接用你本机已经建好的向量库；改了语料要重建的是宿主机的库。
- 端口默认只绑 `127.0.0.1`（只有本机能访问）。若需对外提供服务，请在外层反向代理配置鉴权与限流后，再使用 `APP_BIND=0.0.0.0 docker compose up -d`。

**常用运维**：

```bash
docker compose ps                    # 容器状态
docker compose logs --tail=50 app    # 最近 50 行日志
docker compose restart app           # 只重启应用
docker compose down                  # 停并删容器（命名卷保留，会话记录还在）
docker compose down -v               # ⚠️ 连命名卷一起删，会话记录全部丢失
```

