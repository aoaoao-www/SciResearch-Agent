# SciResearch-Agent

> 给定一个科研问题，Agent 自主规划研究步骤、按需调用工具（本地文献检索 / 阅读全文 / 联网搜索 / 代码计算 / 引用校验），多步推进并自我纠错，最终产出**带可核验引用**的研究报告。

这不是"又一个 RAG 套壳"。判断标准只有一条：**下一步做什么，是代码写死的，还是模型决定的？** 这里是后者——控制流由 LLM 在工具调用循环中自主决定，检索只是众多工具之一，不是写死的主干。

## 为什么不是固定 RAG

固定流水线 `检索 → 拼接 → 生成 → 打分` 有三个无法回避的失败模式：

- **多跳问题**（"比较 A、B 的方法差异"）：只检索一次，拿不全两篇的关键段落。
- **需要计算/外部信息**（"估算序列长 4096 的 FLOPs"）：没有"算一下/查一下"的能力。
- **证据不足却硬答**：不会判断"信息够不够"，要么过早作答，要么靠写死的伪迭代糊弄。

**根因**：把"研究"这件本质上需要**动态决策**的事，硬塞进了**静态流程**。

**解法**：把固定流程拆成一组工具，交给 LLM 在工具调用循环里自己决定现在该搜、该读、该算、还是信息已经够了可以收尾；再补齐让它真正可靠的工程层（预算、防打转、错误恢复、上下文压缩、引用校验）；最后用评测量化收益与代价。

## 架构

```
   user goal ──► Agent Orchestrator  (LLM tool-calling loop, core/orchestrator.py)
                   state: plan / findings / scratchpad
                   guards: budget · loop-detect · context compaction
                        │  模型自主选择并调用 / 观测回喂
                        ▼
   Tools: search_literature · read_document · update_plan
          python(sandbox) · web_search · verify_claim · finish
                        │
   VectorStore(FAISS+BM25 hybrid) · PDF/Corpus(PyMuPDF) · Sandbox(subprocess)
                        │
   Verifier(逐条引用核验, core/verify.py) ──► Report(带编号引用 + 可复现置信度)
   Observability(轨迹 jsonl / SSE 实时轨迹 / token·费用) ◄── 全程埋点
```

## 五个必须讲清的工程点（agent 的灵魂）

| # | 机制 | 实现位置 | 为什么重要 |
|---|---|---|---|
| 1 | **工具由模型选** | `core/orchestrator.py` `resp.tool_calls` | agent 与 RAG 的分界线 |
| 2 | **错误恢复**：异常→结构化错误文本回喂 | `tools/base.py` `dispatch` | 工具失败时模型能换路/重试，整链不崩 |
| 3 | **预算 + 防打转**：步/token/费用上限 + 重复指纹检测 | `core/state.py` `Budget` / `is_repeating` | agent 最大风险是无限循环烧钱 |
| 4 | **上下文压缩**：旧观测摘要化、保留结构 | `core/context.py` `compact` | 长任务必然超窗 |
| 5 | **可核验终止**：收尾后逐条核对论点↔证据 | `core/verify.py` `verify_report` | 把"可信"做成可验证的工程产物 |

## 工具集

| 工具 | 作用 |
|---|---|
| `search_literature` | 本地语料**混合检索**（向量 + BM25），返回带稳定 `chunk_id` 的片段 |
| `read_document` | 按 `doc_id`/页码读全文（多跳关键），每页标注其 `chunk_id` 供引用 |
| `update_plan` | 维护一个**活的**子问题 todo 列表，支持重规划（标记完成 / 新增） |
| `python` | **沙箱**子进程执行代码：算数值/解析/产物；禁网、限时、临时目录隔离 |
| `web_search` | Tavily 联网（可配置开关）；结果是**背景上下文，不作为可引用证据** |
| `verify_claim` | 用指定 `chunk_id` 证据核验某条论点是否成立（模型可在循环中自检） |
| `finish` | 提交结构化报告（summary + claims + limitations）；置信度由系统计算，**模型无权设定** |

## 可核验性与置信度

- 最终报告每条论点挂编号引用 `[n]`，`[n]` 映射到真实 `chunk_id`；模型编造的、无法解析的 `chunk_id` 会被丢弃并在 `limitations` 标注。
- `verify_report` 对每条论点调用一个**严格的 LLM 裁判**（只看所给证据、不用外部知识），填 `supported`/`verify_score`。
- **置信度由可复现信号聚合**，不是模型拍的数字：`0.5·verify_pass_rate + 0.25·citation_coverage + 0.25·retrieval_relevance`（核验前退化为 coverage/relevance 各半）。权重写在 `core/reporting.py`，可解释、可复现。评测里画**校准曲线**证明它有意义。

## Quickstart

```bash
# 1) 创建隔离虚拟环境并安装依赖（uv 管理 .venv，不污染其他项目）
uv sync --extra dev

# 2) 配置密钥：复制 .env.example 为 .env 并填入（LLM / embedding / Tavily）
cp .env.example .env

# 3) 下载真实 arXiv 论文语料并建索引
uv run python scripts/fetch_corpus.py
uv run sciresearch ingest
#    解析器(config.yaml retrieval.parser):
#      pymupdf —— 轻量、快、纯文本(默认,零额外依赖)
#      mineru  —— 版面感知:正确阅读顺序(解决双栏)、表格转 markdown、抽取图、章节大纲
#                 (重依赖:torch+CV/OCR,首次联网下模型;装:uv sync 后 mineru 已在核心依赖)
#    离线/无网场景:可先只 ingest eval/corpus/ 中已有的 PDF

# 4) 跑单题（命令行，实时看轨迹）
uv run sciresearch ask "Compare the Transformer's attention complexity with Mamba's, and compute the ratio at n=4096."

# 4b) 多智能体：复杂多部分问题拆成子问题并行研究再合成
uv run sciresearch ask --multi "Summarize the core mechanism and computational property of the Transformer's attention, ResNet's residuals, and Mamba's selective state spaces."

# 4c) 交互式会话（本轮内有记忆，可追问 "那它跟 X 比呢？"）
uv run sciresearch chat                       # 单 agent；加 --multi 用多智能体
uv run sciresearch chat --session mywork      # 命名会话：记忆持久化，关了再开还记得
#    会话内命令：/exit 退出 · /reset 清空记忆 · /history 看历史

# 5) 起服务，浏览器打开 http://127.0.0.1:8000 —— 多轮对话 + 实时轨迹（SSE）
#    连续追问、"New session" 重开、多智能体开关；会话记忆持久化到 SQLite，
#    关掉服务再开、或刷新页面（同一浏览器）都能恢复对话
uv run uvicorn sciresearch.api.app:app

# 6) 跑评测（agent vs 固定 RAG 基线，25题5类）
uv run python eval/run_rs.py                   # agent + baseline 全量
uv run python eval/run_rs.py --systems agent   # 只跑 agent
uv run python -m eval.ablation_agent           # agent 消融（-mineru / -rerank / -read_figure）
```

## 可观测性

- **轨迹日志**：每次运行写 `runs/{trajectory_id}.jsonl`（逐事件：step/tool/args/观测摘要/延迟/预算），外加 `*.summary.json`（总步数/token/费用/各工具延迟）。
- **实时流式**：`GET /stream?q=...`（SSE）把 thought/tool_call/observation 推到前端；`/` 是一个零依赖单页 trace viewer，"看着它一步步研究"。
- **费用/时延**：`LLMProvider` 累计 token 与（可配价的）估算 USD。

## 多智能体编排（P3，可选）

`sciresearch ask --multi` 启用一个 **lead orchestrator**（`core/multi.py`）：

```
复杂问题 ──► lead: 拆成独立子问题 (decompose, 工具调用)
                   │
       ┌───────────┼───────────┐   并行 (asyncio.gather)
       ▼           ▼           ▼
   子agent1     子agent2     子agent3      ← 每个都是完整的单 agent 循环，
   (独立预算/上下文)                          各自带引用产出子报告
       └───────────┼───────────┘
                   ▼
          lead: 合成 (synthesize) ──► 合并引用 ──► 统一 verify_report ──► 终报告
```

**它必须"赚到"存在的理由**（§17 警告过：多智能体无评测增益就是伪复杂）。可测的价值：
- **并行降时延**：N 个子问题并发研究 ≈ 单个子问题的耗时，而单 agent 要串行覆盖 N 部分。
- **上下文不稀释**：每个子 agent 有独立预算/上下文，深挖一个子问题，不被其他部分挤占。
- **代价**：~N× token + lead 的 decompose/synthesize 两次调用。问题若是原子的，decompose 退化为 1 个子问题，等价于单 agent。

评测会在复杂多部分题上**对照单 agent 与多 agent**，用数字回答"多智能体何时值得"（评测正在 RS 语料上重做）。

## 检索与多模态（RAG 质量管线）

检索不是一次 `embedding + topk`，而是一条可逐段讲清的管线：

1. **解析**：MinerU 版面解析 → 正确阅读顺序(解决双栏)、表格转 markdown、抽取图、章节大纲(`parser: mineru`；轻量场景回退 PyMuPDF)。
2. **上下文化分块**：每个 chunk 入库前前缀 `论文标题 › 所在章节`,让"we reach 53.2 AP"这种裸句也带归属(contextual retrieval)。
3. **混合检索 + RRF**：稠密(BGE-M3 余弦)+ 稀疏(自写 BM25),用 **reciprocal-rank fusion** 融合(对分值尺度鲁棒,取代脆弱的 min-max)。
4. **重排**：cross-encoder(`bge-reranker-v2-m3`)对候选重排 → precision@k(`rerank: true`)。
5. **读取**：`read_document` 按**章节/页**定向、长文档给**大纲**导航;`read_figure` 把结果图/表发给视觉模型(Qwen)→ 文本回注,让 agent "看懂"图表。

每一步都是有理由的取舍(可在面试逐条解释),且都可配置开关。

## 评测（自建基准 · agent vs 固定 RAG）

公开 QA 基准只考"答得对不对"，测不出本项目的卖点——**可溯源（引用 P/R）、忠实度、置信度校准**。所以用**自建基准**，在 **20 篇计算机视觉 / 目标检测论文**（DETR / GLIP / SAM / YOLO-World 等 + 6 篇遥感论文）上对照 agent 与**固定 RAG 基线**（`baseline/fixed_rag.py`，同款检索栈，无迭代无工具），联网强制关闭、同一封闭语料。

**基准**：25 题 5 类（每类 5 题），覆盖单跳事实 / 图表理解 / 定量计算 / 跨文档多跳 / 证据不足弃答，`eval/benchmark_rs.jsonl`。复跑：`uv run python eval/run_rs.py`。

**指标**：任务成功率（LLM-as-judge 按 rubric ≥ 0.75 算通过，弃答题单独判，`eval/judge.py`）、引用 precision/recall（文档级溯源）、忠实度（被**独立裁判**确认的论点占比，可回答题）、置信度校准、成本/延迟 p50/p95。

| 指标 | agent | 固定 RAG 基线 |
|---|---|---|
| 成功率（总，rubric ≥ 0.75） | **0.92** (23/25) | 0.64 (16/25) |
| └ 跨文档多跳 | **0.60** (3/5) | 0.20 (1/5) |
| └ 单跳 / 计算 / 弃答 | 1.00 | 0.80–1.00 |
| 平均 rubric 得分 | **0.95** | 0.72 |
| **忠实度**（可回答题） | **0.85** | **0.00**（不自校验） |
| 引用 precision / **recall** | 0.93 / **1.00** | — |
| 成本（p50 token） | 72k | 2.6k |
| 时延（p50 / p95） | 121s / 307s | 4.8s / 9.6s |

**结论：**

1. **多跳是最大差距**：固定 RAG 单次检索拿不全跨文档证据（20% 成功率）；agent 多轮定向搜索 + 读两篇达到 60%（**+40pp**）。单跳/计算/弃答两者接近，agent 不值得溢价。
2. **忠实度**：agent 每条论点被独立模型逐条核验（85% confirmed），固定 RAG 完全不自校验——这是"可核验"的核心价值，也是两者最大的质性差异。
3. **代价**：agent ~28× token、~25× 时延；独立裁判 + mid-loop 自校验是大头。只有多跳/需溯源/需自证的问题才值得上 agent。

> **局限**：自建题集（非第三方盲测）、单语料、LLM-judge 有抖动（温度=0 + 固定 rubric 已缓解）。结论方向性有效，不宜作显著性结论。逐题判分可在 `eval/run_rs.py` 重跑复现。

## 编排：全手写主循环（零框架依赖）

agent 主循环是**自研**的，不依赖 LangChain/LangGraph 之类框架。理由很实在：核心循环本身只是"调 LLM → 派发工具 → 回填结果 → 判断是否收尾"的一个 while，**真正难的不是循环，而是护栏**——预算/防打转、结构化错误恢复、上下文压缩、引用校验，这些都是写在自己代码里的逻辑。手写换来三样东西：对每个 token 进出的**完全可见与可控**、对护栏的**一等公民**支持、以及**零框架依赖**（不被三方 API 频繁变更绑架）。框架能标准化的是**管道**，而这个项目的价值在**护栏**。

## 项目结构

```
sciresearch/
  core/        orchestrator(主循环) · multi(多智能体编排) · session(多轮记忆) · store(SQLite 会话持久化) · state(Budget/防打转) · context(compact) · prompts · reporting · verify
  tools/       base(dispatch) · search(混合+rerank) · document(按页/章节·概览大纲) · figure(read_figure 视觉) · plan · pyexec · web · verify · finish · registry
  infra/       llm · embeddings · vectorstore(FAISS+BM25+RRF+大纲/图清单) · reranker(bge cross-encoder) · vision(Qwen 看图) · pdf(PyMuPDF) · mineru(版面解析) · sandbox · indexer(上下文化分块) · tokens
  observability/  tracer(jsonl/费用) · stream(SSE)
  api/         app(FastAPI 多轮会话) · viewer(单页多轮轨迹)
  schemas/     report · retrieval
  cli.py       ingest / ask(--multi) / chat / index-info
baseline/fixed_rag.py     对照用固定流水线 RAG（agent vs RAG 基线）
eval/         benchmark_rs.jsonl · judge · metrics · ablation(检索) · ablation_agent(任务成功率) · corpus/ · results/
scripts/      ingest · demo · fetch_corpus
tests/        单元/集成测试
```

## 关键设计决策

| 决策 | 选择 | 放弃的方案 / 权衡 |
|---|---|---|
| 编排 | LLM tool-calling 主循环 | 固定流水线——处理不了多跳/计算 |
| 是否用 agent 框架 | 全手写主循环，**零框架依赖** | 框架标准化的是管道不是护栏；难点在护栏/检索/评测，不在循环本身 |
| 检索的地位 | 降级为**工具之一** | 不再是必经主干（脱离 RAG 的关键） |
| 结构化输出 | Pydantic + tool-calling | 正则抠 JSON（脆弱） |
| 置信度 | 可复现信号组合 + 校准曲线 | 硬编码魔法数字 |
| 自主边界 | Budget + 防打转 + 强制收尾 | 无边界 agent 烧钱/打转 |
| embedding | 托管 BGE-M3（OpenAI 兼容） | 本地 torch（重、首启慢） |
| 向量库 | FAISS + 自写 BM25 混合，接口化 | 锁死单一后端 |
| 多智能体 | 仅 P3 可选，且须评测证明（多部分问题并行降时延） | 默认不用——单 agent + 自校验已够，无收益的多 agent 是伪复杂 |

## 诚实的局限（成熟 = 说清边界）

- **`python` 沙箱是 demo 级护栏，不是牢笼**：独立子进程 + 隔离模式(`-I`) + 临时目录 + 墙钟超时 + best-effort 禁网（monkeypatch socket）。POSIX 上加 CPU/内存 rlimit；**Windows 无 `resource`，只有超时**。跑不可信代码请用真正的容器。
- **联网结果不可引用**：可核验引用建立在稳定 `chunk_id` 上；web 只作背景上下文，相关推理应在 `limitations` 注明。
- **置信度是有依据的启发式**，非校准概率；校准曲线用来证明它"有意义"，而非精确。
- **语料是真实 arXiv PDF**（`scripts/fetch_corpus.py` 下载，PDF 不入库）；`eval/corpus_sample/` 另存一份精简文本，供离线/无网时复现。PDF 解析质量随版面波动（PyMuPDF 纯文本抽取）。
- **`python`-计算得到的数值结论**通常无法被语料 `chunk_id` 证据"支持"，因此严格裁判会给它较低 `verify_score`——这是诚实的（计算结果的依据是 python 轨迹，不是论文原文）。

## 开发

```bash
uv run pytest            # 全部离线单测（沙箱/检索/预算/校验/压缩/调度/指标）
uv run ruff check .
uv run mypy sciresearch
```

许可：MIT
