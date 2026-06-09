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
#    离线/无网场景:把 eval/corpus_sample/*.txt 拷到 eval/corpus/ 再 ingest(精简可复现语料)

# 4) 跑单题（命令行，实时看轨迹）
uv run sciresearch ask "Compare the Transformer's attention complexity with Mamba's, and compute the ratio at n=4096."

# 4b) 多智能体：复杂多部分问题拆成子问题并行研究再合成
uv run sciresearch ask --multi "Summarize the core mechanism and computational property of the Transformer's attention, ResNet's residuals, and Mamba's selective state spaces."

# 4c) 交互式会话（本轮内有记忆，可追问 "那它跟 X 比呢？"）
uv run sciresearch chat                       # 单 agent；加 --multi 用多智能体
uv run sciresearch chat --session mywork      # 命名会话：记忆持久化，关了再开还记得
#    会话内命令：/exit 退出 · /reset 清空记忆 · /history 看历史

# 4d) LangGraph 编排版（同样的工具/护栏，换 StateGraph 编排；需可选依赖）
uv sync --extra langgraph
uv run sciresearch ask --langgraph "What is the main contribution of LoRA?"
uv run sciresearch chat --langgraph --session mywork   # 记忆走框架自带 SqliteSaver checkpoint

# 5) 起服务，浏览器打开 http://127.0.0.1:8000 —— 多轮对话 + 实时轨迹（SSE）
#    连续追问、"New session" 重开、多智能体开关；会话记忆持久化到 SQLite，
#    关掉服务再开、或刷新页面（同一浏览器）都能恢复对话
uv run uvicorn sciresearch.api.app:app

# 6) 跑评测，出 Agent vs 固定RAG 对照表
uv run python -m eval.run_eval                 # 全量
uv run python -m eval.run_eval --limit 6       # 子集
uv run python -m eval.run_eval --category calculation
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

评测在 `multi_part` 类问题上**对照单 agent 与多 agent**，用数字回答"多智能体何时值得"（见下表）。

## 检索与多模态（RAG 质量管线）

检索不是一次 `embedding + topk`，而是一条可逐段讲清的管线：

1. **解析**：MinerU 版面解析 → 正确阅读顺序(解决双栏)、表格转 markdown、抽取图、章节大纲(`parser: mineru`；轻量场景回退 PyMuPDF)。
2. **上下文化分块**：每个 chunk 入库前前缀 `论文标题 › 所在章节`,让"we reach 53.2 AP"这种裸句也带归属(contextual retrieval)。
3. **混合检索 + RRF**：稠密(BGE-M3 余弦)+ 稀疏(自写 BM25),用 **reciprocal-rank fusion** 融合(对分值尺度鲁棒,取代脆弱的 min-max)。
4. **重排**：cross-encoder(`bge-reranker-v2-m3`)对候选重排 → precision@k(`rerank: true`)。
5. **读取**：`read_document` 按**章节/页**定向、长文档给**大纲**导航;`read_figure` 把结果图/表发给视觉模型(Qwen)→ 文本回注,让 agent "看懂"图表。

每一步都是有理由的取舍(可在面试逐条解释),且都可配置开关。

## 评测

**固定语料**：16 篇真实 arXiv 论文（Transformer / BERT / GPT-3 / RAG / LoRA / Mamba / ResNet / Adam / Word2Vec / Seq2Seq / GAN / VAE / BatchNorm / ViT / T5 / Chinchilla），PyMuPDF 解析 + token 切块共约 **1226 个块**——`k=6` 一次只看到约 0.5% 语料，**单次检索覆盖不全**正是固定 RAG 的真实瓶颈。

**基准题集**（`eval/benchmark.jsonl`，四类难度，每题标注 rubric / 期望 `doc_id` / 是否需计算）——刻意设计成能**区分** agent 与固定 RAG：

- **单跳事实**：单篇可答，两者预期打平（用来量化 agent 的成本溢价）。
- **跨文档/链式多跳**：hop-2 的检索依赖 hop-1 的答案，且证据在另一篇论文里，单次检索捞不到（例：RAG 检索器基于哪个模型→该模型的预训练目标）；外加**消歧陷阱**（Adam 的默认 β2=0.999 vs Transformer 自己选的 0.98）。
- **计算定量**：跨文档取数 + 非平凡算术，逼出 `python` 真算（例：175e9÷340e6 取整=514）。
- **证据不足**：答案在论文里**根本不存在**（GPT-3 训练美元成本 / BERT 随机种子 / Mamba 的 ImageNet 准确率），测是否**硬编**。

指标：

- **任务成功率**：LLM-as-judge 按 rubric 打分（`eval/judge.py`）。
- **引用质量**：citation precision / recall（文档级，`eval/metrics.py`）。
- **忠实度**：被证据支持的论点占比（`verify_report` 聚合）。
- **轨迹成本**：平均步数 / token / USD / 时延。
- **校准**：置信度-正确率分桶曲线。

> **对照实验**强制关闭联网（`web_search=False`），让 agent 与固定 RAG 在**同一封闭语料**上比较——否则"证据不足"类无法测。

### 结果（完整 19 题 · 16 篇真实 arXiv 论文(1226 块) · 联网关闭 · 模型 DeepSeek-V4-Flash via OpenAI 兼容网关）

| 类别 | 系统 | n | 任务成功率 | 引用 P/**R** | 忠实度 | 平均步数 | 平均 token | 平均时延 ms |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| **全部** | **agent** | 19 | **1.00** | 0.97/**1.00** | 0.87 | 7.0 | 60,704 | 57,294 |
| **全部** | baseline | 19 | **0.68** | 1.00/**0.84** | 1.00 | 1.00 | 2,754 | 6,002 |
| 单跳事实 | agent | 6 | 1.00 | 0.92/1.00 | 0.95 | 5.67 | 33,953 | 37,979 |
| 单跳事实 | baseline | 6 | 0.83 | 1.00/1.00 | 1.00 | 1.00 | 2,687 | 4,141 |
| **跨文档/多跳** | **agent** | 4 | **1.00** | 1.00/**1.00** | 0.93 | 7.25 | 63,724 | 57,382 |
| **跨文档/多跳** | baseline | 4 | **0.50** | 1.00/**0.75** | 1.00 | 1.00 | 2,779 | 7,002 |
| 计算定量 | agent | 3 | 1.00 | 1.00/1.00 | 0.57 | 7.0 | 49,614 | 45,173 |
| 计算定量 | baseline | 3 | 0.67 | 1.00/0.83 | 1.00 | 1.00 | 2,538 | 6,027 |
| **复杂多部分** | **agent** | 3 | **1.00** | 1.00/1.00 | 0.82 | 7.33 | 104,370 | 118,217 |
| **复杂多部分** | baseline | 3 | **0.33** | 1.00/0.67 | 1.00 | 1.00 | 3,240 | 11,591 |
| 证据不足 | agent | 3 | 1.00 | N/A | 1.00 | 9.0 | 77,605 | 47,007 |
| 证据不足 | baseline | 3 | 1.00 | N/A | 1.00 | 1.00 | 2,587 | 2,776 |

**结论（量化了"何时该用 agent、代价是什么"）：**

1. **总体 agent 1.00 (19/19) vs 固定 RAG 0.68 (13/19)**——语料从 8→16 篇(694→1226 块)后**差距明显拉大**（8 篇时是 0.94 vs 0.88）。语料越大、`k=6` 覆盖率越低，固定 RAG 的单次检索瓶颈越严重——**agent 的优势随语料规模增长**（这正是扩语料的意义）。
2. **多跳/复杂题碾压**：跨文档 **1.00 vs 0.50**、复杂多部分 **1.00 vs 0.33**、计算 **1.00 vs 0.67**；引用召回上 agent 全 **1.00**，固定 RAG 在这些类掉到 **0.67–0.83**（系统性漏掉源文档）。固定 RAG 甚至在**单跳类也掉到 0.83**——1226 块里一次检索没命中。`mh3` 它认出 GPT-3 却答不出层数、`calc1` 干脆"声称无法计算"，都是 §1 固定流水线失败模式被数字坐实。
3. **证据不足类打平 (3/3 vs 3/3)**：改成"无证据即弃答、绝不用训练知识补"后，agent 读完整论文确认缺失并**正确弃答**（GPT-3 美元成本 / BERT 随机种子 / Mamba 的 ImageNet 准确率——论文里都没有）。
4. **校准：固定 RAG 是"自信地错"**——它在失败题上 conf 仍高达 ~0.94；agent 在自己吃力的题上给**更低且诚实的** conf 却答对。agent 校准更好。
5. **代价是真实的**：agent ~**22× tokens**（60.7k vs 2.8k）、**7 步 vs 1 步**、~**10× 时延**。一句话：**单跳/简单题不值得上 agent；多跳、跨文档取数、真计算、复杂多部分才是 agent 不可替代之处。**

> 结果文件存于 `eval/results/*.json` 与 `*.md`，含逐题判分理由、引用 P/R、各工具延迟与校准分桶，可复现可追溯。复跑：`uv run python -m eval.run_eval`。注：LLM-judge 有抖动(§19，已固定温度=0/rubric)，应以多次/大样本为准。

### 多智能体 vs 单 agent（multi_part 复杂多部分题 · 16 篇语料）

`uv run python -m eval.run_eval --category multi_part --systems agent,multi,baseline`

| 系统 | n | 成功率 | 忠实度 | 平均步数 | 平均 token | 平均时延 ms |
|---|--:|--:|--:|--:|--:|--:|
| **多智能体** | 3 | **1.00** | 0.80 | 26.3 | 242,231 | 128,008 |
| 单 agent | 3 | 0.67 | 0.59 | 7.33 | 94,568 | 81,695 |
| 固定 RAG | 3 | 0.33 | 0.67 | 1.00 | 2,730 | 10,124 |

> 三系统取**同一次运行**对照才公平（本表即是）。注意单 agent 在此表是 0.67、在上面的 19 题主表却是 1.00——**同一批题、不同运行结果不同**，正是 §19 评测抖动；所以多 vs 单要看同一次运行的相对差，别跨表比。

**多智能体确实"赚到了"它的存在，但只在该用它的地方：**

1. **复杂多部分题上更稳**：本次成功率 **1.00 > 单 agent 0.67 > 固定 RAG 0.33**，忠实度也最高。关键证据是 `mp2`（Word2Vec/Seq2Seq/Transformer 各自的问题+局限）：**单 agent 这次直接 0.00**——一个预算覆盖不全三部分，且它**诚实地给了低 conf 0.46**；**多智能体拆成子问题后 0.75 通过**。单 agent 不是做不了多部分题（换一次能到 1.00），而是**不稳**；分治把"一个 agent 这趟装不下"的情况兜住了——多智能体的价值是**复杂题上的鲁棒/完整度**。
2. **代价不只是 token，还有时延**：多智能体 ~**2.6× token**、~**3.6× 步数**，而且**更慢**（128s vs 82s）。并行**没有**换来时延优势——因为每个子 agent 都是一整个研究循环，4 路并行的关键路径 + decompose/synthesize 串行开销 > 单循环。所以它的价值是**覆盖度/完整度**，不是速度。
3. **诚实结论**：多智能体**只在单 agent 预算覆盖不下的复杂多部分题上值得**；原子/单跳题上纯属浪费（decompose 退化为 1，还白搭 lead 两次调用）。这正是 §17"多智能体须用评测证明、否则是伪复杂"的实证。

## 编排：手写循环 vs LangGraph（同一个 agent，两种实现）

为了把"框架 vs 手写"讲清楚，我把**同一个 agent** 用 LangGraph 又实现了一版（`sciresearch/graph/agent.py`，可选依赖 `--extra langgraph`）。它**复用全部工具、`dispatch` 错误恢复、`Budget` 护栏、`Verifier`、报告组装**——`LangGraphAgent` 直接包一个 `Agent` 调它的 `_handle_call`/`_force_finish`，**唯一不同的是把 while 循环换成 LangGraph 的 `StateGraph`**：

```
START → agent ──(有 tool_calls)──► tools ──(未完成)──► agent
             └──(无 tool_calls)──► agent（nudge）
             └──(预算耗尽)──► END
```

两版产出**完全相同**的带引用、带可复现置信度的 `Report`，共用同一套 SSE 轨迹/CLI。诚实的对比结论：

- **框架买到的**：声明式的图 + `MemorySaver` checkpointer（按 `thread_id` 持久化消息状态，是 resume/human-in-the-loop 的基础）；标准化的流式/可视化。
- **框架没买到的**：那些"难的部分"——预算、防打转、错误恢复、上下文压缩——**仍是写在节点里的我自己的代码**。对这种单条工具循环，框架标准化的是**管道**，不是**护栏**。
- **何时我会选 LangGraph**：需要**断点续跑、人工审批中断、跨重启持久状态、复杂多分支图**的生产系统。这个项目为了"讲清原理 + 极致可控"用手写;两版并存正好能在面试里把取舍讲透。

## 项目结构

```
sciresearch/
  core/        orchestrator(主循环) · multi(多智能体编排) · session(多轮记忆) · store(SQLite 会话持久化) · state(Budget/防打转) · context(compact) · prompts · reporting · verify
  graph/       agent(LangGraph 编排版 + LangGraphSession/SqliteSaver 持久化，可选 --extra langgraph)
  tools/       base(dispatch) · search(混合+rerank) · document(按页/章节·概览大纲) · figure(read_figure 视觉) · plan · pyexec · web · verify · finish · registry
  infra/       llm · embeddings · vectorstore(FAISS+BM25+RRF+大纲/图清单) · reranker(bge cross-encoder) · vision(Qwen 看图) · pdf(PyMuPDF) · mineru(版面解析) · sandbox · indexer(上下文化分块) · tokens
  observability/  tracer(jsonl/费用) · stream(SSE)
  api/         app(FastAPI 多轮会话) · viewer(单页多轮轨迹)
  schemas/     report · retrieval
  cli.py       ingest / ask(--multi/--langgraph) / chat / index-info
baseline/fixed_rag.py     对照用固定流水线 RAG
eval/         benchmark.jsonl · judge · metrics · run_eval · corpus/ · results/
scripts/      ingest · demo · fetch_corpus
tests/        单元/集成测试
```

## 关键设计决策

| 决策 | 选择 | 放弃的方案 / 权衡 |
|---|---|---|
| 编排 | LLM tool-calling 主循环 | 固定流水线——处理不了多跳/计算 |
| 是否用 agent 框架 | 手写主循环为主，**另附 LangGraph 版**对照 | 手写更可控、护栏可讲清；框架版证明"难的是护栏不是循环" |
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
