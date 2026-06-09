# SciResearch-Agent · 科研深度研究 Agent —— 项目设计方案（交接版）

> **本文件用途**：这是一份**自包含**的项目设计方案。把它整份发给一个全新的 Claude Code / 编码会话，对方在**零上下文**下也能照此从空文件夹开始实现。
> **工作名**：`SciResearch-Agent`（可改名）。**领域**：面向科学文献（默认 AI/ML 论文）的深度研究。
> **本方案默认在一个全新的空项目文件夹中实现，不依赖任何既有代码。**

---

## 0. 给实施会话的话（请先读这一节）

你即将实现的不是"又一个 RAG 套壳"，而是一个**真正的 agent**：控制流由 LLM 在工具调用循环中自主决定。请遵守以下原则，它们是本项目的灵魂：

1. **每一个模块都必须"赚到"它存在的理由**。本项目的前身是一个"宽而浅"的 RAG demo——堆了假框架、死代码、伪集成来显得复杂。**不要重蹈覆辙**：不引入未被真正使用的框架/抽象，不为"显得高级"而加组件。能删就删。
2. **判断"这是不是 agent"的唯一标准**：下一步做什么，是**代码写死的**，还是**模型决定的**？本项目必须是后者。
3. **可验证 > 花哨**。答案必须带引用且可核验；置信度必须有可复现的依据，不能拍脑袋给数字。
4. **能用数字说话**。评测体系（§10）和可观测性（§11）是第一优先级公民，不是事后补丁。
5. **先窄后宽**：先把单 agent 的核心闭环跑扎实（P0/P1），再考虑多智能体等进阶（P3）。
6. 实现顺序严格按 §16 的"第一周构建顺序"走，每个里程碑都要满足 §15 的验收标准才往下走。

---

## 1. 项目一句话 & 要解决的真实问题

**一句话**：给定一个科研问题，Agent 自主规划研究步骤、按需调用工具（本地文献检索 / 阅读全文 / 联网搜索 / 代码计算 / 引用校验），多步推进并自我纠错，最终产出**带可核验引用**的研究报告。

### 1.1 真实问题（这是面试的主线，务必想透）
我先做了一个**固定流水线**的科研问答系统：`检索 → 拼接证据 → LLM 生成 → 打分`。在真实使用中它有三个无法回避的失败模式：

- **多跳问题**："比较论文 A 和 B 的方法差异" → 固定流水线只做**一次**检索就回答，拿不全两篇的关键段落，答案残缺。
- **需要计算/外部信息的问题**："按论文公式估算序列长 4096 时的 FLOPs" → 流水线没有"算一下"或"查一下"的能力，只能含糊其辞。
- **证据不足却硬答**：流水线不会判断"我现在信息够不够"，要么过早作答，要么靠 `if 置信度<阈值 then 再检索一次` 这种**写死的伪迭代**糊弄。

**根因**：把"研究"这件本质上**需要动态决策**的事，硬塞进了**静态流程**。检索只是研究的一个动作，却被当成了整个架构。

### 1.2 解法（也是项目的核心价值主张）
把固定流程**拆成一组工具**，交给 LLM 在一个**工具调用循环**里自己决定：现在该搜、该读、该算、还是信息已经够了可以收尾。再补齐让它**真正可靠**的工程层：预算与防打转、错误恢复、上下文管理、引用校验。最后用**评测**证明：在多跳/计算类问题上 agent 显著优于固定 RAG，并诚实量化它的代价（更多 token/时延）。

> **这条弧线就是简历故事**：发现固定流程的真实瓶颈 → 把控制权交给模型 → 用工程手段驯服 agent 的不确定性 → 用数据证明收益与代价。

---

## 2. 目标 & 非目标

**目标（P0–P2 必达）**
- LLM 驱动的 tool-calling agent 主循环，支持多跳研究任务。
- ≥5 个工具，含**代码执行**与**引用校验**。
- 预算控制、错误恢复、防打转、上下文压缩等可靠性机制。
- 一套可复现的 **agent 评测基准**（任务成功率 / 引用准确率 / 忠实度 / 轨迹成本），并与固定 RAG **对照**。
- 轨迹**实时可观测**（流式）+ token/费用追踪。

**非目标（明确不做，体现取舍）**
- 不做通用"什么都能干"的 agent；聚焦科研文献领域，语料固定可控。
- 不做多用户/计费/复杂权限的"产品"；保持单用户、可本地跑的工程 demo。
- P0–P2 不做多智能体；放到 P3 可选。
- 不追求 SOTA 模型；用任意支持 function-calling 的 OpenAI 兼容模型即可。

---

## 3. 核心设计原则（一句话各一条）
- **Model-in-the-loop**：控制流属于模型，代码只提供工具与护栏。
- **Tools over pipeline**：能力以工具形式暴露，编排不写死。
- **Grounded & verifiable**：无证据不下论点，引用可回溯。
- **Bounded autonomy**：自主必须有边界（预算/步数/重复检测）。
- **Eval-first**：没有评测的改动不算改动。

---

## 4. 系统架构总览

```
                ┌─────────────────────────────────────────────┐
   user goal ──►│              Agent Orchestrator              │
                │  (LLM tool-calling loop · 见 §5)             │
                │  state: plan / findings / scratchpad         │
                │  guards: budget · loop-detect · compaction   │
                └───────┬───────────────────────────┬─────────┘
                        │ 模型自主选择并调用          │ 观测回喂
                        ▼                             ▲
        ┌───────────────────────────────────────────────────────┐
        │                      Tools (§6)                         │
        │ search_literature · read_document · web_search          │
        │ python(sandbox)   · verify_claim    · finish            │
        └───────┬─────────────┬───────────────┬──────────────────┘
                ▼             ▼               ▼
        VectorStore      PDF/Corpus       Sandbox runner
        (FAISS/Chroma)   (PyMuPDF)        (subprocess+limits)
                                  │
                                  ▼
                     Verifier（引用核验，§8） ──► Report（带引用）
                                  │
            Observability（轨迹日志/SSE/费用，§11） ◄── 全程埋点
```

---

## 5. Agent 主循环（项目心脏，写到能直接落地）

基于 LLM **原生 tool-calling**（OpenAI 兼容）。若模型不支持，降级为 **ReAct 文本协议**（解析 `Action/Action Input/Observation`）。

```python
# core/orchestrator.py  —— 伪代码，落地时补全类型与异步细节
async def run_agent(goal: str, cfg: AgentConfig) -> Report:
    state = AgentState(goal=goal)
    budget = Budget(max_steps=cfg.max_steps, max_usd=cfg.max_usd, max_tokens=cfg.max_tokens)
    messages = [system_prompt(TOOL_SPECS, cfg), user(goal)]

    while not state.done and budget.ok():
        # 1) 模型决定下一步（可能是一组工具调用，也可能是直接收尾）
        resp = await llm.chat(messages, tools=TOOL_SCHEMAS, temperature=cfg.temp)
        budget.charge_tokens(resp.usage)

        if resp.tool_calls:
            for call in resp.tool_calls:
                # 2) 防打转：相同 (name,args) 连续重复 N 次 → 注入纠偏提示
                if state.is_repeating(call):
                    obs = nudge("你在重复相同调用，请换一种策略或调用 finish。")
                else:
                    obs = await dispatch(call, state, budget)   # 3) 执行+捕获错误
                messages.append(tool_result(call.id, obs))
                state.record(call, obs)
        elif resp.wants_finish:
            state.report = parse_report(resp)         # 模型自认完成
            state.done = True
        else:
            # 模型既没调工具也没收尾 → 视为"思考"，继续；超阈值则提示收尾
            messages.append(assistant(resp.text))

        # 4) 上下文管理：超长则摘要化旧观测，保留 plan 与 findings
        messages = compact(messages, state, cfg.ctx_budget)

    if not state.report:                              # 预算耗尽兜底
        state.report = await force_finish(state)

    # 5) 引用可核验层（§8）：逐条核对论点↔证据，剔除/标记幻觉引用
    state.report = await verify_report(state.report, state.findings)
    return state.report
```

**必须实现并能讲清的 5 个工程点：**
| # | 机制 | 为什么重要（面试点） |
|---|---|---|
| 1 | **工具由模型选**（`resp.tool_calls`） | 这是 agent 与 RAG 的分界线 |
| 2 | **错误恢复**：`dispatch` 包 try/except，把异常转成**结构化错误文本**回喂模型 | 工具失败时模型能换路/重试，而非整链崩溃 |
| 3 | **预算 + 防打转**：步数/token/费用上限 + 重复调用检测 | agent 最大风险是无限循环烧钱，必须有护栏 |
| 4 | **上下文管理**：旧观测摘要化、保留 findings | 长任务必然超窗，这是 agent 独有的真问题 |
| 5 | **可核验终止**：收尾后跑校验 | 把"可信"做成可验证的工程产物 |

---

## 6. 工具集设计（schema 即接口契约）

工具用 Pydantic 定义 schema，转成 OpenAI tools 格式喂给模型。**返回值必须结构化、可观测、带来源 id**。

| 工具 | 入参 | 出参（要点） | 说明 |
|---|---|---|---|
| `search_literature` | `query:str, k:int=6, filters?` | `[{chunk_id, doc_id, page, text, score}]` | 本地语料向量+关键词混合检索 |
| `read_document` | `doc_id:str, pages?:str` | `{title, sections:[{page,text}]}` | 打开某篇文献读更完整内容（多跳关键） |
| `web_search` | `query:str, k:int=5` | `[{title, url, snippet}]` | 联网，突破本地语料边界（可配置开关） |
| `python` | `code:str` | `{stdout, stderr, artifacts:[paths], ok:bool}` | **沙箱**执行：算数值/解析/画图 |
| `verify_claim` | `claim:str, citation_ids:[str]` | `{supported:bool, reason, score}` | 用引用证据核验论点是否成立 |
| `finish` | `report:ReportSchema` | 终止信号 | 产出结构化最终报告 |

**设计要求**：
- 每个工具有清晰 `description`，告诉模型**何时该用 / 不该用**（提示词工程的一部分）。
- 检索/读文返回的每个片段带稳定 `chunk_id`，供 `verify_claim` 与最终引用回溯。
- `python` 工具：默认**禁网、限时（如 20s）、限内存、在临时目录、产物白名单**；详见 §9。
- `search_literature` 只是**众多工具之一，不是必经主干**——这是脱离 RAG 的关键标志。

---

## 7. 状态与记忆

**工作记忆（单次任务，`AgentState`）**
- `plan`: 子问题 todo 列表，每项有 `status`(pending/done) 与发现；模型每步可读写 → **支持重规划**（标记完成 / 新增子问题）。计划是活的，不是死流程。
- `findings`: `[{claim, evidence:[chunk_id], confidence}]`。
- `scratchpad`: 自由笔记；`tool_history`: 调用与观测记录（供防打转与轨迹）。

**长期记忆（跨任务，可选）**
- 语料索引 + 历史 findings，可被后续问题复用。P2 以后再做，避免早期过度设计。

---

## 8. 可核验性（保留并强化的差异点）

- 最终报告里每个论点必须挂 `[chunk_id]`；`verify_report` 对每条论点调用 `verify_claim`，将**不被证据支持**的论点标红/降权/移除。
- **置信度有据可依**：由可复现信号组合而成——检索相关度分布、引用覆盖率（有引用论点占比）、`verify_claim` 通过率、（可选）自洽性采样一致度。**严禁硬编码魔法数字**。
- 在评测里画**校准曲线**（置信度 vs 实际正确率）证明置信度有意义。

---

## 9. 可靠性与安全工程（资深信号，别省）

- **预算 `Budget`**：`max_steps`、`max_tokens`、`max_usd`、单类工具次数上限；超限优雅收尾（`force_finish` 用已有 findings 产出"尽力而为"报告 + 明确说明局限）。
- **防打转**：对 `(tool_name, normalized_args)` 做指纹，连续/高频重复 → 注入纠偏提示或强制收尾。
- **错误恢复**：所有工具异常 → 结构化错误（类型+信息+建议）回喂模型，不抛到主循环外。
- **上下文压缩 `compact`**：超过上下文预算时，把较旧的工具观测摘要化（保留 doc_id/页码/关键数字），始终完整保留 `plan` 与 `findings`。
- **`python` 沙箱**：独立子进程；超时杀进程；默认禁网络；工作目录隔离到临时目录；只允许把产物写到指定 artifacts 目录；CPU/内存限制（`resource` 限额或容器）。**简历里要主动说明加固边界与未尽事项**（诚实 = 成熟）。
- **确定性与可复现**：记录每次运行的模型、温度、随机种子、预算、git commit，便于评测复现。

---

## 10. 评测体系（项目最稀缺、最加分的部分）

建一个**固定语料 + 基准题集**，让每次改动都能回归。

**基准集（`eval/benchmark.jsonl`，建议 25–40 题）**，覆盖四类难度：
1. 单跳事实题（"论文 X 的主要贡献"）
2. 跨文档比较题（"A 与 B 方法差异"）
3. 计算/定量题（需调用 `python`）
4. 证据不足题（正确行为是"声明信息不足"，测**是否会硬编**）

每题标注：参考答案要点（rubric）、期望命中的关键 `doc_id`/`chunk_id`、是否需要计算/联网。

**指标**
- **任务成功率**：LLM-as-judge 按 rubric 打分（关键题人工抽检校准）。
- **引用质量**：citation precision / recall（程序化计算，对照期望证据）。
- **忠实度 faithfulness**：论点是否被所引证据支持（`verify_claim` 聚合 + judge 抽检）。
- **轨迹/成本**：平均步数、工具调用合法率、冗余调用率、打转发生率、平均 token/费用/时延。
- **校准**：置信度-正确率曲线。

**对照实验（核心卖点）**：实现一个 `baseline/fixed_rag.py`（旧式固定流水线）跑同一基准集。预期结论并诚实呈现：
- 多跳/计算题：**Agent 任务成功率显著高于固定 RAG**；
- 单跳简单题：两者接近，但 **Agent 成本/时延更高**。
- → 能讲清"何时该用 agent、代价是什么" = 工程成熟度。

---

## 11. 可观测性与可视化（也是 demo 杀手锏）

- **轨迹日志**：每步写 jsonl（`step, thought, tool, args, observation_summary, tokens, usd, latency_ms`）。
- **实时流式**：FastAPI **SSE** 把 thought/tool_call/observation 推到前端——**"看着它一步步查、算、写"**，演示极有冲击力。
- **费用/时延仪表**：每次运行汇总总 token、总费用、总步数、各工具耗时。
- **简易 trace viewer**：读 jsonl 渲染时间线即可（HTML 单页或前端组件）。

---

## 12. 技术栈与选型理由

| 选型 | 用什么 | 理由 |
|---|---|---|
| 语言/并发 | Python 3.11 · asyncio | 生态成熟；agent 多为 IO 密集，异步要做对 |
| LLM 接入 | `openai` SDK（OpenAI 兼容）· 原生 tool-calling · 异步 · 重试/超时 | DeepSeek-V3 / Qwen2.5-Instruct（硅基流动）/ GLM-4 都兼容；自带流式与用量 |
| 结构化输出 | Pydantic v2 + tool-calling | 取代脆弱的"正则抠 JSON"，schema 校验 + 失败重试 |
| 向量检索 | FAISS（起步）抽象成接口，便于换 Chroma/Qdrant | 小数据简单可靠；接口化避免锁死 |
| Embedding | BGE-M3 / `bge-large-zh-v1.5`（**正确 pooling**）或托管 embedding | 用对池化方式，查询缓存 |
| PDF 解析 | PyMuPDF (`fitz`) | 文本+版面+图，轻量无重型依赖；**token 级切块**（非按字符） |
| 沙箱 | 受限子进程 + 超时/资源限制（可选容器） | demo 够用，且能讲清安全边界 |
| 服务 | FastAPI（全异步）+ SSE | 流式轨迹演示 |
| 工程化 | pytest · ruff · mypy · pre-commit · GitHub Actions · Dockerfile · structlog | 测试/CI/容器化是简历硬通货 |

> **关于 function-calling 兼容性**：优先选明确支持 tools 的模型；同时实现 ReAct 文本兜底，保证可移植与可演示。

---

## 13. 项目目录结构（在新空文件夹中按此创建）

```
sciresearch-agent/
├── README.md                  # 项目故事 + 架构图 + quickstart + 评测结果
├── pyproject.toml             # 依赖与工具配置（ruff/mypy/pytest）
├── Dockerfile
├── .env.example               # API key / 配置样例（不提交真实 key）
├── config.yaml                # 模型、预算、检索、工具开关
│
├── sciresearch/
│   ├── core/
│   │   ├── orchestrator.py     # ★ agent 主循环（§5）
│   │   ├── state.py            # AgentState / Budget / 防打转
│   │   ├── context.py          # compact() 上下文压缩
│   │   └── prompts.py          # system / tool 提示词
│   ├── tools/
│   │   ├── base.py             # Tool 抽象 + schema 导出 + dispatch
│   │   ├── search.py           # search_literature
│   │   ├── document.py         # read_document
│   │   ├── web.py              # web_search（可关）
│   │   ├── pyexec.py           # python 沙箱
│   │   ├── verify.py           # verify_claim
│   │   └── finish.py           # finish
│   ├── infra/
│   │   ├── llm.py              # LLMProvider：tool-calling/异步/重试/用量
│   │   ├── embeddings.py       # 正确 pooling + 缓存
│   │   ├── vectorstore.py      # 检索抽象（FAISS 实现）
│   │   ├── pdf.py              # PyMuPDF 解析 + token 切块
│   │   └── sandbox.py          # 子进程隔离
│   ├── schemas/                # Pydantic：Report/Citation/Evidence/ToolIO
│   ├── observability/
│   │   ├── tracer.py           # 轨迹 jsonl + 费用
│   │   └── stream.py           # SSE
│   ├── api/                    # FastAPI 路由（薄）
│   └── cli.py                  # 命令行跑单题，方便调试
│
├── baseline/
│   └── fixed_rag.py           # 对照用的固定流水线 RAG
│
├── eval/
│   ├── benchmark.jsonl        # 基准题集
│   ├── corpus/                # 固定论文语料（PDF）
│   ├── run_eval.py            # 跑全量评测 + 出指标
│   └── judge.py               # LLM-as-judge
│
├── scripts/
│   ├── ingest.py              # 建语料索引
│   └── demo.py
│
└── tests/                     # 单元/集成测试（工具、循环、预算、校验）
```

---

## 14. 数据 / 语料与基准集准备

- **固定语料**：选 10–20 篇公开 arXiv 论文（如 Transformer / BERT / RAG / LoRA / Mamba 等），放 `eval/corpus/`，用 `scripts/ingest.py` 建索引。**固定语料 = 评测可复现**。
- **基准题集**：按 §10 四类各出若干题，人工写 rubric 与期望证据。**这步别偷懒，它决定项目可信度。**

---

## 15. 分阶段里程碑 + 验收标准

| 阶段 | 交付 | 验收标准（必须满足才进入下一阶段） |
|---|---|---|
| **P0 脚手架**（0.5–1 天） | LLMProvider(tool-calling) + `search_literature`/`read_document` + 基础循环 + Budget | 能对**单跳题**跑通：模型自主调用检索→读文→产出带引用答案；预算上限生效 |
| **P1 真 agent**（2–3 天） | 加 `python`(沙箱)/`web_search`/`verify_claim`/`finish` + 重规划 + 错误恢复 + 防打转 | **多跳题与计算题**跑通；工具报错能恢复；无限循环被护栏拦截；引用经校验 |
| **P2 评测+可观测**（1–2 天） | 基准集 + `run_eval.py` + 指标 + `baseline/fixed_rag.py` 对照 + SSE 轨迹 | 产出一张**Agent vs 固定RAG**对照表（成功率/引用/成本）；前端能实时看轨迹 |
| **P3 进阶**（可选） | 多智能体编排 / 长期记忆 / 沙箱加固 / Docker+CI | 多 agent 并行子问题且汇总；CI 绿；一键 `docker run` 起服务 |

> **达到 P2 即为"优秀简历项目"**。P3 视时间选做。

---

## 16. 第一周可执行的构建顺序（给实施会话的 to-do）

1. 初始化仓库：`pyproject.toml`、`ruff/mypy/pytest`、`.env.example`、`config.yaml`、`README` 骨架。
2. `infra/llm.py`：实现 `LLMProvider.chat(messages, tools=...)`，支持 tool-calling、异步、超时、重试、用量统计；写一个最小冒烟测试。
3. `infra/embeddings.py` + `infra/vectorstore.py` + `infra/pdf.py`：建立 ingest → 索引 → 检索的最小闭环；`scripts/ingest.py` 能把 `eval/corpus/` 建成索引。
4. `tools/base.py` + `search.py` + `document.py`：定义 Tool 抽象、schema 导出、dispatch；接上向量库与 PDF。
5. `core/state.py`（含 Budget、防打转）+ `core/orchestrator.py`：实现 §5 主循环；`cli.py` 能跑单题。**→ P0 验收。**
6. `tools/pyexec.py`(+`infra/sandbox.py`)、`web.py`、`verify.py`、`finish.py`：补全工具；实现重规划与错误恢复；`schemas/report.py` 定义报告结构。**→ P1 验收。**
7. `observability/tracer.py` + `stream.py` + `api/`：轨迹日志、费用、SSE。
8. `baseline/fixed_rag.py` + `eval/`：基准集、judge、`run_eval.py`，跑出对照表。**→ P2 验收。**
9. 完善 `README`：项目故事（§1）、架构图、quickstart、**评测结果表**、demo 截图/录屏。

每步配最小测试；提交信息清晰；不引入未使用的依赖或抽象。

---

## 17. 设计决策与权衡记录（Decision Log，面试常被追问）

| 决策 | 选择 | 放弃的方案 / 权衡 |
|---|---|---|
| 编排方式 | LLM tool-calling 主循环 | 放弃固定流水线——它处理不了多跳/计算 |
| 是否用现成 agent 框架 | **不用**，手写主循环 | 框架黑盒、难定制护栏；手写更可控也更能讲清原理 |
| 检索的地位 | 降级为**工具之一** | 不再是必经主干，这是脱离 RAG 的关键 |
| 多/单模型 | 单模型 + 自校验 | 放弃"多模型集成投票"——无评测增益时它只是伪复杂 |
| 结构化输出 | Pydantic + tool-calling | 放弃正则抠 JSON（脆弱） |
| 置信度 | 由可复现信号组合 + 校准曲线 | 放弃硬编码魔法数字 |
| 自主边界 | Budget + 防打转 + 强制收尾 | 无边界 agent 会烧钱/打转 |
| 评测 | 自建基准 + 与固定RAG对照 | 放弃"只看 demo 好不好" |

---

## 18. 面试讲法 & 简历 bullet

**主线故事（30 秒版）**：
> 我先做了固定流水线的科研问答，发现它在多跳和计算类问题上必然失败——因为"研究"需要动态决策，而流程被写死了。于是我把流程拆成工具，交给 LLM 在工具调用循环里自主调度，并补齐预算控制、错误恢复、引用校验等让 agent 真正可靠的工程层；最后自建评测，量化证明 agent 在多跳/计算题上成功率显著更高，代价是更多 token 与时延。

**简历 bullet（实现后填真实数字）**：
- 设计并实现 LLM 驱动的 tool-calling 研究型 Agent（6 类工具：检索/读文/联网/沙箱代码执行/引用校验/收尾），含规划-重规划、错误恢复、预算与防打转护栏，多跳研究任务成功率 **_X%_**。
- 自建 Agent 评测基准与指标（任务成功率 / 引用 precision-recall / 忠实度 / 轨迹成本），与固定流水线 RAG 对照，多跳与计算类问题成功率相对提升 **_Z%_**，并量化其 token/时延代价。
- 实现可核验引用层与基于可复现信号的置信度校准，将无依据论点占比从 **_A%_** 降至 **_B%_**。
- 基于 SSE 的轨迹实时可观测 + token/费用追踪，支撑问题定位与成本治理；项目含 pytest/CI/Docker。

**面试避雷**：不写没真正用到的框架；不写"多模态/多模型集成"除非评测能证明其收益；强调"我做了取舍"而非"我堆了功能"。

---

## 19. 风险与对策
| 风险 | 对策 |
|---|---|
| 模型 function-calling 支持参差 | 选支持的模型 + ReAct 文本兜底 |
| `python` 工具安全 | 子进程隔离/超时/禁网/目录白名单；文档说明边界 |
| Agent 打转/烧钱 | Budget + 重复检测 + 强制收尾 |
| LLM-judge 评测不稳 | 固定 rubric + 关键题人工抽检 + 记录温度/种子 |
| 上下文超窗 | compact() 摘要化旧观测，保留 plan/findings |
| 范围蔓延（又变臃肿） | 严守 §2 非目标与 §0 原则，每个组件须"赚到"存在理由 |

---

## 20. 附录

**A. 报告 Schema（`schemas/report.py` 草案）**
```python
class Citation(BaseModel):
    id: int
    chunk_id: str
    doc_id: str
    page: int
    quote: str

class Claim(BaseModel):
    text: str
    citations: list[int]
    supported: bool          # 由 verify 填
    confidence: float

class Report(BaseModel):
    question: str
    summary: str             # 带 [n] 引用标记
    claims: list[Claim]
    citations: list[Citation]
    confidence: float        # 由可复现信号聚合
    limitations: str
    trajectory_id: str       # 关联轨迹日志
```

**B. config.yaml 关键项（草案）**
```yaml
model:
  provider: siliconflow        # OpenAI 兼容
  name: deepseek-ai/DeepSeek-V3 # 需支持 tool-calling
  temperature: 0.2
agent:
  max_steps: 12
  max_usd: 0.50
  max_tokens: 60000
  repeat_limit: 2              # 同一工具同参重复阈值
tools:
  web_search: false            # 默认关，需 key 再开
  python:
    timeout_s: 20
    allow_network: false
retrieval:
  k: 6
  rerank: false
```

**C. 一条"证明它是 agent"的样例轨迹**
> Q：比较论文 A、B 的注意力机制，并估算序列长 4096 时 FLOPs 差异。
```
think → 多跳+计算，拆：A机制/B机制/FLOPs公式/代入
search_literature("paper A attention") → A 片段
read_document(A, 3-5)                   → A 定义
search_literature("paper B attention") → B 片段
read_document(B, 4)                     → B 公式
web_search("attention FLOPs formula")   → 通用公式
python("L=4096; 计算并对比; 画图")       → 数值差 + 图
verify_claim("A 比 B 多 X FLOPs", [A,B]) → 通过
finish(report=对比报告+引用+图)
```
工具种类/顺序/次数均由模型现场决定，**无法用固定 if-else 复刻** —— 这就是 agent。

---

*实施时如遇取舍不定，回到 §0 的六条原则与 §2 的非目标判断。先把 P0/P1 的单 agent 闭环做扎实，再谈进阶。*
