# SciResearch-Agent

给定一个科研问题，Agent 自主规划步骤、按需调用工具（检索 / 读全文 / 看图表 / 算数值 / 核验引用），多步推进，产出**每条结论带可验证引用**的研究报告。

> 不是 RAG 套壳。RAG 的控制流是代码写死的；这里的控制流由 LLM 在工具调用循环里自己决定。

---

## 为什么要做这个

固定流水线 RAG（检索一次 → 拼上下文 → 生成）有三个绕不过去的问题：

- **多跳问题**：比较两篇论文的方法，一次检索拿不全两篇的关键段落
- **需要计算**：问"序列长 4096 的注意力 FLOPs 是 Mamba 的几倍"，RAG 没有"算一下"的能力  
- **信息不足也硬答**：不会判断"我现在的证据够不够"，要么瞎猜要么重复上下文

根因是把"研究"这件需要动态决策的事硬塞进了静态流程。解法是把流程拆成工具，让模型自己决定现在该搜、该读、该算还是该收尾，同时补齐让它可靠运行的工程层。

---

## 快速开始

```bash
# 安装依赖（uv 管理虚拟环境，不影响其他项目）
uv sync --extra dev

# 配置密钥
cp .env.example .env   # 填入 LLM / embedding / 视觉模型的 API key

# 下载论文语料并建索引
uv run python scripts/fetch_corpus.py   # 从 arXiv 下载 CV/OD 论文
uv run sciresearch ingest               # MinerU 解析 + 建 FAISS/BM25 索引

# 提问
uv run sciresearch ask "Compare how DETR and RT-DETR each solve end-to-end detection"

# 多智能体模式（复杂多部分问题）
uv run sciresearch ask --multi "Summarize the core mechanism of DETR, GLIP, and SAM respectively"

# 交互式对话
uv run sciresearch chat

# Web 界面（含实时轨迹流）
uv run uvicorn sciresearch.api.app:app
# 打开 http://127.0.0.1:8000
```

---

## 主要功能

**推理层**
- 工具调用主循环，全手写，零框架依赖
- 步数 / token / 费用三维预算 + 死循环检测
- 上下文超窗时自动压缩历史观测
- 单 / 多智能体自动路由（按问题复杂度判断）

**检索层**
- MinerU 版面感知解析（正确处理双栏、抽取图表、输出章节大纲）
- 稠密（BGE-M3）+ 稀疏（BM25）混合检索，RRF 融合
- cross-encoder 重排（bge-reranker-v2-m3）
- `read_document` 按章节/页定向阅读；`read_figure` 路由视觉模型看图表，文本描述回注主链

**可信度**
- 每条论点绑定 `chunk_id`，系统确定性重写为编号引用，虚构引用自动拦截
- 独立裁判模型（跨厂商）逐条核验"论点—证据"蕴含关系，未获支持的结论就地标注 `⚠`
- 置信度由引用覆盖率 / 检索相关度 / 核验通过率三类可复现信号合成，不是模型自报

**可观测性**
- 每次运行写轨迹 `runs/{id}.jsonl`（逐步 tool/args/观测/延迟）
- SSE 实时把思考过程推到前端
- 多轮会话记忆持久化到 SQLite

---

## 架构

```
用户问题
   │
   ▼
Agent Orchestrator（LLM tool-calling 主循环）
   │  预算管控 · 防打转 · 上下文压缩 · 错误恢复
   │
   ├─ search_literature   混合检索 + 重排
   ├─ read_document        按章节/页精读
   ├─ read_figure          视觉模型看图表
   ├─ python               沙箱计算
   ├─ web_search           联网补充背景
   ├─ verify_claim         中途自检论点
   └─ finish               提交结构化报告
          │
          ▼
     独立裁判模型逐条核验
          │
          ▼
     Report（编号引用 + 置信度 + limitations）
```

---

## 评测

自建基准（25 题 / 5 类，`eval/benchmark_rs.jsonl`），在 20 篇 CV/OD 论文上对照**固定 RAG 基线**（同款检索栈，单次检索直接生成，无迭代）。联网关闭，同一封闭语料。

| | Agent | 固定 RAG 基线 |
|---|---|---|
| 总成功率（rubric ≥ 0.75） | **92%** (23/25) | 64% (16/25) |
| 跨文档多跳 | **60%** (3/5) | 20% (1/5) |
| 单跳 / 计算 / 弃答 | 1.00 | 0.80–1.00 |
| 平均 rubric 得分 | **0.95** | 0.72 |
| 忠实度（可回答题） | **85%** | 0%（不自校验） |
| 引用召回率 | **100%** | — |
| p50 token / 时延 | 72k / 121s | 2.6k / 4.8s |

多跳推理是 agent 相对固定 RAG 差距最大的地方（+40pp），也是做这个的主要理由。代价是约 28× token 和 25× 时延，单跳简单问题不值得上 agent。

复跑：`uv run python eval/run_rs.py`

### 公开基准：HotpotQA

自建基准的结论在公开多跳问答基准上同样成立。取 HotpotQA distractor 验证集 200 题（bridge / comparison 各 100），每题用其自带的 10 段干扰段落建临时索引，agent 与固定 RAG 在同一上下文下作答（zero-shot，不微调），按官方 token-level F1 / EM 评分。

| | Agent | 固定 RAG 基线 |
|---|---|---|
| F1（overall） | **0.554** | 0.354 |
| EM（overall） | **0.455** | 0.170 |
| F1（bridge / 实体跳转） | **0.441** | 0.214 |
| F1（comparison / 比较判断） | **0.667** | 0.494 |

Agent 相对固定 RAG 全面领先 **+20pp F1 / +28pp EM**，与自建基准方向一致——多步检索-推理对多跳问题的增益不是数据集特有的。

复跑：`uv run python -m eval.run_hotpot`（`--resume <json>` 可从中断处续跑）

---

## 项目结构

```
sciresearch/
  core/        # 主循环 · 多智能体 · 会话记忆 · 状态/预算 · 报告 · 引用核验
  tools/       # 8 个工具（检索/阅读/图表/计算/联网/核验/规划/收尾）
  infra/       # LLM · embedding · FAISS+BM25 · 重排 · 视觉 · MinerU · 分块
  api/         # FastAPI 多轮对话 + SSE 实时轨迹
  schemas/     # Report · Citation · Claim · StoredChunk
baseline/
  fixed_rag.py # 对照用固定流水线 RAG
eval/
  benchmark_rs.jsonl  # 自建 25 题评测基准
  run_rs.py           # 自建基准评测脚本
  run_hotpot.py       # HotpotQA 公开基准评测脚本
  judge.py            # LLM-as-Judge
scripts/
  fetch_corpus.py     # 从 arXiv 下载论文
  ingest.py           # 建索引入口
```

---

## 配置

`.env.example` 列出了所有必填项。核心三项：

```
DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / LLM_MODEL   # 主推理模型（OpenAI 兼容）
EMBEDDING_API_KEY / EMBEDDING_BASE_URL              # BGE-M3 embedding
DASHSCOPE_API_KEY / VISION_MODEL                   # 视觉模型（read_figure，可选）
```

PDF 解析器在 `config.yaml` 里切换：`parser: mineru`（版面感知）或 `parser: pymupdf`（轻量快速）。

---

## 开发

```bash
uv run pytest
uv run ruff check .
uv run mypy sciresearch
```

MIT License
