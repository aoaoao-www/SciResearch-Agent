"""Typed configuration: merges config.yaml (tunable knobs) with .env (secrets/endpoints).

Strings of the form ``${ENV_VAR}`` in config.yaml are resolved from the environment
(after loading .env). This keeps secrets out of code and out of the committed yaml.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

_ENV_PATTERN = re.compile(r"^\$\{(\w+)\}$")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ModelConfig(BaseModel):
    base_url: str
    api_key: str
    name: str
    temperature: float = 0.2
    request_timeout_s: float = 120
    max_retries: int = 3
    price_per_1m_input: float = 0.0
    price_per_1m_output: float = 0.0


class EmbeddingConfig(BaseModel):
    base_url: str
    api_key: str
    name: str
    dim: int = 1024
    batch_size: int = 32
    cache_dir: str = ".cache/embeddings"


class PythonToolConfig(BaseModel):
    timeout_s: float = 20
    allow_network: bool = False
    max_output_chars: int = 8000
    memory_mb: int = 1024


class ToolsConfig(BaseModel):
    web_search: bool = False
    web_backend: str = "tavily"
    tavily_api_key: str | None = None
    python: PythonToolConfig = Field(default_factory=PythonToolConfig)


class AgentConfig(BaseModel):
    max_steps: int = 12
    max_usd: float = 0.50
    max_tokens: int = 60000
    repeat_limit: int = 2
    tool_call_limits: dict[str, int] = Field(default_factory=dict)
    ctx_token_budget: int = 24000


class RetrievalConfig(BaseModel):
    index_dir: str = ".index"
    corpus_dir: str = "eval/corpus"
    k: int = 6
    hybrid: bool = True
    hybrid_alpha: float = 0.6
    fusion: str = "rrf"  # "rrf" | "minmax"
    rerank: bool = False
    rerank_model: str = "BAAI/bge-reranker-v2-m3"  # cross-encoder on the embedding provider
    rerank_candidates: int = 30  # retrieve this many, then rerank down to k
    contextual_chunks: bool = True  # embed "title › section" + chunk (clean text kept for display)
    chunk_tokens: int = 400
    chunk_overlap: int = 60
    # PDF parser: "pymupdf" (light, fast, raw text) or "mineru" (layout-aware: correct
    # reading order, tables as markdown, extracted figures). MinerU needs the heavy install.
    parser: str = "pymupdf"
    mineru_backend: str = "pipeline"  # CPU-friendly; vlm/hybrid need a VLM/GPU
    mineru_lang: str = "en"
    mineru_cache_dir: str = ".cache/mineru"  # where MinerU parse outputs (md/json/images) land


class VisionConfig(BaseModel):
    base_url: str
    api_key: str
    name: str
    enabled: bool = True
    request_timeout_s: float = 120
    max_image_mb: float = 8.0


class ObservabilityConfig(BaseModel):
    trace_dir: str = "runs"
    log_level: str = "INFO"


class Config(BaseModel):
    model: ModelConfig
    embedding: EmbeddingConfig
    agent: AgentConfig = Field(default_factory=AgentConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    vision: VisionConfig | None = None  # populated from .env if a vision model is configured
    # Independent judge for claim verification (cross-model check). None => reuse the main model.
    verify: ModelConfig | None = None
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)

    def abs_path(self, rel: str) -> Path:
        """Resolve a config-relative path against the project root."""
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p


def _resolve_env(node: object) -> object:
    """Recursively replace ``${VAR}`` leaves with environment values."""
    if isinstance(node, dict):
        return {k: _resolve_env(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve_env(v) for v in node]
    if isinstance(node, str):
        m = _ENV_PATTERN.match(node.strip())
        if m:
            var = m.group(1)
            val = os.environ.get(var)
            if val is None:
                raise RuntimeError(
                    f"config.yaml references ${{{var}}} but it is not set in the "
                    f"environment or .env file."
                )
            return val
        return node
    return node


@lru_cache(maxsize=1)
def get_config(config_path: str | None = None) -> Config:
    """Load and cache the merged configuration.

    .env is loaded first so ``${VAR}`` placeholders in config.yaml resolve.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    resolved = _resolve_env(raw)
    assert isinstance(resolved, dict)

    # Tavily key lives only in .env (it is a secret, not a knob).
    tools = resolved.setdefault("tools", {})
    tools.setdefault("tavily_api_key", os.environ.get("TAVILY_API_KEY"))

    # Vision model (for read_figure) is optional — only enabled if configured in .env.
    if "vision" not in resolved:
        vm, vb, vk = (
            os.environ.get("VISION_MODEL"),
            os.environ.get("DASHSCOPE_BASE_URL"),
            os.environ.get("DASHSCOPE_API_KEY"),
        )
        if vm and vb and vk:
            resolved["vision"] = {"base_url": vb, "api_key": vk, "name": vm}

    # Independent verification judge (cross-model check → less self-preference bias). Defaults to
    # the DASHSCOPE/Qwen model also used for vision, so verification doesn't share the main model's
    # blind spots. Override with VERIFY_MODEL / VERIFY_BASE_URL / VERIFY_API_KEY.
    if "verify" not in resolved:
        jm = os.environ.get("VERIFY_MODEL") or os.environ.get("VISION_MODEL")
        jb = os.environ.get("VERIFY_BASE_URL") or os.environ.get("DASHSCOPE_BASE_URL")
        jk = os.environ.get("VERIFY_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
        if jm and jb and jk:
            resolved["verify"] = {"base_url": jb, "api_key": jk, "name": jm}

    return Config.model_validate(resolved)
