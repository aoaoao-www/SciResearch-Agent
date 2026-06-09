"""Assemble the active tool set from config. Tools gated by config (web/python) are
only registered when enabled — the model can only call what actually exists."""

from __future__ import annotations

from sciresearch.config import Config
from sciresearch.tools.base import Tool, ToolRegistry
from sciresearch.tools.document import ReadDocumentTool
from sciresearch.tools.finish import FinishTool
from sciresearch.tools.plan import UpdatePlanTool
from sciresearch.tools.search import SearchLiteratureTool


def build_registry(cfg: Config) -> ToolRegistry:
    tools: list[Tool] = [
        SearchLiteratureTool(),
        ReadDocumentTool(),
        UpdatePlanTool(),
    ]

    # P1 tools — registered only when their dependencies/config allow.
    try:
        from sciresearch.tools.pyexec import PythonTool

        tools.append(PythonTool())
    except ImportError:
        pass

    try:
        from sciresearch.tools.verify import VerifyClaimTool

        tools.append(VerifyClaimTool())
    except ImportError:
        pass

    if cfg.tools.web_search and cfg.tools.tavily_api_key:
        try:
            from sciresearch.tools.web import WebSearchTool

            tools.append(WebSearchTool())
        except ImportError:
            pass

    if cfg.vision is not None and cfg.vision.enabled:
        from sciresearch.tools.figure import ReadFigureTool

        tools.append(ReadFigureTool())

    # finish is always last so it reads as the terminal action.
    tools.append(FinishTool())
    return ToolRegistry(tools)
