"""LangGraph orchestration variant — an alternative to the hand-written loop in core/.

Optional: requires the ``langgraph`` extra (``uv sync --extra langgraph``). It reuses every
tool, guardrail, and the verifier; only the control-flow substrate differs.
"""
