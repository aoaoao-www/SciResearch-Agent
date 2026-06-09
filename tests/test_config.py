import pytest
from sciresearch.config import _resolve_env


def test_resolve_env_substitutes(monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret")
    node = {"a": "${MY_KEY}", "b": ["${MY_KEY}", "literal"], "c": 5}
    out = _resolve_env(node)
    assert out == {"a": "secret", "b": ["secret", "literal"], "c": 5}


def test_resolve_env_missing_raises():
    with pytest.raises(RuntimeError):
        _resolve_env({"a": "${DEFINITELY_NOT_SET_VAR_XYZ}"})


def test_resolve_env_ignores_non_placeholder():
    assert _resolve_env("plain string") == "plain string"
    assert _resolve_env("$NOTBRACED") == "$NOTBRACED"
