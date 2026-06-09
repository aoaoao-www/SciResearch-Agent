import pytest
from sciresearch.infra.sandbox import Sandbox


@pytest.mark.asyncio
async def test_compute(tmp_path):
    res = await Sandbox(timeout_s=15).run("print(2**10)", tmp_path)
    assert res.ok
    assert res.stdout.strip() == "1024"
    assert res.returncode == 0


@pytest.mark.asyncio
async def test_runtime_error_captured(tmp_path):
    res = await Sandbox(timeout_s=15).run("x = 1/0", tmp_path)
    assert not res.ok
    assert "ZeroDivisionError" in res.stderr


@pytest.mark.asyncio
async def test_network_blocked(tmp_path):
    code = "import socket\ntry:\n  socket.socket()\nexcept OSError as e:\n  print('BLOCKED', e)"
    res = await Sandbox(timeout_s=15, allow_network=False).run(code, tmp_path)
    assert "BLOCKED" in res.stdout
    assert "disabled" in res.stdout


@pytest.mark.asyncio
async def test_timeout(tmp_path):
    res = await Sandbox(timeout_s=1).run("while True:\n    pass", tmp_path)
    assert res.timed_out
    assert not res.ok


@pytest.mark.asyncio
async def test_artifacts(tmp_path):
    code = "open('out.txt','w').write('hi')"
    res = await Sandbox(timeout_s=15).run(code, tmp_path)
    assert res.ok
    assert any(a.endswith("out.txt") for a in res.artifacts)
