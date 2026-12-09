import asyncio
import httpx
import pytest

from server.brain_readiness import BrainReadiness, model_loaded, validate_guard


def test_probe_checks_loaded_alias_without_inference(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "talkora-qwen:16k")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")

    async def run():
        def handler(request):
            assert request.method == "GET"
            assert request.url.path == "/api/ps"
            return httpx.Response(200, json={"models": [{"name": "talkora-qwen:16k"}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            assert await model_loaded(client)
    asyncio.run(run())


def test_readiness_coalesces_concurrent_probes_and_fails_closed():
    async def run():
        calls = 0
        async def probe():
            nonlocal calls
            calls += 1
            await asyncio.sleep(0)
            if calls == 1:
                return True
            raise httpx.ConnectError("private upstream error")
        health = BrainReadiness(probe=probe)
        assert await asyncio.gather(*(health.check() for _ in range(20))) == [True]*20
        assert calls == 1
        health.checked = 0
        assert await health.check() is False
        assert calls == 2
        health.draining = True
        assert await health.check() is False
    asyncio.run(run())


def test_guard_does_not_allow_wrong_model_or_missing_admission(monkeypatch):
    async def run():
        monkeypatch.setenv("TALKORA_PRODUCTION_VOICE_GUARD", "true")
        monkeypatch.setenv("TALKORA_SERVICE_KEY", "a"*40)
        monkeypatch.setenv("OLLAMA_MODEL", "talkora-qwen:16k")
        monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")
        monkeypatch.delenv("TALKORA_ENABLE_EXPERIMENTAL_CHAT", raising=False)
        monkeypatch.setenv("TALKORA_QWEN_ADMISSION_ENABLED", "false")
        with pytest.raises(RuntimeError, match="bounded Qwen"):
            validate_guard()
        monkeypatch.setenv("TALKORA_QWEN_ADMISSION_ENABLED", "true")
        validate_guard()
        monkeypatch.setenv("OLLAMA_MODEL", "unexpected")
        with pytest.raises(RuntimeError, match="approved Qwen"):
            validate_guard()
    asyncio.run(run())
