import asyncio
import json

import httpx
import pytest

from server.qwen_warmup import warm_request


def test_warmup_uses_installed_model_without_student_data(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "talkora-qwen:16k")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")

    def handler(request):
        assert request.url.path == "/api/generate"
        assert json.loads(request.content) == {
            "model": "talkora-qwen:16k", "stream": False,
            "keep_alive": -1, "options": {"num_ctx": 16384},
        }
        return httpx.Response(200, json={"done": True})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            assert (await warm_request(client))["ready"] is True

    asyncio.run(run())


def test_unconfirmed_warmup_is_not_ready(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"done": False}))) as client:
            with pytest.raises(ValueError):
                await warm_request(client)

    asyncio.run(run())
