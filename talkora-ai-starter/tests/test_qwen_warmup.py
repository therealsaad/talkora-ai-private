import asyncio
import json

import httpx
import pytest

from server.qwen_warmup import warm_request


def test_warmup_uses_installed_model_without_student_data(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b-instruct")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")

    def handler(request):
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b-instruct", "context_length": 16384}]})
        assert request.url.path == "/api/generate"
        assert json.loads(request.content) == {
            "model": "qwen3:4b-instruct", "stream": False,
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



def test_warmup_local_client_ignores_environment_proxy(monkeypatch):
    from server import qwen_warmup
    monkeypatch.setenv('TALKORA_QWEN_ADMISSION_ENABLED', 'false')
    monkeypatch.setenv('OLLAMA_URL', 'http://127.0.0.1:11434')
    real_client = httpx.AsyncClient
    options = {}

    def client(**kwargs):
        options.update(kwargs)
        return real_client(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={'models': [{'name': 'qwen3:4b-instruct', 'context_length': 16384}]} if request.url.path == '/api/ps' else {'done': True})), **kwargs)

    monkeypatch.setattr(qwen_warmup.httpx, 'AsyncClient', client)
    assert asyncio.run(qwen_warmup.warm_model())['ready']
    assert options['trust_env'] is False
    assert options['follow_redirects'] is False


def test_warmup_never_claims_configured_context_when_runner_differs(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b-instruct")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"models": [{"name": "qwen3:4b-instruct", "context_length": 4096}]} if request.url.path == "/api/ps" else {"done": True}))) as client:
            with pytest.raises(ValueError, match="context mismatch"):
                await warm_request(client)
    asyncio.run(run())
