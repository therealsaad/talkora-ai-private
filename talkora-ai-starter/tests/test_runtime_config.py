from server.runtime_config import ollama_model, ollama_url, local_ollama_url

import pytest


def test_explicit_installed_model_is_shared(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "talkora-qwen:16k")
    assert ollama_model() == ollama_model(grounded=True) == "talkora-qwen:16k"


def test_canonical_default_uses_one_installed_model(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert ollama_model() == "talkora-qwen:16k"
    assert ollama_model(grounded=True) == "talkora-qwen:16k"


def test_local_runtime_rejects_remote_model_host(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://localhost:11434/")
    assert local_ollama_url() == "http://localhost:11434"
    monkeypatch.setenv("OLLAMA_URL", "https://example.invalid")
    assert ollama_url() == "https://example.invalid"
    with pytest.raises(ValueError):
        local_ollama_url()
