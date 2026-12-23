import os
from pathlib import Path

from server.runtime_env import load_runtime_env
from server import launch


def test_service_file_does_not_override_process_or_expand_secrets(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("TALKORA_TEST_SETTING=file\nTALKORA_TEST_SECRET=literal-${TOKEN}\n", encoding="utf-8-sig")
    monkeypatch.setenv("TALKORA_TEST_SETTING", "process")
    monkeypatch.delenv("TALKORA_TEST_SECRET", raising=False)
    load_runtime_env(env)
    assert os.environ["TALKORA_TEST_SETTING"] == "process"
    assert os.environ["TALKORA_TEST_SECRET"] == "literal-${TOKEN}"


def test_launcher_configuration_requires_key_and_canonical_model(monkeypatch, capsys):
    monkeypatch.setattr(launch, "load_runtime_env", lambda: None)
    monkeypatch.setenv("TALKORA_PRODUCTION_VOICE_GUARD", "false")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b-instruct")
    monkeypatch.delenv("TALKORA_SERVICE_KEY", raising=False)
    assert launch.main(["--check"]) == 1
    secret = "s" * 40
    monkeypatch.setenv("TALKORA_SERVICE_KEY", secret)
    assert launch.main(["--check"]) == 0
    monkeypatch.setenv("OLLAMA_MODEL", "talkora-qwen:16k")
    assert launch.main(["--check"]) == 1
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err


def test_launcher_only_one_worker_and_default_loopback(monkeypatch):
    monkeypatch.setattr(launch, "load_runtime_env", lambda: None)
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b-instruct")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("TALKORA_SERVICE_KEY", "s" * 40)
    monkeypatch.setenv("TALKORA_PRODUCTION_VOICE_GUARD", "false")
    calls = []
    monkeypatch.setattr(launch.uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert launch.main([]) == 0
    assert calls == [(("server.main:app",), {"host": "127.0.0.1", "port": 8002, "workers": 1, "access_log": False})]
