import io
import wave

import httpx
from server.runtime_check import check_runtime, VOICE


def wav():
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\x00\x00" * 8000)
    return output.getvalue()


def test_local_probe_and_actual_generation_contract(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "test-model")
    calls = []
    def handler(request):
        calls.append((request.method, request.url.port, request.url.path))
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "test-model"}]})
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": '{"message":"Glad means happy."}'}})
        if request.url.port == 8002:
            return httpx.Response(200, json={"status": "ok", "model": "test-model"})
        if request.url.path == "/health":
            return httpx.Response(200, json={"ttsVoiceId": VOICE, "ttsProvider": "priya",
                                           "ttsModelAvailable": True, "ttsReady": True})
        return httpx.Response(200, content=wav(), headers={"x-talkora-voice-id": VOICE})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert check_runtime(client)["ok"]
        assert all(method == "GET" for method, _, _ in calls)
        report = check_runtime(client, generate=True)
    assert report["ok"]
    assert report["checks"]["generatePriya"]["durationSeconds"] == 1.0
    assert ("POST", 11434, "/api/chat") in calls
    assert ("POST", 8001, "/v1/tts") in calls


def test_missing_model_or_incorrect_voice_does_not_attempt_generation(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "missing")
    def handler(request):
        assert request.method == "GET"
        return httpx.Response(200, json={"models": [], "status": "ok", "model": "missing",
                                        "ttsVoiceId": "old", "ttsReady": True})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        report = check_runtime(client, generate=True)
    assert not report["ok"]
    assert not report["checks"]["ollamaModels"]["ok"]
    assert not report["checks"]["priyaReadiness"]["ok"]
