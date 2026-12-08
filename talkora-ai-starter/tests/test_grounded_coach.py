import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from server.grounded_coach import Class2GroundedContext, GroundedCoach, build_prompt, validate_message
from server.main import app


def packet():
    return dict(version=1, grade=2, lessonKey="g02-l01",
                activityKey="class2-l01-v1-vocab-glad",
                reviewStatus="draft", sourceStatus="unverified", sourceChapter="1.1",
                objectives=["Understand glad."], introduction="Glad means happy.",
                listeningInput=None, question="What does glad mean?",
                hints={"en": "Think of a happy feeling.", "hi": "खुश होना", "mr": "आनंदी असणे"},
                learner={"attempts": 2, "supported": 1, "independent": 0},
                strategy="RETEACH")


def test_prompt_uses_real_supplied_data_not_synthetic_fixture():
    context = Class2GroundedContext.model_validate(packet())
    prompt = build_prompt(context, "mr", "मला समजत नाही")
    data = json.loads(prompt["messages"][1]["content"])
    assert data["curriculum"]["objectives"] == ["Understand glad."]
    assert data["curriculum"]["learner"]["attempts"] == 2
    assert data["curriculum"]["hints"] == {"en": "Think of a happy feeling.", "mr": "आनंदी असणे"}
    assert "Class 2" in prompt["messages"][0]["content"]
    assert data["studentSpeech"] == "मला समजत नाही"
    assert "studentName" not in json.dumps(prompt)


@pytest.mark.parametrize("change", [
    {"grade": 5}, {"lessonKey": "g02-l02"}, {"activityKey": "class2-l01-v1-independent-feeling"},
    {"reviewStatus": "approved"}, {"strategy": "INDEPENDENT_CHECK"}, {"studentId": "private"},
])
def test_invalid_context_fails_closed(change):
    with pytest.raises(ValidationError):
        Class2GroundedContext.model_validate({**packet(), **change})


@pytest.mark.parametrize("message", [
    {"message": "Glad means happy.", "xp": 99},
    {"message": "What is your home address?"},
    {"message": "You got it. Perfect!"},
    {"message": "*smiles* Glad means happy."},
    {"message": "One question? Another question?"},
])
def test_invalid_model_output_is_rejected(message):
    with pytest.raises(ValueError):
        validate_message(json.dumps(message), "en")


def test_requested_language_requires_support_wording():
    with pytest.raises(ValueError):
        validate_message('{"message":"Glad means happy."}', "hi")
    assert validate_message(json.dumps({"message": "Glad म्हणजे आनंदी."}), "mr")


def test_mocked_local_inference_and_context():
    def handler(request):
        assert request.url == httpx.URL("http://127.0.0.1:11434/api/chat")
        payload = json.loads(request.content)
        assert payload["options"]["num_ctx"] == 16384
        assert payload["keep_alive"] == -1
        assert payload["think"] is False
        return httpx.Response(200, json={"message": {"content": '{"message":"Glad means happy."}'}})
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await GroundedCoach(client=client).respond(
                Class2GroundedContext.model_validate(packet()), "en", "What does glad mean?")
    assert asyncio.run(run()) == "Glad means happy."


def test_existing_route_requires_key_flag_and_scope(monkeypatch):
    key = "test-only-key-" + "a" * 32
    monkeypatch.setenv("TALKORA_SERVICE_KEY", key)
    monkeypatch.setenv("TALKORA_ENV", "test")
    monkeypatch.setenv("TALKORA_CLASS2_QWEN_PILOT", "false")
    body = {"grade": 2, "levelId": "g02-l01", "studentMessage": "मला समजत नाही",
            "preferredExplanationLanguage": "English", "class2Context": packet()}
    client = TestClient(app)
    headers = {"X-Talkora-Service-Key": key}
    assert client.post("/v1/brain/respond", json=body).status_code == 401
    assert client.post("/v1/brain/respond", json=body, headers=headers).status_code == 403
    monkeypatch.setenv("TALKORA_CLASS2_QWEN_PILOT", "true")
    async def coach(self, context, language, transcript):
        assert context.learner.attempts == 2
        assert language == "mr"
        return "Glad म्हणजे आनंदी."
    monkeypatch.setattr(GroundedCoach, "respond", coach)
    assert client.post("/v1/brain/respond", json={**body, "studentName": "Private"}, headers=headers).status_code == 422
    result = client.post("/v1/brain/respond", json=body, headers=headers)
    assert result.status_code == 200
    assert result.json()["message"] == "Glad म्हणजे आनंदी."
    assert result.json()["activityComplete"] is False
    assert result.json()["memoryUpdates"] == []
    monkeypatch.setenv("TALKORA_ENV", "production")
    assert client.post("/v1/brain/respond", json=body, headers=headers).status_code == 403
