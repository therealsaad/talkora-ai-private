import pytest
from fastapi.testclient import TestClient

from server.main import app
from server.grounded_coach import GroundedCoach
from server.curriculum_review import level_ids
from test_grounded_coach import packet


def request_for(level_id):
    grade = int(level_id[1:3])
    data = packet()
    for key in ("sourceChapter", "sourceStatus", "reviewStatus"):
        data.pop(key)
    data.update(grade=grade, lessonKey=level_id, activityKey="approved-support-example",
                revision="test-v1", reviewStatus="approved", supportOnly=True,
                sourceStatus="original")
    return {"grade": grade, "levelId": level_id, "studentMessage": "Please explain.",
            "sharedContext": data}


@pytest.fixture
def enabled(monkeypatch):
    key = "a" * 40
    monkeypatch.setenv("TALKORA_SERVICE_KEY", key)
    monkeypatch.setenv("TALKORA_SHARED_BRAIN_ENABLED", "true")
    monkeypatch.setenv("TALKORA_SHARED_BRAIN_LEVELS", ",".join(level_ids()))
    async def coach(self, context, language, transcript):
        return "Glad means happy."
    monkeypatch.setattr(GroundedCoach, "respond", coach)
    return TestClient(app), {"X-Talkora-Service-Key": key}


@pytest.mark.parametrize("level_id", level_ids())
def test_all_canonical_levels_share_support_contract(level_id, enabled):
    client, headers = enabled
    result = client.post("/v1/brain/respond", json=request_for(level_id), headers=headers)
    assert result.status_code == 200, result.text
    assert result.json()["activityComplete"] is False
    assert result.json()["memoryUpdates"] == []


def test_level_gate_and_unsupported_context_fail_closed(enabled, monkeypatch):
    client, headers = enabled
    body = request_for("g10-l10")
    assert client.post("/v1/brain/respond", json=body).status_code == 401
    monkeypatch.setenv("TALKORA_SHARED_BRAIN_LEVELS", "g00-l01")
    assert client.post("/v1/brain/respond", json=body, headers=headers).status_code == 403
    monkeypatch.setenv("TALKORA_SHARED_BRAIN_LEVELS", "g10-l10")
    for update in ({"grade": 9}, {"reviewStatus": "draft"}, {"supportOnly": False},
                   {"sourceStatus": "verified"}, {"studentId": "private"}):
        invalid = {**body, "sharedContext": {**body["sharedContext"], **update}}
        assert client.post("/v1/brain/respond", json=invalid, headers=headers).status_code == 422
    assert client.post("/v1/brain/respond", json={**body, "studentName": "Private"}, headers=headers).status_code == 422
    monkeypatch.setenv("TALKORA_SHARED_BRAIN_ENABLED", "false")
    assert client.post("/v1/brain/respond", json=body, headers=headers).status_code == 403
