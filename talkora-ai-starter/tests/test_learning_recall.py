import json

import pytest
from pydantic import ValidationError

from server.grounded_coach import GroundedContext, build_prompt
from server.learning_recall import LearningRecall


def recall(**kwargs):
    return {**dict(version=1, scope="ACTIVITY", attempts=3,
                   recordedDifficulties=2, attemptsWithHints=1,
                   supportedObservations=1, independentObservations=0,
                   daysSinceAttempt=8, advice="MODEL_AGAIN"), **kwargs}


def context(grade, **kwargs):
    return GroundedContext.model_validate({
        "version": 1, "grade": grade, "objectives": ["Describe a familiar object."],
        "introduction": "Describe its color.", "listeningInput": None,
        "question": "What color is it?", "hints": {"en": "Look at the color.", "hi": None, "mr": None},
        "learner": {"attempts": 1, "supported": 0, "independent": 0}, "strategy": "GUIDE",
        **kwargs,
    })


@pytest.mark.parametrize("grade", range(11))
def test_shared_prompt_can_use_recall_for_every_grade(grade):
    payload = build_prompt(context(grade, learningRecall=recall()), "en", "Not sure.")
    data = json.loads(payload["messages"][1]["content"])
    assert data["curriculum"]["learningRecall"] == recall()
    assert "not a grade" in payload["messages"][0]["content"]
    assert "studentId" not in json.dumps(data)


@pytest.mark.parametrize("overrides", [
    {"studentId": "private"}, {"transcript": "private"},
    {"recordedDifficulties": 4}, {"attemptsWithHints": 4},
    {"advice": "MASTERED"}, {"attempts": True}, {"daysSinceAttempt": -1},
    {"attempts": 0, "recordedDifficulties": 0, "attemptsWithHints": 0},
])
def test_recall_schema_rejects_unbounded_or_invalid_data(overrides):
    with pytest.raises(ValidationError):
        LearningRecall.model_validate(recall(**overrides))


def test_old_context_keeps_previous_prompt_shape():
    payload = build_prompt(context(2), "en", "Help.")
    assert "learningRecall" not in json.loads(payload["messages"][1]["content"])["curriculum"]
