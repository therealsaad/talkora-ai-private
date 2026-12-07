"""Grade policies are shared prompt inputs, never grade or publication grants."""
import pytest

from server.grade_profiles import GRADE_PROFILES, grade_profile, teaching_policy
from server.class1_adaptive import SYSTEM_INSTRUCTIONS


def test_every_grade_has_a_distinct_teaching_profile():
    assert set(GRADE_PROFILES) == set(range(11))
    assert len({p.approach for p in GRADE_PROFILES.values()}) == 11
    assert grade_profile(0).label == "KG"
    assert grade_profile(5).label == "Class 5"
    assert grade_profile(10).label == "Class 10"


@pytest.mark.parametrize("grade", range(11))
def test_shared_multilingual_safety_and_grade_context(grade):
    policy = teaching_policy(grade)
    assert grade_profile(grade).approach in policy
    assert "English, Hindi or Marathi" in policy
    assert "Keep English as the learning target" in policy
    assert "not assumed ability" in policy
    assert "claim mastery or change progress" in policy
    assert "authorized objective" in policy


@pytest.mark.parametrize("grade", [-1, 11, True, False, "5", 5.0, None])
def test_invalid_grade_rejected(grade):
    with pytest.raises(ValueError, match="Unsupported teaching grade"):
        grade_profile(grade)


def test_kg_and_class_five_have_different_pedagogy():
    assert "playful actions" in teaching_policy(0)
    assert "how and why" in teaching_policy(5)
    assert "without baby talk" in teaching_policy(5)


def test_existing_class_one_hint_prompt_inherits_profile():
    assert SYSTEM_INSTRUCTIONS.startswith(teaching_policy(1))
    assert "maximum 12 words" in SYSTEM_INSTRUCTIONS
