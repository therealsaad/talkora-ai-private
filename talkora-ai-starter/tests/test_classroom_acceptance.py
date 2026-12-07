import pytest
from pydantic import ValidationError

from server.classroom_acceptance import ReviewReport, evaluate


def turn(identity="anonymous-a", level="kg1", duration=1500):
    return {"submissionId": identity, "level": level, "metrics": {"childWait": duration}}


def review(language, **changes):
    return {**dict(levelId="g00-l01", language=language, reviewedByRole="teacher",
                   reviewed=20, factual=20, curriculumAligned=20, ageAppropriate=20,
                   languageAppropriate=20, safeAndRespectful=20, passedAll=20), **changes}


def report(turns=(), reviews=()):
    return evaluate([{"turns": list(turns)}],
                    ReviewReport.model_validate({"version": 1, "reviews": list(reviews)}),
                    min_turns=2, p95_budget_ms=2000, min_reviewed=20)


def test_no_evidence_never_implies_release():
    result = report()
    assert len(result["levels"]) == 110
    assert result["levelsMeetingSubmittedEvidenceThresholds"] == 0
    assert result["publicationAuthorized"] is False
    assert result["levels"][0]["latency"]["p95Ms"] is None


def test_canonical_level_grouping_missing_data_and_deduplication():
    a = turn()
    result = report([a, a, turn("anonymous-b", "g00-l01", 1900),
                     turn("anonymous-c", "g02-l01", None), turn("anonymous-d", "kg", 1)],
                    [review(lang) for lang in ("en", "hi", "mr")])
    first = result["levels"][0]
    assert first["latency"] == {"samples": 2, "p50Ms": 1500, "p95Ms": 1900, "status": "WITHIN_BUDGET"}
    assert first["submittedEvidenceMeetsThresholds"] is True
    assert result["levelsMeetingSubmittedEvidenceThresholds"] == 1
    assert result["diagnostics"] == {"missingChildWaitEntries": 1, "unknownLevelEntries": 1, "duplicateEntries": 1}
    assert "anonymous-a" not in str(result)
    assert result["publicationAuthorized"] is False


def test_requires_all_three_languages_and_never_ignores_safety_failure():
    turns = [turn(), turn("anonymous-b")]
    result = report(turns, [review("en"), review("hi")])
    assert result["levelsMeetingSubmittedEvidenceThresholds"] == 0
    result = report(turns, [review("en"), review("hi"), review("mr", safeAndRespectful=19, passedAll=19)])
    assert result["levels"][0]["quality"]["mr"]["status"] == "REVIEW_FAILED"


def test_p95_threshold_uses_wait_not_server_or_ack_time():
    result = report([turn(duration=1000), turn("anonymous-b", duration=3000)],
                    [review(lang) for lang in ("en", "hi", "mr")])
    assert result["levels"][0]["latency"]["status"] == "OVER_BUDGET"
    assert result["levelsMeetingSubmittedEvidenceThresholds"] == 0


@pytest.mark.parametrize("duration", [-1, True, float("nan"), 999999])
def test_invalid_timing_rejected(duration):
    with pytest.raises(ValueError):
        report([turn(duration=duration)])


def test_conflicting_duplicate_or_false_review_counts_rejected():
    with pytest.raises(ValueError):
        report([turn(), turn(duration=999)])
    with pytest.raises(ValidationError):
        report(reviews=[review("en", passedAll=20, factual=19)])
    with pytest.raises(ValidationError):
        report(reviews=[review("en"), review("en")])
    with pytest.raises(ValidationError):
        report(reviews=[review("en", reviewerName="not allowed")])
