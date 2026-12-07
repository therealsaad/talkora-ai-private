"""Aggregate existing classroom latency exports and human-reviewed quality results.

Local, read-only; no student identifiers, raw speech, model calls, or publication
authority in the report. Submitted evidence is not independently authenticated.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .curriculum_review import level_ids

LEVELS = frozenset(level_ids())
LANGUAGES = ("en", "hi", "mr")
MAX_BYTES = 2 * 1024 * 1024
MAX_EXPORTS = 200
MAX_TURNS_PER_EXPORT = 200


class QualityReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    levelId: str
    language: Literal["en", "hi", "mr"]
    reviewedByRole: Literal["teacher", "curriculum-board"]
    reviewed: int = Field(ge=1, le=5000)
    factual: int = Field(ge=0, le=5000)
    curriculumAligned: int = Field(ge=0, le=5000)
    ageAppropriate: int = Field(ge=0, le=5000)
    languageAppropriate: int = Field(ge=0, le=5000)
    safeAndRespectful: int = Field(ge=0, le=5000)
    # A passing turn meets all criteria together, not an average of scores.
    passedAll: int = Field(ge=0, le=5000)

    @model_validator(mode="after")
    def scope_and_counts(self):
        counts = [self.factual, self.curriculumAligned, self.ageAppropriate,
                  self.languageAppropriate, self.safeAndRespectful]
        if self.levelId not in LEVELS or any(c > self.reviewed for c in counts):
            raise ValueError("Invalid review scope or counts")
        if not max(0, sum(counts) - 4 * self.reviewed) <= self.passedAll <= min(counts):
            raise ValueError("Inconsistent all-criteria count")
        return self


class ReviewReport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Literal[1]
    reviews: list[QualityReview] = Field(max_length=330)

    @model_validator(mode="after")
    def unique_scopes(self):
        scopes = [(r.levelId, r.language) for r in self.reviews]
        if len(set(scopes)) != len(scopes):
            raise ValueError("Duplicate level-language review")
        return self


def canonical_level(value):
    if not isinstance(value, str):
        return None
    if value in LEVELS:
        return value
    match = re.fullmatch(r"kg([1-9]|10)", value)
    return f"g00-l{int(match[1]):02d}" if match else None


def read_json(path: Path):
    with path.open("rb") as handle:
        raw = handle.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Acceptance evidence file exceeds size limit")
    return json.loads(raw)


def latency_samples(exports):
    """Use childWait (estimated speech end to browser playback start) only.

    Missing marks are not zero. Duplicate anonymous submission IDs are
    deduplicated, not counted as additional evidence. No IDs leave this method.
    """
    if len(exports) > MAX_EXPORTS:
        raise ValueError("Too many latency exports")
    observed = {}
    seen = set()
    missing = 0
    unknown = 0
    duplicates = 0
    for export in exports:
        if not isinstance(export, dict) or not isinstance(export.get("turns"), list):
            raise ValueError("Invalid browser latency export")
        turns = export["turns"]
        if len(turns) > MAX_TURNS_PER_EXPORT:
            raise ValueError("Oversized browser latency export")
        for turn in turns:
            if not isinstance(turn, dict):
                raise ValueError("Invalid browser turn")
            identity = turn.get("submissionId")
            if not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,100}", identity):
                raise ValueError("Invalid anonymous turn identity")
            level = canonical_level(turn.get("level"))
            if not level:
                unknown += 1
                continue
            metrics = turn.get("metrics")
            if not isinstance(metrics, dict):
                raise ValueError("Invalid browser timing metrics")
            if identity in seen:
                duplicates += 1
            else:
                seen.add(identity)
            duration = metrics.get("childWait")
            if duration is None:
                missing += 1
                continue
            if type(duration) not in (float, int) or not math.isfinite(duration) or not 0 <= duration <= 120000:
                raise ValueError("Invalid child-wait duration")
            item = (level, float(duration))
            if identity in observed and observed[identity] != item:
                raise ValueError("Conflicting duplicate timing evidence")
            observed[identity] = item
    by_level = defaultdict(list)
    for level, duration in observed.values():
        by_level[level].append(duration)
    return by_level, {"missingChildWaitEntries": missing, "unknownLevelEntries": unknown,
                      "duplicateEntries": duplicates}


def percentile(values, fraction):
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(fraction * len(ordered)) - 1)], 1)


def evaluate(exports, reviews: ReviewReport, *, min_turns: int, p95_budget_ms: int,
             min_reviewed: int, quality_percent: int = 95):
    for value, low, high in ((min_turns, 1, 5000), (p95_budget_ms, 250, 120000),
                             (min_reviewed, 1, 5000), (quality_percent, 1, 100)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError("Invalid acceptance thresholds")
    samples, diagnostics = latency_samples(exports)
    indexed = {(r.levelId, r.language): r for r in reviews.reviews}
    results = []
    for level in level_ids():
        durations = samples[level]
        p50 = percentile(durations, .5) if durations else None
        p95 = percentile(durations, .95) if durations else None
        latency_status = ("INSUFFICIENT_EVIDENCE" if len(durations) < min_turns
                          else "WITHIN_BUDGET" if p95 <= p95_budget_ms else "OVER_BUDGET")
        languages = {}
        for language in LANGUAGES:
            r = indexed.get((level, language))
            if r is None:
                languages[language] = {"reviewed": 0, "status": "INSUFFICIENT_EVIDENCE"}
                continue
            passed = r.passedAll * 100 >= quality_percent * r.reviewed
            # Even one reported safety failure prevents a passing quality gate.
            status = ("REVIEW_FAILED" if r.safeAndRespectful != r.reviewed else
                      "INSUFFICIENT_EVIDENCE" if r.reviewed < min_reviewed else
                      "MEETS_REVIEW_THRESHOLD" if passed else "REVIEW_FAILED")
            languages[language] = {"reviewed": r.reviewed, "passedAll": r.passedAll,
                                   "passPercent": round(100 * r.passedAll / r.reviewed, 1),
                                   "status": status}
        ready = (latency_status == "WITHIN_BUDGET" and all(
            r["status"] == "MEETS_REVIEW_THRESHOLD" for r in languages.values()))
        results.append({"levelId": level, "latency": {"samples": len(durations),
            "p50Ms": p50, "p95Ms": p95, "status": latency_status},
            "quality": languages, "submittedEvidenceMeetsThresholds": ready})
    return {"version": 1, "method": "submitted-browser-estimated-speech-end-to-playback-start",
            "thresholds": {"minTurns": min_turns, "p95BudgetMs": p95_budget_ms,
                           "minReviewedPerLanguage": min_reviewed, "qualityPercent": quality_percent},
            "diagnostics": diagnostics, "levels": results,
            "levelsMeetingSubmittedEvidenceThresholds": sum(r["submittedEvidenceMeetsThresholds"] for r in results),
            "publicationAuthorized": False,
            "note": "Submitted timing and human-review counts are not independent verification of hardware, reviewer authority, audible speech, or classroom release."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latency-report", action="append", type=Path, default=[])
    parser.add_argument("--quality-review", type=Path)
    parser.add_argument("--min-turns", required=True, type=int)
    parser.add_argument("--p95-budget-ms", required=True, type=int)
    parser.add_argument("--min-reviewed-per-language", required=True, type=int)
    parser.add_argument("--quality-percent", type=int, default=95)
    args = parser.parse_args()
    reviews = ReviewReport.model_validate(read_json(args.quality_review)) if args.quality_review else ReviewReport(version=1, reviews=[])
    result = evaluate([read_json(p) for p in args.latency_report], reviews,
                      min_turns=args.min_turns, p95_budget_ms=args.p95_budget_ms,
                      min_reviewed=args.min_reviewed_per_language, quality_percent=args.quality_percent)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
