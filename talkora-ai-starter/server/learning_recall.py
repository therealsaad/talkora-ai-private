"""Minimal advisory learning history from the authorized Node database.

No student ID, free text, grade score, raw transcript, or write authority.
Counts describe recorded observations, not validated mastery.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LearningRecall(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    version: Literal[1]
    scope: Literal["ACTIVITY", "LESSON"]
    attempts: int = Field(ge=0, le=8)
    recordedDifficulties: int = Field(ge=0, le=8)
    attemptsWithHints: int = Field(ge=0, le=8)
    supportedObservations: int = Field(ge=0, le=32)
    independentObservations: int = Field(ge=0, le=32)
    daysSinceAttempt: int | None = Field(ge=0, le=3650)
    advice: Literal["NO_HISTORY", "MODEL_AGAIN", "GUIDED_PRACTICE", "REVISIT", "CONTINUE"]

    @model_validator(mode="after")
    def counts_agree(self):
        if self.recordedDifficulties > self.attempts or self.attemptsWithHints > self.attempts:
            raise ValueError("Inconsistent recall counts")
        if self.attempts == 0 and self.daysSinceAttempt is not None:
            raise ValueError("Unexpected attempt date")
        return self


RECALL_POLICY = (
    "Historical learningRecall is bounded server-recorded practice data, not a grade, "
    "personality judgment, current correctness, or proof of mastery. "
    "MODEL_AGAIN: explain differently with a concrete example. "
    "GUIDED_PRACTICE: offer one small scaffold. REVISIT: briefly refresh the current concept. "
    "CONTINUE or NO_HISTORY: follow the current strategy. "
    "Do not mention history counts, dates, or labels to the learner. "
    "Current lesson facts, evidence restrictions and the current question take precedence. "
)
