"""Retrieve bounded original teaching facts from an operator-reviewed local pack.

Raw PDF indexes are never used here. A review record is an operator assertion,
not a legal or educational certification. Node authorizes lesson scope.
"""
from __future__ import annotations

import os
import unicodedata
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from .curriculum_knowledge import ROOT, official_url, terms
from .teaching import UNSAFE, requests_private_data

PACK_PATH = ROOT / "datasets" / "curriculum-knowledge" / "reviewed-cards.json"
MAX_PACK_BYTES = 256 * 1024
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]


class StrictData(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class SourceIdentity(StrictData):
    book: str = Field(min_length=1, max_length=160)
    edition: str = Field(min_length=1, max_length=80)
    chapter: str = Field(min_length=1, max_length=80)
    printedPageStart: int = Field(ge=1, le=500)
    printedPageEnd: int = Field(ge=1, le=500)

    @model_validator(mode="after")
    def page_range(self):
        if self.printedPageEnd < self.printedPageStart:
            raise ValueError("Invalid source page range")
        return self


class OriginalFacts(StrictData):
    en: Text
    hi: Text | None = None
    mr: Text | None = None

    @field_validator("en", "hi", "mr")
    @classmethod
    def safe_fact(cls, value):
        if value is not None and (
            UNSAFE.search(value) or requests_private_data(value)
            or any(unicodedata.category(c).startswith("C") for c in value)
        ):
            raise ValueError("Rejected knowledge wording")
        return value


class ReviewedCard(StrictData):
    cardId: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    grade: int = Field(ge=1, le=10)
    lessonKey: str = Field(pattern=r"^g(?:0[1-9]|10)-l(?:0[1-9]|10)$")
    activityKey: str = Field(min_length=1, max_length=96)
    objective: Text
    source: SourceIdentity
    printedPage: int = Field(ge=1, le=500)
    pdfPage: int = Field(ge=1, le=500)
    pdfUrl: str = Field(max_length=200)
    sourceSha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    rightsReference: str = Field(min_length=1, max_length=200)
    reviewedByRole: Literal["teacher", "curriculum-board"]
    reviewedAt: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    status: Literal["approved"]
    facts: OriginalFacts

    @model_validator(mode="after")
    def source_scope(self):
        official_url(self.pdfUrl)
        if not self.source.printedPageStart <= self.printedPage <= self.source.printedPageEnd:
            raise ValueError("Knowledge card outside source page range")
        if not self.lessonKey.startswith(f"g{self.grade:02d}-"):
            raise ValueError("Knowledge card grade mismatch")
        if not self.rightsReference.strip():
            raise ValueError("Missing rights reference")
        return self


class ReviewedPack(StrictData):
    version: Literal[1]
    cards: list[ReviewedCard] = Field(max_length=200)

    @model_validator(mode="after")
    def unique_ids(self):
        if len({card.cardId for card in self.cards}) != len(self.cards):
            raise ValueError("Duplicate knowledge card")
        return self


def read_pack() -> ReviewedPack | None:
    try:
        with PACK_PATH.open("rb") as handle:
            raw = handle.read(MAX_PACK_BYTES + 1)
    except FileNotFoundError:
        return None
    except OSError:
        raise ValueError("Reviewed knowledge unavailable") from None
    if len(raw) > MAX_PACK_BYTES:
        raise ValueError("Reviewed knowledge pack exceeds size limit")
    return ReviewedPack.model_validate_json(raw)


def retrieve_cards(pack: ReviewedPack, *, grade: int, lesson_key: str,
                   activity_key: str, source: SourceIdentity,
                   objectives: list[str], query: str, language: str) -> list[dict]:
    """Exact authorization scope first; rank only eligible cards by overlap."""
    if language not in ("en", "hi", "mr"):
        raise ValueError("Unsupported knowledge language")
    query_terms = set(terms(query[:1000]))
    candidates = []
    for card in pack.cards:
        if (card.grade != grade or card.lessonKey != lesson_key
                or card.activityKey != activity_key or card.source != source
                or card.objective not in objectives):
            continue
        support = getattr(card.facts, language)
        # A Hindi/Marathi request only receives cards with reviewed support
        # in that language; otherwise the caller's existing context remains.
        if support is None:
            continue
        words = set(terms(card.facts.en + " " + support))
        candidates.append((len(words & query_terms), card, support))
    candidates.sort(key=lambda item: (-item[0], item[1].cardId))
    return [{
        "cardId": card.cardId,
        "printedPage": card.printedPage,
        "pdfPage": card.pdfPage,
        "facts": {"en": card.facts.en, language: support},
    } for _, card, support in candidates[:2]]


def knowledge_for_context(context, language: str, transcript: str) -> list[dict]:
    # Only the authorized Class 2 support path uses retrieval in this slice.
    if (os.getenv("TALKORA_REVIEWED_KNOWLEDGE_ENABLED", "").lower() != "true"
            or getattr(context, "grade", None) != 2
            or getattr(context, "lessonKey", None) != "g02-l01"
            or getattr(context, "reviewStatus", None) != "approved"
            or getattr(context, "sourceStatus", None) != "verified"
            or getattr(context, "sourceIdentity", None) is None):
        return []
    pack = read_pack()
    if pack is None:
        return []
    return retrieve_cards(pack, grade=context.grade, lesson_key=context.lessonKey,
                          activity_key=context.activityKey, source=context.sourceIdentity,
                          objectives=context.objectives, query=context.question + " " + transcript[:500],
                          language=language)
