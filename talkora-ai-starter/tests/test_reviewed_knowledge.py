import asyncio
import json

import httpx
import pytest
from pydantic import ValidationError

from server import reviewed_knowledge as knowledge
from server.grounded_coach import Class2GroundedContext, GroundedCoach, build_prompt

# Synthetic original teaching facts. These review assertions exist only in tests.
SOURCE = {"book": "Synthetic English book", "edition": "test-only",
          "chapter": "1.1", "printedPageStart": 1, "printedPageEnd": 2}


def packet(**overrides):
    return {**dict(version=1, grade=2, lessonKey="g02-l01",
                   activityKey="class2-l01-v1-vocab-glad", reviewStatus="approved",
                   sourceStatus="verified", sourceChapter="1.1", sourceIdentity=SOURCE,
                   objectives=["Understand glad."], introduction="Feelings at school.",
                   listeningInput=None, question="What does glad mean?",
                   hints={"en": "Think of a happy feeling.", "hi": "खुश", "mr": "आनंदी"},
                   learner={"attempts": 1, "supported": 0, "independent": 0},
                   strategy="GUIDE"), **overrides}


def card(**overrides):
    return {**dict(cardId="glad-example", grade=2, lessonKey="g02-l01",
                   activityKey="class2-l01-v1-vocab-glad", objective="Understand glad.",
                   source=SOURCE, printedPage=1, pdfPage=11,
                   pdfUrl="https://ebooks.ebalbharati.in/pdfs/203060001.pdf",
                   sourceSha256="a"*64, rightsReference="synthetic test only",
                   reviewedByRole="teacher", reviewedAt="2026-01-01T00:00:00Z",
                   status="approved", facts={"en": "Glad is a happy feeling.",
                                             "hi": "Glad का मतलब खुश होना है।",
                                             "mr": "Glad म्हणजे आनंदी असणे."}), **overrides}


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "cards.json"
    monkeypatch.setattr(knowledge, "PACK_PATH", path)
    monkeypatch.setenv("TALKORA_REVIEWED_KNOWLEDGE_ENABLED", "true")
    def write(cards):
        path.write_text(json.dumps({"version": 1, "cards": cards}), encoding="utf-8")
    return write


def test_exact_scope_and_requested_language_only(store):
    store([card(), card(cardId="wrong-edition", source={**SOURCE, "edition": "other"}),
           card(cardId="wrong-activity", activityKey="class2-l01-v1-vocab-holiday"),
           card(cardId="wrong-objective", objective="Another objective."),
           card(cardId="missing-marathi", facts={"en": "Only English."})])
    context = Class2GroundedContext.model_validate(packet())
    payload = build_prompt(context, "mr", "मला समजत नाही")
    data = json.loads(payload["messages"][1]["content"])["curriculum"]["reviewedKnowledge"]
    assert len(data) == 1
    assert data[0]["cardId"] == "glad-example"
    assert data[0]["pdfPage"] == 11
    assert set(data[0]["facts"]) == {"en", "mr"}
    assert "rightsReference" not in json.dumps(data)


def test_no_cross_grade_retrieval_and_result_bound():
    pack = knowledge.ReviewedPack.model_validate({"version": 1, "cards": [
        card(cardId="a"), card(cardId="b"), card(cardId="c"),
        card(cardId="grade-five", grade=5, lessonKey="g05-l01"),
    ]})
    result = knowledge.retrieve_cards(pack, grade=2, lesson_key="g02-l01",
        activity_key="class2-l01-v1-vocab-glad",
        source=knowledge.SourceIdentity.model_validate(SOURCE),
        objectives=["Understand glad."], query="glad", language="en")
    assert [c["cardId"] for c in result] == ["a", "b"]


def test_disabled_missing_or_draft_context_never_injects_cards(store, monkeypatch):
    context = Class2GroundedContext.model_validate(packet())
    assert knowledge.knowledge_for_context(context, "en", "glad") == []
    store([card()])
    old = Class2GroundedContext.model_validate(packet(sourceIdentity=None))
    draft = Class2GroundedContext.model_validate(packet(reviewStatus="draft",
        sourceStatus="unverified", sourceIdentity=None))
    assert knowledge.knowledge_for_context(old, "en", "glad") == []
    assert knowledge.knowledge_for_context(draft, "en", "glad") == []
    monkeypatch.setenv("TALKORA_REVIEWED_KNOWLEDGE_ENABLED", "false")
    assert knowledge.knowledge_for_context(context, "en", "glad") == []


@pytest.mark.parametrize("bad", [
    {"status": "draft"}, {"printedPage": 3}, {"sourceSha256": "bad"},
    {"pdfUrl": "https://example.org/book.pdf"}, {"rightsReference": " "},
    {"facts": {"en": "What is your home address?"}},
])
def test_rejects_unreviewed_or_invalid_cards(bad):
    with pytest.raises(ValidationError):
        knowledge.ReviewedCard.model_validate(card(**bad))


def test_source_identity_requires_matching_approved_context():
    with pytest.raises(ValidationError):
        Class2GroundedContext.model_validate(packet(sourceChapter="2.1"))
    with pytest.raises(ValidationError):
        Class2GroundedContext.model_validate(packet(reviewStatus="draft"))


def test_actual_coach_prompt_includes_retrieved_facts(store):
    store([card()])
    def handler(request):
        prompt = json.loads(request.content)
        data = json.loads(prompt["messages"][1]["content"])
        assert data["curriculum"]["reviewedKnowledge"][0]["facts"]["en"] == "Glad is a happy feeling."
        assert "raw PDF" not in json.dumps(data)
        return httpx.Response(200, json={"message": {"content": '{"message":"Glad means happy."}'}})
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await GroundedCoach(client=client).respond(
                Class2GroundedContext.model_validate(packet()), "en", "What is glad?")
    assert asyncio.run(run()) == "Glad means happy."
