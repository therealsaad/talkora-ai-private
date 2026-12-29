"""Versioned teacher-turn contract; only reviewed manifests may be registered."""
import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .bridge_security import require_bridge_key
from .guided_coach import generate_teacher_reply

router = APIRouter()

VERSION = 'teacher-turn-v2'
SOCIAL_PROMPT = 'Respond directly and warmly to the greeting or courtesy. Do not teach or grade this social turn.'
RESTRICTED_PROMPT = 'Give only brief encouragement without answers.'
SOCIAL_WORDS = frozenset(('Assalamualaikum', 'Hello', 'Good morning', 'Good afternoon',
    'Good evening', 'Namaste', 'Namaskar', 'How are you', 'Thank you', 'Goodbye'))
OBSERVATIONS = frozenset(('The learner completed the speaking task.', 'The learner made a speaking attempt.'))
HELLO = json.loads(Path(__file__).with_name('teacher_hello_manifest.json').read_text(encoding='utf-8'))
COLOURS = json.loads(Path(__file__).with_name('teacher_colours_manifest.json').read_text(encoding='utf-8'))
# Explicitly registered server-owned metadata, never an arbitrary lesson from a client.
LESSONS = {lesson['lessonId']: lesson for lesson in (HELLO, COLOURS)}

# Shared staff-only coaching scopes from the same mirrored rubric registry.
# They receive only categorical observations, never a student's answer.
from .universal_semantic_answer import REGISTRY_ROWS, reviewed_staff_flags

STAFF_LESSONS = {}
for row in REGISTRY_ROWS['baseline'] + REGISTRY_ROWS['curriculum'] + REGISTRY_ROWS['drafts']:
    lesson_id = row['lessonId']
    if lesson_id in LESSONS:
        continue
    if not (lesson_id.startswith('spoken-v2-g02-') or row.get('audience') in ('staff', 'staff-draft')):
        continue
    grade = int(lesson_id.split('-g')[1].split('-l')[0])
    unit = STAFF_LESSONS.setdefault(lesson_id, {
        'lessonId': lesson_id, 'revision': row['revision'], 'title': row.get('title', f'Class {grade} English practice'),
        'ageBand': 'school age', 'steps': {}})
    if unit['revision'] != row['revision'] or row['stepId'] in unit['steps']:
        raise ValueError('Conflicting staff teacher scope')
    unit['steps'][row['stepId']] = {'independent': False}
LESSONS.update(STAFF_LESSONS)

class TeacherTurnRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    version: Literal['teacher-turn-v2']
    lessonId: str = Field(pattern=r'^spoken-v2-g(?:0[1-9]|10)-l(?:0[1-9]|[1-9][0-9])$')
    revision: str = Field(pattern=r'^[a-z0-9][a-z0-9-]{0,63}$')
    stepId: str = Field(min_length=1, max_length=100)
    utterance: str = Field(min_length=1, max_length=240)
    locale: Literal['en', 'hi', 'mr']
    intent: Literal['conversation', 'accepted', 'encouragement', 'social']

class TeacherReply(BaseModel):
    model_config = ConfigDict(extra='forbid')
    prompt: str
    utterance: str
    locale: Literal['en', 'hi', 'mr']
    mode: Literal['conversation', 'accepted', 'encouragement']

def resolve_teacher_turn(req: TeacherTurnRequest) -> tuple[TeacherReply, str, str]:
    lesson = LESSONS.get(req.lessonId)
    if not lesson or req.revision != lesson['revision']:
        raise ValueError('Unregistered lesson revision')
    step = lesson['steps'].get(req.stepId)
    if not step:
        raise ValueError('Unregistered speaking step')
    if req.lessonId in STAFF_LESSONS:
        if req.intent != 'encouragement' or any(os.getenv(flag) != 'true' for flag in reviewed_staff_flags(req)):
            raise ValueError('Reviewed staff scope requires restricted encouragement')
    # Colours permits neutral observations and separately opted-in canonical
    # social words only. Never allow free child speech or assessment targets.
    if req.lessonId == COLOURS['lessonId'] and req.intent != 'encouragement':
        if req.intent != 'social' or os.getenv('TALKORA_COLOURS_SOCIAL_ENABLED') != 'true':
            raise ValueError('Colours requires restricted encouragement or a canonical social turn')
    if req.intent == 'social':
        if req.utterance not in SOCIAL_WORDS:
            raise ValueError('Social turn must be canonical')
        prompt, mode = SOCIAL_PROMPT, 'conversation'
    elif req.intent == 'encouragement':
        if req.utterance not in OBSERVATIONS:
            raise ValueError('Restricted observation required')
        prompt, mode = RESTRICTED_PROMPT, 'encouragement'
    else:
        if step['independent']:
            raise ValueError('Independent recall requires restricted observation')
        teacher_question = re.fullmatch(r"(?:what is your name|what's your name|your name please|आपका नाम क्या है|तुमचं नाव काय आहे)[?.! ]*", req.utterance.strip(), re.I)
        name_step = any('name' in t or 'i am' in t for t in step['targets'])
        if (name_step and not teacher_question) or re.search(r"\b(?:i am|i'm|my name is)\s+", req.utterance, re.I):
            raise ValueError('Name exercise requires restricted observation')
        prompt = (step['text'] + ' Learning focus: ' + ', '.join(step['targets']) + '.')[:240]
        mode = req.intent
    return TeacherReply(prompt=prompt, utterance=req.utterance, locale=req.locale, mode=mode), lesson['title'], lesson['ageBand']

@router.post('/v2/brain/teacher-turn', dependencies=[Depends(require_bridge_key)])
async def teacher_turn(req: TeacherTurnRequest):
    if os.getenv('TALKORA_GUIDED_CONVERSATION_ENABLED', '').lower() != 'true' or os.getenv('TALKORA_GUIDED_QWEN_ENABLED', '').lower() != 'true':
        raise HTTPException(403, 'Teacher conversation disabled')
    if len(os.getenv('TALKORA_SERVICE_KEY', '')) < 32:
        raise HTTPException(503, 'Teacher authentication required')
    try:
        resolved, title, age = resolve_teacher_turn(req)
    except ValueError:
        raise HTTPException(422, 'Teacher turn not registered or permitted') from None
    try:
        # Select a reviewed phrase for restricted scopes; legacy Hello keeps its
        # existing inference schema, validation and response contract.
        if (req.lessonId == COLOURS['lessonId'] or req.lessonId in STAFF_LESSONS) and req.intent == 'encouragement':
            reply = await asyncio.wait_for(generate_teacher_reply(resolved, title, age, select_restricted=True), timeout=7)
        else:
            reply = await asyncio.wait_for(generate_teacher_reply(resolved, title, age), timeout=7)
    except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(502, 'Teacher reply unavailable') from None
    return {'version': VERSION, 'reply': reply}


# Semantic evaluation is separate from spoken feedback. Initially only
# supported, non-personal Hello vocabulary questions are registered.
# The transport receives a short, bounded English vocabulary phrase, never
# audio, identity, free-form child speech or independent assessment answers.
from .semantic_answer import SemanticRequest, evaluate_semantic_answer

@router.post('/v2/brain/semantic-answer', dependencies=[Depends(require_bridge_key)])
async def semantic_answer(req: SemanticRequest):
    if os.getenv('TALKORA_SEMANTIC_EVALUATION_ENABLED') != 'true' or os.getenv('TALKORA_GUIDED_QWEN_ENABLED') != 'true':
        raise HTTPException(403, 'Semantic evaluation disabled')
    if len(os.getenv('TALKORA_SERVICE_KEY', '')) < 32:
        raise HTTPException(503, 'Teacher authentication required')
    lesson = LESSONS.get(req.lessonId)
    step = lesson['steps'].get(req.stepId) if lesson and req.revision == lesson['revision'] else None
    # Current Colours manifest intentionally contains no grading data. Never
    # infer permission to evaluate from its encouragement registration.
    if not step or req.lessonId != HELLO['lessonId'] or step.get('independent') or len(step.get('targets', [])) != 1 or not step.get('text', '').startswith(('What ', 'Who ')):
        raise HTTPException(422, 'Semantic step not registered')
    try:
        verdict = await asyncio.wait_for(evaluate_semantic_answer(step['targets'][0], step['text'], req.phrase), timeout=4)
    except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(502, 'Semantic evaluation unavailable') from None
    return {'version': req.version, 'lessonId': req.lessonId, 'revision': req.revision, 'stepId': req.stepId, 'verdict': verdict}


# V1 remains available for existing pilot clients. V2 requires an independently
# registered rubric and a second opt-in; encouragement grants no assessment access.
from .universal_semantic_answer import (UniversalSemanticRequest, resolve_rubric,
    evaluate_universal_answer, lesson_wide_flags, semantic_capabilities, is_intelligence_candidate)

@router.get('/v2/brain/semantic-capabilities', dependencies=[Depends(require_bridge_key)])
async def get_semantic_capabilities():
    if len(os.getenv('TALKORA_SERVICE_KEY', '')) < 32:
        raise HTTPException(503, 'Teacher authentication required')
    return semantic_capabilities()


@router.post('/v2/brain/semantic-answer-v2', dependencies=[Depends(require_bridge_key)])
async def universal_semantic_answer(req: UniversalSemanticRequest):
    flags = ('TALKORA_UNIVERSAL_SEMANTIC_ENABLED', 'TALKORA_SEMANTIC_EVALUATION_ENABLED',
             'TALKORA_GUIDED_QWEN_ENABLED')
    intelligence_candidate = is_intelligence_candidate(req)
    if intelligence_candidate:
        flags += ('TALKORA_SEMANTIC_INTELLIGENCE_V2_ENABLED',)
    flags += lesson_wide_flags(req)
    flags += reviewed_staff_flags(req)
    disabled = [name for name in flags if os.getenv(name) != 'true']
    log = logging.getLogger('uvicorn.error')
    if disabled:
        log.warning('Universal semantic disabled flags=%s', ','.join(disabled))
        raise HTTPException(403, 'Universal semantic evaluation disabled')
    if len(os.getenv('TALKORA_SERVICE_KEY', '')) < 32:
        log.warning('Universal semantic service credential not configured')
        raise HTTPException(503, 'Teacher authentication required')
    try:
        resolve_rubric(req, allow_intelligence=intelligence_candidate)
    except ValueError:
        log.warning('Universal semantic registration rejected')
        raise HTTPException(422, 'Semantic expression not registered') from None
    try:
        verdict = await asyncio.wait_for(
            evaluate_universal_answer(req, allow_intelligence=intelligence_candidate), timeout=4)
    except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        # Only the exception class/status, never its body, URL or learner phrase.
        status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        log.warning('Universal semantic inference unavailable reason=%s upstreamStatus=%s',
                    type(exc).__name__, status)
        raise HTTPException(502, 'Semantic evaluation unavailable') from None
    return {'version': req.version, 'lessonId': req.lessonId, 'revision': req.revision, 'stepId': req.stepId, 'verdict': verdict}


# Synthetic operator-only negative fixtures: no student route calls this endpoint.
@router.post('/v2/brain/semantic-negative-probe', dependencies=[Depends(require_bridge_key)])
async def semantic_negative_probe(req: UniversalSemanticRequest):
    flags = ('TALKORA_GUIDED_QWEN_ENABLED', 'TALKORA_SEMANTIC_EVALUATION_ENABLED',
             'TALKORA_UNIVERSAL_SEMANTIC_ENABLED', 'TALKORA_SEMANTIC_NEGATIVE_PROBE_ENABLED')
    flags += lesson_wide_flags(req)
    flags += reviewed_staff_flags(req)
    if any(os.getenv(flag) != 'true' for flag in flags):
        raise HTTPException(403, 'Synthetic negative probe disabled')
    if len(os.getenv('TALKORA_SERVICE_KEY', '')) < 32:
        raise HTTPException(503, 'Teacher authentication required')
    try:
        resolve_rubric(req, negative_probe=True)
    except ValueError:
        raise HTTPException(422, 'Synthetic negative probe not registered') from None
    try:
        verdict = await asyncio.wait_for(evaluate_universal_answer(req, negative_probe=True), timeout=4)
    except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(502, 'Synthetic negative probe unavailable') from None
    return {'version': req.version, 'lessonId': req.lessonId, 'revision': req.revision,
            'stepId': req.stepId, 'verdict': verdict}

