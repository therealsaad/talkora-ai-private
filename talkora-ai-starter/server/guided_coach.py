"""Bounded microturn teaching policy. Never receive learner text or grade progress."""
import asyncio
import json
import os
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .bridge_security import require_bridge_key
from .qwen_admission import qwen_slot
from .runtime_config import ollama_url, ollama_model, OLLAMA_NUM_CTX, OLLAMA_KEEP_ALIVE

router = APIRouter()

class GuidedCoachRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: Literal['v4-guided-draft']
    stepId: str = Field(pattern=r'^spoken-v2-g01-l01-s(0[1-9]|1[0-6])-t[0-9]{2}$')
    prompt: str = Field(min_length=1, max_length=240)
    targets: list[str] = Field(min_length=1, max_length=8)
    category: Literal['partial', 'help']
    locale: Literal['en', 'hi', 'mr']
    independent: bool
    modelAvailable: bool

def allowed_actions(req: GuidedCoachRequest) -> list[str]:
    if req.independent:
        return ['BRIDGE'] if req.locale != 'en' else ['REPEAT']
    if req.locale != 'en':
        return ['BRIDGE', 'BRIDGE_MODEL'] if req.modelAvailable else ['BRIDGE']
    return ['REPEAT', 'ENCOURAGE', 'MODEL'] if req.modelAvailable else ['REPEAT', 'ENCOURAGE']

def validate_action(value: object, req: GuidedCoachRequest) -> str:
    if not isinstance(value, dict) or set(value) != {'action'} or value['action'] not in allowed_actions(req):
        raise ValueError('Invalid teaching action')
    return value['action']

async def choose_action(req: GuidedCoachRequest) -> str:
    options = allowed_actions(req)
    url = ollama_url()
    if url not in ('http://127.0.0.1:11434', 'http://localhost:11434'):
        raise ValueError('Local Ollama required')
    context = {'step': req.stepId, 'prompt': req.prompt, 'goals': req.targets,
               'observation': req.category, 'supportLanguage': req.locale,
               'allowedActions': options}
    async with qwen_slot(), httpx.AsyncClient(timeout=3.5) as client:
        reply = await client.post(url + '/api/chat', json={
            'model': ollama_model(), 'stream': False, 'think': False, 'format': 'json',
            'keep_alive': OLLAMA_KEEP_ALIVE,
            'options': {'temperature': 0, 'num_predict': 30, 'num_ctx': OLLAMA_NUM_CTX},
            'messages': [{'role': 'system', 'content':
                'Choose a patient teaching action for a young English learner. '
                'REPEAT repeats the task; ENCOURAGE encourages then repeats; MODEL demonstrates a reviewed example then repeats; '
                'BRIDGE gives authored home-language help; BRIDGE_MODEL adds a reviewed English example. '
                'Help requests usually benefit from modeling when available. Independent recall must not reveal answers. '
                'Return exactly one JSON object with action chosen from allowedActions. Never grade, advance, or generate spoken text.'},
                {'role': 'user', 'content': json.dumps(context, ensure_ascii=False)}]})
        reply.raise_for_status()
        return validate_action(json.loads(reply.json()['message']['content']), req)

@router.post('/v1/brain/guided-coach', dependencies=[Depends(require_bridge_key)])
async def guided_coach(req: GuidedCoachRequest):
    if os.getenv('TALKORA_GUIDED_QWEN_ENABLED', '').lower() != 'true':
        raise HTTPException(403, 'Guided coach disabled')
    if len(os.getenv('TALKORA_SERVICE_KEY', '')) < 32:
        raise HTTPException(503, 'Guided coach authentication required')
    try:
        action = await asyncio.wait_for(choose_action(req), timeout=4)
    except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(502, 'Guided coach unavailable') from None
    return {'action': action}
