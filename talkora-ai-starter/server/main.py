import asyncio
import json
import logging
import os
from pathlib import Path
from server.runtime_env import load_runtime_env

# Direct Uvicorn starts and the launcher use the same service-local .env.
load_runtime_env()

from server.compat import router as compat_router
from server.runtime_config import ollama_url, ollama_model, OLLAMA_NUM_CTX, OLLAMA_KEEP_ALIVE
from server.qwen_warmup import warm_model
import httpx
from server.model_provider import chat as model_chat, capabilities, cloud_selected, synthetic_cloud_candidate
from server.qwen_admission import qwen_slot, configure_distributed_admission, close_distributed_admission
from server.brain_readiness import BrainReadiness, guard_enabled, validate_guard
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from server.bridge_security import require_bridge_key, require_experimental_chat_approval

ROOT = Path(__file__).resolve().parents[1]
# The experimental /chat sample seed is intentionally untracked. Missing
# prototype data must never prevent the authenticated Node /v1/brain/respond
# syllabus service from starting. An empty registry fails /chat closed.
seed_path = ROOT / 'datasets/curriculum/seed.json'
LESSONS = ({x['level_id']: x for x in json.loads(seed_path.read_text(encoding='utf-8'))}
           if seed_path.is_file() else {})
SYSTEM = (ROOT / 'prompts/miss_julie.txt').read_text(encoding='utf-8')
OLLAMA_URL = ollama_url()
MODEL = ollama_model()
app = FastAPI(title='Talkora Miss Julie AI Prototype',
              **({'docs_url': None, 'redoc_url': None, 'openapi_url': None} if guard_enabled() else {}))
app.include_router(compat_router)


async def _startup_warmup():
    try:
        await warm_model()
    except Exception:
        logging.getLogger(__name__).warning('Qwen warmup unavailable; login can retry')


@app.on_event('startup')
async def start_qwen_warmup():
    validate_guard()
    # Opt-in distributed admission is a hard startup dependency. Do not
    # silently fall back to worker-local semaphores if Redis is unavailable.
    app.state.qwen_admission = await configure_distributed_admission()
    app.state.brain_readiness = BrainReadiness()
    if synthetic_cloud_candidate():
        return  # Isolated synthetic staging is not the student-facing brain.
    if guard_enabled():
        app.state.qwen_warmup_task = asyncio.create_task(app.state.brain_readiness.recover())
        return
    if os.getenv('TALKORA_QWEN_STARTUP_WARMUP', 'true').lower() == 'true':
        app.state.qwen_warmup_task = asyncio.create_task(_startup_warmup())


@app.on_event('shutdown')
async def stop_qwen_warmup():
    readiness = getattr(app.state, 'brain_readiness', None)
    if readiness is not None:
        readiness.draining = True
    task = getattr(app.state, 'qwen_warmup_task', None)
    if task is not None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    await close_distributed_admission()


@app.get('/v1/brain/ready', dependencies=[Depends(require_bridge_key)])
async def brain_ready():
    readiness = getattr(app.state, 'brain_readiness', None)
    ready = readiness is not None and await readiness.check()
    return JSONResponse({'ready': ready}, status_code=200 if ready else 503, headers={'Cache-Control': 'no-store'})

@app.get('/v1/brain/provider-capabilities', dependencies=[Depends(require_bridge_key)])
async def provider_capabilities():
    return JSONResponse(capabilities(), headers={'Cache-Control': 'no-store'})

@app.post('/v1/brain/warmup', dependencies=[Depends(require_bridge_key)])
async def brain_warmup():
    if synthetic_cloud_candidate():
        raise HTTPException(503, detail="Synthetic cloud candidate is not student-ready")
    try:
        return await warm_model()
    except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
        status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        logging.getLogger('uvicorn.error').warning(
            'Qwen warmup failed reason=%s upstreamStatus=%s', type(exc).__name__, status)
        raise HTTPException(status_code=503, detail='Local Qwen not ready') from exc

class ChatRequest(BaseModel):
    level_id: str
    message: str = Field(min_length=1, max_length=500)

class ChatResponse(BaseModel):
    reply: str
    hint: str
    next_question: str
    feedback: str
    level_id: str
    model: str

@app.get('/health')
def health():
    return {'status': 'ok', 'model': MODEL, 'levels': list(LESSONS)}

@app.post('/chat', response_model=ChatResponse,
          dependencies=[Depends(require_bridge_key), Depends(require_experimental_chat_approval)])
async def chat(req: ChatRequest):
    lesson = LESSONS.get(req.level_id)
    if lesson is None:
        raise HTTPException(status_code=404, detail='Unknown lesson ID')
    messages = [
        {'role': 'system', 'content': SYSTEM + '\nLesson context:\n' + json.dumps(lesson, ensure_ascii=False)},
        {'role': 'user', 'content': req.message},
    ]
    try:
        async with qwen_slot(), httpx.AsyncClient(timeout=90.0) as client:
            result = await model_chat(client, OLLAMA_URL, json={
                'model': MODEL, 'messages': messages, 'stream': False,
                'format': 'json', 'think': False, 'keep_alive': OLLAMA_KEEP_ALIVE,
                'options': {'temperature': 0.3, 'num_predict': 220, 'num_ctx': OLLAMA_NUM_CTX}
            })
            result.raise_for_status()
            raw = result.json()['message']['content']
            payload = json.loads(raw)
            return ChatResponse(level_id=req.level_id, model=MODEL,
                                **{k: str(payload.get(k, '')) for k in ('reply', 'hint', 'next_question', 'feedback')})
    except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=502, detail='Local model failed to return a valid response') from exc

