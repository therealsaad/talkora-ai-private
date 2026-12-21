"""Local Qwen warm-up with one in-flight request per process."""
import asyncio
from time import monotonic

import httpx

from .qwen_admission import qwen_slot
from .runtime_config import local_ollama_url, ollama_model, OLLAMA_NUM_CTX, OLLAMA_KEEP_ALIVE

_lock = asyncio.Lock()


async def warm_request(client):
    started = monotonic()
    model = ollama_model()
    response = await client.post(local_ollama_url() + "/api/generate", json={
        "model": model, "stream": False, "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {"num_ctx": OLLAMA_NUM_CTX},
    })
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("done") is not True or payload.get("error"):
        raise ValueError("Ollama did not confirm loading")
    return {"ready": True, "model": model, "context": OLLAMA_NUM_CTX,
            "elapsedMs": round((monotonic() - started) * 1000)}


async def warm_model():
    async with _lock:
        async with qwen_slot(warmup=True), httpx.AsyncClient(timeout=30.0, trust_env=False, follow_redirects=False) as client:
            return await warm_request(client)

