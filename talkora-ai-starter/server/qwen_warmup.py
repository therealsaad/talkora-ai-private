"""Local Qwen warm-up with one in-flight request per process."""
import asyncio
from time import monotonic

import httpx

from .qwen_admission import qwen_slot
from .runtime_config import local_ollama_url, ollama_model, OLLAMA_NUM_CTX, OLLAMA_KEEP_ALIVE, CANONICAL_QWEN_MODEL, loaded_qwen_matches

_lock = asyncio.Lock()


async def warm_request(client):
    started = monotonic()
    model = ollama_model()
    if model != CANONICAL_QWEN_MODEL:
        raise ValueError("Configured Qwen model mismatch")
    response = await client.post(local_ollama_url() + "/api/generate", json={
        "model": model, "stream": False, "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {"num_ctx": OLLAMA_NUM_CTX},
    })
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("done") is not True or payload.get("error"):
        raise ValueError("Ollama did not confirm loading")
    status = await client.get(local_ollama_url() + "/api/ps", timeout=1.5)
    status.raise_for_status()
    if not loaded_qwen_matches(status.json()):
        raise ValueError("Active Qwen model or context mismatch")
    return {"ready": True, "model": model, "context": OLLAMA_NUM_CTX,
            "elapsedMs": round((monotonic() - started) * 1000)}


async def warm_model():
    async with _lock:
        async with qwen_slot(warmup=True), httpx.AsyncClient(timeout=30.0, trust_env=False, follow_redirects=False) as client:
            return await warm_request(client)

