"""Local brain readiness and bounded recovery. No generated speech, keys or prompt logs."""
import asyncio
import logging
import os
from time import monotonic

import httpx

from .runtime_config import local_ollama_url, ollama_model, CANONICAL_QWEN_MODEL, loaded_qwen_matches
from .qwen_warmup import warm_model
from .qwen_admission import admission
from .bridge_security import is_production
from .model_provider import provider_chain, synthetic_cloud_candidate


def guard_enabled():
    return os.getenv("TALKORA_PRODUCTION_VOICE_GUARD") == "true"


def validate_guard():
    provider_chain()
    if ollama_model() != CANONICAL_QWEN_MODEL:
        raise RuntimeError("Voice runtime requires the approved Qwen model qwen3:4b-instruct")
    if not guard_enabled():
        if synthetic_cloud_candidate():
            admission()  # validate bounded staging limits without touching local Ollama
        return
    if len(os.getenv("TALKORA_SERVICE_KEY", "").strip()) < 32:
        raise RuntimeError("Voice guard requires a strong bridge secret")
    local_ollama_url()
    if os.getenv("TALKORA_QWEN_ADMISSION_ENABLED") != "true":
        raise RuntimeError("Voice guard requires bounded Qwen admission")
    admission()  # validate configured limits on startup
    if os.getenv("TALKORA_ENABLE_EXPERIMENTAL_CHAT", "").lower() == "true":
        raise RuntimeError("Experimental chat must remain disabled")


async def model_loaded(client):
    response = await client.get(local_ollama_url() + "/api/ps")
    response.raise_for_status()
    return ollama_model() == CANONICAL_QWEN_MODEL and loaded_qwen_matches(response.json())


class BrainReadiness:
    def __init__(self, probe=None, warm=None):
        self.probe = probe or self._probe
        self.warm = warm or warm_model
        self.checked = 0.0
        self.ready = False
        self.lock = asyncio.Lock()
        self.draining = False

    async def _probe(self):
        async with httpx.AsyncClient(timeout=1.5, trust_env=False, follow_redirects=False) as client:
            return await model_loaded(client)

    async def check(self):
        if self.draining or synthetic_cloud_candidate():
            return False
        async with self.lock:
            if monotonic() - self.checked >= 2:
                try:
                    async with asyncio.timeout(2):
                        self.ready = (await self.probe()) is True
                except (TimeoutError, httpx.HTTPError, ValueError, TypeError, KeyError):
                    self.ready = False
                self.checked = monotonic()
        return self.ready and not self.draining

    async def recover(self):
        delay = 5
        while not self.draining:
            if await self.check():
                delay = 15
            else:
                try:
                    # Admission rejects warmup instead of joining a busy teaching queue.
                    async with asyncio.timeout(35):
                        await self.warm()
                    self.checked = 0
                    await self.check()
                    delay = 15 if self.ready else min(60, delay * 2)
                except (TimeoutError, httpx.HTTPError, ValueError, TypeError, KeyError):
                    logging.getLogger(__name__).warning("Local brain recovery unavailable")
                    delay = min(60, delay * 2)
            await asyncio.sleep(delay)
