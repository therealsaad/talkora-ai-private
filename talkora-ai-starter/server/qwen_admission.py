"""Process-local, bounded admission for local Ollama. One ASGI worker per GPU.
No identity, prompt or response logging. Busy is an existing upstream failure,
so the existing authored fallback remains the only teaching fallback.
"""
import asyncio
from contextlib import asynccontextmanager
import logging
import os
from time import monotonic
import httpx
from . import distributed_runtime


def bounded_int(name, default, minimum, maximum):
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"Invalid {name}") from None
    if not minimum <= value <= maximum:
        raise ValueError(f"Invalid {name}")
    return value


class QwenBusy(httpx.RequestError):
    def __init__(self):
        super().__init__("Local Qwen capacity unavailable")


class QwenAdmission:
    def __init__(self, active=1, queued=4, wait_ms=250):
        self.capacity, self.max_queued, self.wait_ms = active, queued, wait_ms
        self.active = self.queued = 0
        self.accepted = self.rejected = self.timed_out = self.cancelled = 0
        self._sem = asyncio.Semaphore(active)

    def snapshot(self):
        return {key: getattr(self, key) for key in
                ("capacity", "max_queued", "wait_ms", "active", "queued",
                 "accepted", "rejected", "timed_out", "cancelled")}

    @asynccontextmanager
    async def slot(self, *, warmup=False):
        started = monotonic()
        acquired = False
        waiting = False
        try:
            if self._sem.locked():
                # Warmup never competes with already queued live speech.
                if warmup or self.queued >= self.max_queued:
                    self.rejected += 1
                    raise QwenBusy()
                self.queued += 1
                waiting = True
            try:
                if waiting:
                    async with asyncio.timeout(self.wait_ms / 1000):
                        await self._sem.acquire()
                        acquired = True
                else:
                    await self._sem.acquire()
                    acquired = True
            except TimeoutError:
                self.timed_out += 1
                raise QwenBusy() from None
            finally:
                if waiting:
                    self.queued -= 1
            self.active += 1
            self.accepted += 1
            logging.getLogger("uvicorn.error").info(
                "Qwen admission queueMs=%d active=%d queued=%d",
                round((monotonic()-started)*1000), self.active, self.queued)
            yield
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            if acquired:
                self.active -= 1
                self._sem.release()


_admission = None
_loop = None


def admission():
    global _admission, _loop
    loop = asyncio.get_running_loop()
    if _admission is None or _loop is not loop:
        if _admission is not None and (_admission.active or _admission.queued):
            raise RuntimeError("Qwen admission requires a single worker event loop")
        _admission = QwenAdmission(
            bounded_int("TALKORA_QWEN_MAX_ACTIVE", 1, 1, 4),
            bounded_int("TALKORA_QWEN_MAX_QUEUED", 4, 0, 32),
            bounded_int("TALKORA_QWEN_QUEUE_WAIT_MS", 250, 50, 2000))
        _loop = loop
    return _admission


@asynccontextmanager
async def qwen_slot(*, warmup=False):
    if os.getenv("TALKORA_QWEN_ADMISSION_ENABLED") != "true":
        yield
        return
    async with distributed_runtime.qwen_slot(warmup=warmup), admission().slot(warmup=warmup):
        yield
