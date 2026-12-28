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

from server.redis_qwen_admission import (
    RedisAdmissionBusy,
    RedisQwenAdmission,
    close_redis_client,
    make_redis_client,
)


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
_distributed_client = None
_distributed_admission = None


def distributed_admission_enabled() -> bool:
    return os.getenv("TALKORA_QWEN_DISTRIBUTED_ADMISSION_ENABLED") == "true"


def admission_coordination() -> str:
    if not distributed_admission_enabled():
        return "process-local"
    return "redis-distributed" if _distributed_admission is not None else "redis-unavailable"


async def configure_distributed_admission():
    """Connect and verify Redis before this worker accepts brain traffic.

    If distributed mode is requested, missing or unavailable Redis is a
    startup failure. It must never silently fall back to a local semaphore.
    """
    global _distributed_client, _distributed_admission
    if not distributed_admission_enabled():
        return {"enabled": False, "coordination": "process-local"}
    if _distributed_admission is not None:
        return {"enabled": True, "coordination": "redis-distributed"}
    url = os.getenv("TALKORA_REDIS_URL", "").strip()
    if not url:
        raise RuntimeError("TALKORA_REDIS_URL required for distributed Qwen admission")
    environment=(os.getenv("TALKORA_ENV") or os.getenv("ENVIRONMENT") or
                 os.getenv("NODE_ENV") or "development").strip().lower()
    if environment=="production" and url.startswith("redis://") and os.getenv("TALKORA_REDIS_PRIVATE_NETWORK_APPROVED")!="YES":
        raise RuntimeError("Production Redis requires TLS or explicit private-network approval")
    namespace=os.getenv("TALKORA_REDIS_QWEN_NAMESPACE","").strip()
    if environment=="production" and (not namespace or namespace=="talkora:qwen:v1"):
        raise RuntimeError("Production requires an environment-specific Qwen Redis namespace")
    client = make_redis_client(url)
    try:
        await client.ping()
        # Verify EVAL permission before accepting requests; ACL errors should
        # be caught at startup, not on the first learner turn.
        if int(await client.eval("return 1", 0)) != 1:
            raise RuntimeError("Redis Qwen script preflight failed")
        gate = RedisQwenAdmission(
            client,
            active=bounded_int("TALKORA_QWEN_MAX_ACTIVE", 1, 1, 32),
            queued=bounded_int("TALKORA_QWEN_MAX_QUEUED", 4, 0, 256),
            wait_ms=bounded_int("TALKORA_QWEN_QUEUE_WAIT_MS", 250, 50, 10_000),
            lease_ms=bounded_int("TALKORA_QWEN_LEASE_MS", 15_000, 5_000, 120_000),
            namespace=os.getenv("TALKORA_REDIS_QWEN_NAMESPACE", "talkora:qwen:v1"),
        )
        # Exercise a read-only command after PING. No student or inference data
        # is created during startup.
        await client.time()
    except Exception:
        await close_redis_client(client)
        raise RuntimeError("Distributed Qwen admission Redis preflight failed") from None
    _distributed_client = client
    _distributed_admission = gate
    logging.getLogger("uvicorn.error").info("Qwen distributed admission enabled")
    return {"enabled": True, "coordination": "redis-distributed"}


async def close_distributed_admission():
    global _distributed_client, _distributed_admission
    client, _distributed_client = _distributed_client, None
    _distributed_admission = None
    await close_redis_client(client)


def admission() -> QwenAdmission:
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
    if distributed_admission_enabled():
        if _distributed_admission is None:
            # A missing startup preflight is a hard error, not local fallback.
            raise QwenBusy()
        try:
            async with _distributed_admission.slot(warmup=warmup):
                yield
        except RedisAdmissionBusy:
            raise QwenBusy() from None
        return
    if os.getenv("TALKORA_QWEN_ADMISSION_ENABLED") != "true":
        yield
        return
    async with admission().slot(warmup=warmup):
        yield
