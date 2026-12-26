"""Shared Redis admission for real server.main inference. Redis contains only
random lease identifiers and expiry timestamps, never prompts or student data."""
import asyncio
from contextlib import asynccontextmanager
import os
import re
import time
import uuid
from urllib.parse import urlsplit

import httpx

LEASE_MS = 120_000
_client = None
_draining = False

ACQUIRE = """
local t=redis.call('TIME')
local now=tonumber(t[1])*1000+math.floor(tonumber(t[2])/1000)
local id=ARGV[1]
local cap=tonumber(ARGV[2])
local queue=tonumber(ARGV[3])
local wait=tonumber(ARGV[4])
local ttl=tonumber(ARGV[5])
local rpm=tonumber(ARGV[6])
redis.call('ZREMRANGEBYSCORE',KEYS[1],'-inf',now)
redis.call('ZREMRANGEBYSCORE',KEYS[2],'-inf',now)
redis.call('ZREMRANGEBYSCORE',KEYS[3],'-inf',now-60000)
local first=redis.call('ZRANGE',KEYS[2],0,0)[1]
if redis.call('ZCARD',KEYS[1])<cap and (rpm==0 or redis.call('ZCARD',KEYS[3])<rpm) and (not first or first==id) then
 redis.call('ZREM',KEYS[2],id)
 redis.call('ZADD',KEYS[1],now+ttl,id)
 redis.call('PEXPIRE',KEYS[1],ttl+1000)
 if rpm>0 then redis.call('ZADD',KEYS[3],now,id);redis.call('PEXPIRE',KEYS[3],61000) end
 return 1
end
if wait==0 or (not redis.call('ZSCORE',KEYS[2],id) and redis.call('ZCARD',KEYS[2])>=queue) then return -1 end
redis.call('ZADD',KEYS[2],'NX',now+wait,id)
redis.call('PEXPIRE',KEYS[2],wait+1000)
return 0
"""
RELEASE = """
redis.call('ZREM',KEYS[1],ARGV[1])
redis.call('ZREM',KEYS[2],ARGV[1])
return 1
"""


class RuntimeBusy(httpx.RequestError):
    def __init__(self):
        super().__init__("Distributed inference capacity unavailable")


def enabled():
    return os.getenv("TALKORA_DISTRIBUTED_RUNTIME_ENABLED") == "true"


def namespace():
    return os.getenv("TALKORA_RUNTIME_NAMESPACE", "talkora:local")


def bounded(name, default, minimum, maximum):
    value = os.getenv(name, str(default))
    if not re.fullmatch(r"[0-9]+", value) or not minimum <= int(value) <= maximum:
        raise ValueError("Invalid capacity configuration: " + name)
    return int(value)


def validate():
    if not enabled():
        return
    url = urlsplit(os.getenv("REDIS_URL", ""))
    if url.scheme not in ("redis", "rediss") or not url.hostname or url.query or url.fragment:
        raise ValueError("REDIS_URL is required for distributed inference")
    if not re.fullmatch(r"[a-z0-9][a-z0-9:_-]{2,63}", namespace()):
        raise ValueError("Invalid runtime namespace")
    if os.getenv("TALKORA_ENV") == "production" and (
        not os.getenv("TALKORA_RUNTIME_NAMESPACE") or not url.password or
        (url.scheme != "rediss" and not url.hostname.endswith(".railway.internal"))
    ):
        raise ValueError("Production Redis requires explicit namespace, authentication and private/TLS transport")
    if os.getenv("TALKORA_QWEN_ADMISSION_ENABLED") != "true":
        raise ValueError("Distributed inference requires local admission")


async def open_runtime():
    global _client, _draining
    if not enabled():
        return
    validate()
    from redis.asyncio import Redis
    _draining = False
    _client = Redis.from_url(os.environ["REDIS_URL"], socket_connect_timeout=1.5,
                             socket_timeout=1.5, max_connections=64, health_check_interval=10)
    if not await ready():
        await close_runtime()
        raise RuntimeError("Distributed inference coordination startup failed")


async def ready():
    if not enabled():
        return True
    if _draining or _client is None:
        return False
    try:
        async with asyncio.timeout(2):
            return bool(await _client.ping())
    except Exception:
        return False


async def close_runtime():
    global _client, _draining
    _draining = True
    client, _client = _client, None
    if client is not None:
        await client.aclose()


@asynccontextmanager
async def slot(pool, active, queued, wait_ms, rpm=0, *, warmup=False, client=None):
    if not enabled() and client is None:
        yield
        return
    client = client or _client
    if client is None or _draining:
        raise RuntimeBusy()
    if not re.fullmatch(r"[a-z0-9-]+", pool):
        raise ValueError("Invalid runtime pool")
    base = namespace() + ":{" + pool + "}"
    keys = [base + ":active", base + ":queue", base + ":starts"]
    lease = uuid.uuid4().hex
    wait = 0 if warmup else wait_ms
    start = time.monotonic()
    try:
        while True:
            if _draining:
                raise RuntimeBusy()
            try:
                async with asyncio.timeout(1.5):
                    result = await client.eval(ACQUIRE, 3, *keys, lease, active, queued, wait, LEASE_MS, rpm)
            except Exception:
                raise RuntimeBusy() from None
            if result == 1:
                break
            if result != 0 or (time.monotonic() - start) * 1000 >= wait:
                raise RuntimeBusy()
            await asyncio.sleep(min(.05, max(.001, wait/1000 - (time.monotonic()-start))))
        yield
    finally:
        # Crash or cancelled release expires server-side. Cancellation cannot
        # accidentally release another worker's lease.
        try:
            async with asyncio.timeout(1.5):
                await client.eval(RELEASE, 3, *keys, lease)
        except Exception:
            pass


def qwen_slot(*, warmup=False):
    return slot("qwen", bounded("TALKORA_QWEN_GLOBAL_ACTIVE", 4, 1, 256),
                bounded("TALKORA_QWEN_GLOBAL_QUEUED", 16, 0, 512),
                bounded("TALKORA_QWEN_GLOBAL_WAIT_MS", 250, 50, 2000), warmup=warmup)


def provider_slot(name):
    prefix = "TALKORA_" + name.upper() + "_GLOBAL_"
    return slot("qwen-" + name, bounded(prefix+"ACTIVE", 4, 1, 256), 0, 0,
                bounded(prefix+"RPM", 60, 1, 60000))
