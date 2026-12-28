"""Redis-backed distributed Qwen admission.

The Redis sorted sets hold only opaque lease/waiter tokens and expiry scores;
no student identity, prompt, transcript or response is stored.
"""
import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from time import monotonic
from typing import Protocol

from redis.exceptions import RedisError


LOG = logging.getLogger("uvicorn.error")

_ACQUIRE = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
local expired = redis.call('ZRANGEBYSCORE', KEYS[4], '-inf', now)
for _, token in ipairs(expired) do
  redis.call('ZREM', KEYS[2], token)
  redis.call('ZREM', KEYS[4], token)
end
local leases = redis.call('ZCARD', KEYS[1])
local queued = redis.call('ZCARD', KEYS[2])
local max_active = tonumber(ARGV[1])
local max_queued = tonumber(ARGV[2])
local queue_ttl = tonumber(ARGV[3])
local token = ARGV[4]
local warmup = ARGV[5] == '1'
if warmup and (leases > 0 or queued > 0) then
  return -1
end
if not redis.call('ZSCORE', KEYS[2], token) then
  if queued >= max_queued and not (queued == 0 and leases < max_active) then
    return -1
  end
  local sequence = redis.call('INCR', KEYS[3])
  redis.call('ZADD', KEYS[2], 'NX', sequence, token)
  redis.call('ZADD', KEYS[4], now + queue_ttl, token)
end
local rank = redis.call('ZRANK', KEYS[2], token)
leases = redis.call('ZCARD', KEYS[1])
local available = max_active - leases
if rank and rank < available then
  redis.call('ZREM', KEYS[2], token)
  redis.call('ZREM', KEYS[4], token)
  redis.call('ZADD', KEYS[1], now + tonumber(ARGV[6]), token)
  return 1
end
return 0
"""

_RENEW = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local expiry = redis.call('ZSCORE', KEYS[1], ARGV[1])
if expiry and tonumber(expiry) > now then
  redis.call('ZADD', KEYS[1], now + tonumber(ARGV[2]), ARGV[1])
  return 1
end
return 0
"""

_RELEASE = """
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('ZREM', KEYS[2], ARGV[1])
redis.call('ZREM', KEYS[3], ARGV[1])
return 1
"""


class RedisAdmissionBusy(RuntimeError):
    """Capacity full, Redis unavailable, or an admission lease was lost."""


class RedisCommands(Protocol):
    async def eval(self, script: str, numkeys: int, *keys_and_args: object) -> object: ...


class RedisQwenAdmission:
    def __init__(self, client: RedisCommands, *, active: int, queued: int,
                 wait_ms: int, lease_ms: int = 15_000,
                 namespace: str = "talkora:qwen:v1", poll_ms: int = 25):
        if not 1 <= active <= 32 or not 0 <= queued <= 256:
            raise ValueError("Invalid distributed Qwen capacity")
        if not 50 <= wait_ms <= 10_000 or not 5_000 <= lease_ms <= 120_000:
            raise ValueError("Invalid distributed Qwen timeout")
        if not namespace or len(namespace) > 96:
            raise ValueError("Invalid distributed Qwen namespace")
        self.client = client
        self.active = active
        self.queued = queued
        self.wait_ms = wait_ms
        self.lease_ms = lease_ms
        self.poll_ms = max(10, min(poll_ms, 100))
        # Give all script keys one Redis Cluster hash slot. The caller can
        # choose an environment-specific namespace via configuration.
        if "{" not in namespace and "}" not in namespace:
            namespace = namespace + ":{qwen}"
        if namespace.count("{") != 1 or namespace.count("}") != 1 or namespace.index("{") > namespace.index("}"):
            raise ValueError("Redis Qwen namespace must contain one valid hash tag")
        self.leases_key = namespace + ":leases"
        self.queue_key = namespace + ":queue"
        self.sequence_key = namespace + ":sequence"
        self.queue_expiry_key = namespace + ":queue-expiry"

    async def acquire(self, *, warmup: bool = False) -> str:
        token = secrets.token_hex(24)
        deadline = monotonic() + self.wait_ms / 1000
        queue_ttl = max(self.wait_ms + 1_000, 2_000)
        try:
            while True:
                try:
                    result = int(await self.client.eval(
                        _ACQUIRE, 4, self.leases_key, self.queue_key, self.sequence_key,
                        self.queue_expiry_key, self.active, self.queued, queue_ttl, token,
                        "1" if warmup else "0", self.lease_ms,
                    ))
                except (RedisError, OSError, TimeoutError, ValueError, TypeError):
                    raise RedisAdmissionBusy("Distributed Qwen admission unavailable") from None
                if result == 1:
                    return token
                if result < 0:
                    raise RedisAdmissionBusy("Distributed Qwen capacity full")
                remaining = deadline - monotonic()
                if remaining <= 0:
                    await self.release(token)
                    raise RedisAdmissionBusy("Distributed Qwen queue wait expired")
                await asyncio.sleep(min(self.poll_ms / 1000, remaining))
    
            # Cancellation must remove its queued token immediately. Otherwise a
            # disconnected HTTP request occupies a queue slot until expiry.
            
        except asyncio.CancelledError:
            await asyncio.shield(self.release(token))
            raise

    async def renew(self, token: str) -> bool:
        try:
            return bool(await self.client.eval(
                _RENEW, 1, self.leases_key, token, self.lease_ms))
        except (RedisError, OSError, TimeoutError, ValueError, TypeError):
            return False

    async def release(self, token: str) -> None:
        try:
            await self.client.eval(
                _RELEASE, 3, self.leases_key, self.queue_key, self.queue_expiry_key, token)
        except (RedisError, OSError, TimeoutError, ValueError, TypeError):
            # Lease expiry is the crash/network-partition recovery mechanism.
            LOG.warning("Qwen distributed lease release deferred to expiry")

    async def _keepalive(self, token: str, owner: asyncio.Task) -> None:
        interval = max(1.0, self.lease_ms / 3_000)
        while True:
            await asyncio.sleep(interval)
            if not await self.renew(token):
                LOG.error("Qwen distributed admission lease lost; cancelling inference")
                owner.cancel()
                return

    @asynccontextmanager
    async def slot(self, *, warmup: bool = False):
        token = await self.acquire(warmup=warmup)
        owner = asyncio.current_task()
        if owner is None:
            await self.release(token)
            raise RedisAdmissionBusy("No active request task for distributed Qwen lease")
        heartbeat = asyncio.create_task(self._keepalive(token, owner))
        try:
            yield
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)
            await asyncio.shield(self.release(token))


def make_redis_client(url: str):
    from redis.asyncio import Redis
    if not url.startswith(("redis://", "rediss://")):
        raise RedisAdmissionBusy("TALKORA_REDIS_URL must use redis:// or rediss://")
    return Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=1.0,
        socket_timeout=1.0,
        health_check_interval=30,
        retry_on_timeout=False,
        max_connections=64,
    )


async def close_redis_client(client) -> None:
    if client is not None:
        await client.aclose()
