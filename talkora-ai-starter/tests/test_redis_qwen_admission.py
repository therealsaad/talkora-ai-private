import asyncio
import os
import secrets

import pytest
from redis.asyncio import Redis
from redis.exceptions import RedisError

from server.redis_qwen_admission import RedisAdmissionBusy, RedisQwenAdmission


REDIS_URL = os.getenv("TALKORA_REDIS_TEST_URL") or os.getenv("TALKORA_REDIS_URL")
pytestmark = pytest.mark.skipif(not REDIS_URL, reason="Redis integration service not configured")


def make_namespace():
    return f"talkora:tests:{secrets.token_hex(8)}"


async def wait_for_count(client, key, count, timeout=2.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if await client.zcard(key) == count:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"Redis sorted set {key} did not reach {count} members")


async def wait_for_entry(entered, count, timeout=2.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if len(entered) >= count:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"Expected {count} queue entries, received {entered!r}")


def test_two_worker_admission_is_global_fifo_and_queue_bounded():
    async def run():
        client = Redis.from_url(REDIS_URL, decode_responses=True)
        namespace = make_namespace()
        worker_a = RedisQwenAdmission(client, active=1, queued=2, wait_ms=900,
                                      lease_ms=5000, namespace=namespace)
        worker_b = RedisQwenAdmission(client, active=1, queued=2, wait_ms=900,
                                      lease_ms=5000, namespace=namespace)
        entered = []
        release = {name: asyncio.Event() for name in ("active", "queued-a", "queued-b")}

        async def job(gate, name):
            async with gate.slot():
                entered.append(name)
                await release[name].wait()

        active = asyncio.create_task(job(worker_a, "active"))
        queued_a = queued_b = None
        try:
            await wait_for_count(client, worker_a.leases_key, 1)
            queued_a = asyncio.create_task(job(worker_b, "queued-a"))
            await wait_for_count(client, worker_a.queue_key, 1)
            queued_b = asyncio.create_task(job(worker_a, "queued-b"))
            await wait_for_count(client, worker_a.queue_key, 2)

            with pytest.raises(RedisAdmissionBusy):
                await worker_b.acquire()

            assert await client.zcard(worker_b.leases_key) == 1
            release["active"].set()
            await wait_for_entry(entered, 2)
            assert entered == ["active", "queued-a"]

            release["queued-a"].set()
            await wait_for_entry(entered, 3)
            assert entered == ["active", "queued-a", "queued-b"]

            release["queued-b"].set()
            await asyncio.gather(active, queued_a, queued_b)
            assert await client.zcard(worker_a.leases_key) == 0
            assert await client.zcard(worker_a.queue_key) == 0
        finally:
            for event in release.values():
                event.set()
            await asyncio.gather(*(t for t in (active, queued_a, queued_b) if t is not None),
                                 return_exceptions=True)
            await client.delete(worker_a.leases_key, worker_a.queue_key,
                                worker_a.sequence_key, worker_a.queue_expiry_key)
            await client.aclose()

    asyncio.run(run())


def test_cancelled_waiter_is_removed_immediately():
    async def run():
        client = Redis.from_url(REDIS_URL, decode_responses=True)
        gate = RedisQwenAdmission(client, active=1, queued=1, wait_ms=1500,
                                  lease_ms=5000, namespace=make_namespace())
        active_ready = asyncio.Event()
        release_active = asyncio.Event()

        async def hold():
            async with gate.slot():
                active_ready.set()
                await release_active.wait()

        owner = asyncio.create_task(hold())
        try:
            await active_ready.wait()
            waiter = asyncio.create_task(gate.acquire())
            await wait_for_count(client, gate.queue_key, 1)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert await client.zcard(gate.queue_key) == 0
        finally:
            release_active.set()
            await owner
            await client.delete(gate.leases_key, gate.queue_key,
                                gate.sequence_key, gate.queue_expiry_key)
            await client.aclose()

    asyncio.run(run())


def test_expired_worker_lease_recovers_global_capacity():
    async def run():
        client = Redis.from_url(REDIS_URL, decode_responses=True)
        namespace = make_namespace()
        worker_a = RedisQwenAdmission(client, active=1, queued=0, wait_ms=100,
                                      lease_ms=5000, namespace=namespace)
        worker_b = RedisQwenAdmission(client, active=1, queued=0, wait_ms=100,
                                      lease_ms=5000, namespace=namespace)
        try:
            token = await worker_a.acquire()
            assert await client.zcard(worker_b.leases_key) == 1
            # Simulate a crashed worker: no heartbeat and no release.
            await asyncio.sleep(5.2)
            replacement = await worker_b.acquire()
            assert replacement
            await worker_b.release(replacement)
            assert await client.zcard(worker_a.leases_key) == 0
        finally:
            await client.delete(worker_a.leases_key, worker_a.queue_key,
                                worker_a.sequence_key, worker_a.queue_expiry_key)
            await client.aclose()

    asyncio.run(run())


def test_admission_keys_share_one_redis_cluster_hash_slot():
    gate = RedisQwenAdmission(object(), active=1, queued=1, wait_ms=100,
                              namespace="talkora:prod:{qwen-brain}:v1")
    keys = (gate.leases_key, gate.queue_key, gate.sequence_key, gate.queue_expiry_key)
    assert all("{qwen-brain}" in key for key in keys)


def test_redis_unavailable_fails_closed_without_local_fallback():
    class OfflineRedis:
        async def eval(self, *_args):
            raise RedisError("offline")

    async def run():
        gate = RedisQwenAdmission(OfflineRedis(), active=1, queued=1, wait_ms=100)
        with pytest.raises(RedisAdmissionBusy, match="unavailable"):
            await gate.acquire()

    asyncio.run(run())


def test_expired_owner_cannot_renew_after_capacity_is_reassigned():
    async def run():
        client = Redis.from_url(REDIS_URL, decode_responses=True)
        namespace = make_namespace()
        crashed_worker = RedisQwenAdmission(client, active=1, queued=0, wait_ms=100,
                                             lease_ms=5000, namespace=namespace)
        replacement_worker = RedisQwenAdmission(client, active=1, queued=0, wait_ms=100,
                                                 lease_ms=5000, namespace=namespace)
        try:
            stale = await crashed_worker.acquire()
            await asyncio.sleep(5.2)
            replacement = await replacement_worker.acquire()
            assert await crashed_worker.renew(stale) is False
            assert await client.zcard(crashed_worker.leases_key) == 1
            await replacement_worker.release(replacement)
            assert await client.zcard(crashed_worker.leases_key) == 0
        finally:
            await client.delete(crashed_worker.leases_key, crashed_worker.queue_key,
                                crashed_worker.sequence_key, crashed_worker.queue_expiry_key)
            await client.aclose()

    asyncio.run(run())


def test_qwen_slot_uses_configured_distributed_gate_and_closes_cleanly(monkeypatch):
    from server import qwen_admission

    async def run():
        monkeypatch.setenv('TALKORA_QWEN_DISTRIBUTED_ADMISSION_ENABLED', 'true')
        monkeypatch.setenv('TALKORA_REDIS_URL', REDIS_URL)
        monkeypatch.setenv('TALKORA_QWEN_MAX_ACTIVE', '1')
        monkeypatch.setenv('TALKORA_QWEN_MAX_QUEUED', '1')
        monkeypatch.setenv('TALKORA_QWEN_QUEUE_WAIT_MS', '200')
        monkeypatch.setenv('TALKORA_QWEN_LEASE_MS', '5000')
        monkeypatch.setenv('TALKORA_REDIS_QWEN_NAMESPACE', make_namespace())
        try:
            # Prove the distributed path bypasses the local gate, without
            # depending on whether another unit test initialized that module.
            monkeypatch.setattr(
                qwen_admission, 'admission',
                lambda: pytest.fail('distributed mode must not acquire a local semaphore'))
            result = await qwen_admission.configure_distributed_admission()
            assert result == {'enabled': True, 'coordination': 'redis-distributed'}
            assert qwen_admission.admission_coordination() == 'redis-distributed'
            async with qwen_admission.qwen_slot():
                assert await qwen_admission._distributed_client.zcard(
                    qwen_admission._distributed_admission.leases_key) == 1
            assert await qwen_admission._distributed_client.zcard(
                qwen_admission._distributed_admission.leases_key) == 0
        finally:
            await qwen_admission.close_distributed_admission()

    asyncio.run(run())

