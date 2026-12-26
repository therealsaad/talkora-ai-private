import asyncio
import os
import unittest
import uuid

from server import distributed_runtime as runtime


@unittest.skipUnless(os.getenv("TALKORA_TEST_REDIS_URL"), "requires isolated Redis")
class DistributedRuntimeTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from redis.asyncio import Redis
        self.original = os.environ.get("TALKORA_RUNTIME_NAMESPACE")
        os.environ["TALKORA_RUNTIME_NAMESPACE"] = "talkora:test:" + uuid.uuid4().hex
        self.clients = [Redis.from_url(os.environ["TALKORA_TEST_REDIS_URL"]) for _ in range(2)]

    async def asyncTearDown(self):
        async for key in self.clients[0].scan_iter(match=runtime.namespace()+":*"):
            await self.clients[0].delete(key)
        for client in self.clients:
            await client.aclose()
        if self.original is None:
            os.environ.pop("TALKORA_RUNTIME_NAMESPACE", None)
        else:
            os.environ["TALKORA_RUNTIME_NAMESPACE"] = self.original

    async def test_two_independent_connections_share_capacity(self):
        async with runtime.slot("qwen", 1, 0, 0, client=self.clients[0]):
            with self.assertRaises(runtime.RuntimeBusy):
                async with runtime.slot("qwen", 1, 0, 0, client=self.clients[1]):
                    self.fail("Oversubscribed")
        async with runtime.slot("qwen", 1, 0, 0, client=self.clients[1]):
            pass

    async def test_wait_queue_and_cancel_are_bounded(self):
        async with runtime.slot("qwen", 1, 1, 500, client=self.clients[0]):
            async def queued():
                async with runtime.slot("qwen", 1, 1, 500, client=self.clients[1]):
                    self.fail("Should be cancelled")
            waiting = asyncio.create_task(queued())
            await asyncio.sleep(.08)
            with self.assertRaises(runtime.RuntimeBusy):
                async with runtime.slot("qwen", 1, 1, 200, client=self.clients[0]):
                    self.fail("Queue oversubscribed")
            waiting.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiting
            count = await self.clients[0].zcard(runtime.namespace()+":{qwen}:queue")
            self.assertEqual(count, 0)

    async def test_shared_provider_rpm_survives_release(self):
        async with runtime.slot("qwen-mixlayer", 1, 0, 0, 1, client=self.clients[0]):
            pass
        with self.assertRaises(runtime.RuntimeBusy):
            async with runtime.slot("qwen-mixlayer", 1, 0, 0, 1, client=self.clients[1]):
                self.fail("Rate overrun")

    async def test_expired_lease_is_reclaimed(self):
        base = runtime.namespace()+":{qwen}:active"
        await self.clients[0].zadd(base, {"crashed-worker": 1})
        async with runtime.slot("qwen", 1, 0, 0, client=self.clients[1]):
            self.assertEqual(await self.clients[0].zcard(base), 1)


if __name__ == "__main__":
    unittest.main()
