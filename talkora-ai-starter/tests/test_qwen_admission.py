import asyncio
import pytest
from server.qwen_admission import QwenAdmission, QwenBusy, qwen_slot

def test_fifo_queue_overflow_and_cancellation():
    async def run():
        gate = QwenAdmission(1, 2, 500)
        order = []
        async def job(n):
            async with gate.slot():
                order.append(n)
        async with gate.slot():
            a = asyncio.create_task(job(1))
            b = asyncio.create_task(job(2))
            await asyncio.sleep(0)
            assert gate.snapshot()["queued"] == 2
            with pytest.raises(QwenBusy):
                async with gate.slot():
                    pass
            b.cancel()
            with pytest.raises(asyncio.CancelledError):
                await b
            c = asyncio.create_task(job(3))
            await asyncio.sleep(0)
            with pytest.raises(QwenBusy):
                async with gate.slot(warmup=True):
                    pass
        await asyncio.gather(a, c)
        assert order == [1, 3]
        assert gate.active == gate.queued == 0
    asyncio.run(run())

def test_timeout_and_active_cancellation_release():
    async def run():
        gate = QwenAdmission(1, 1, 10)
        entered = asyncio.Event()
        async def hold():
            async with gate.slot():
                entered.set()
                await asyncio.Event().wait()
        task = asyncio.create_task(hold())
        await entered.wait()
        with pytest.raises(QwenBusy):
            async with gate.slot():
                pass
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        async with gate.slot():
            assert gate.active == 1
        assert gate.active == gate.queued == 0
        assert gate.timed_out == 1
    asyncio.run(run())

def test_synthetic_concurrent_burst():
    async def run():
        gate = QwenAdmission(2, 4, 500)
        peak = 0
        async def call():
            nonlocal peak
            try:
                async with gate.slot():
                    peak = max(peak, gate.active)
                    await asyncio.sleep(.01)
                    return True
            except QwenBusy:
                return False
        outcomes = await asyncio.gather(*(call() for _ in range(40)))
        assert peak == 2
        assert sum(outcomes) == 6
        assert gate.rejected == 34
        assert gate.active == gate.queued == 0
    asyncio.run(run())
