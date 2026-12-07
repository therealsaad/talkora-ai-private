import asyncio
import json

import httpx
import pytest

from server.ollama_stream import collect_json_content
from server.grounded_coach import GroundedCoach
from test_grounded_coach import packet, Class2GroundedContext


def event(text="", done=False, **extra):
    return (json.dumps({"done": done, "message": {"content": text}, **extra}) + "\n").encode()


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


def test_stream_collects_fragmented_unicode_json_and_validates_complete_reply(monkeypatch):
    monkeypatch.setenv("TALKORA_QWEN_NDJSON_ENABLED", "true")
    wire = event('{"message":"Glad means ') + event('happy."}') + event(done=True, done_reason="stop")
    stream = Chunks([wire[:7], wire[7:40], wire[40:]])
    def handler(request):
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, stream=stream)
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await GroundedCoach(client=client).respond(
                Class2GroundedContext.model_validate(packet()), "en", "Glad?")
    assert asyncio.run(run()) == "Glad means happy."
    assert stream.closed


@pytest.mark.parametrize("wire", [
    event('{"message":"Hello."}'),
    event("hello", done=True, done_reason="length"),
    event(done=True) + event("extra"),
    b'{"error":"failure"}\n',
    event("x" * 2001, done=True),
])
def test_rejects_truncated_or_invalid_stream(wire):
    async def run():
        response = httpx.Response(200, stream=Chunks([wire]))
        async with _closing(response):
            return await collect_json_content(response)
    with pytest.raises(ValueError):
        asyncio.run(run())


from contextlib import asynccontextmanager

@asynccontextmanager
async def _closing(response):
    try:
        yield response
    finally:
        await response.aclose()
