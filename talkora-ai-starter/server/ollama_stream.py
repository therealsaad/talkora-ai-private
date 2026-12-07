"""Bounded Ollama NDJSON collection. Never publish partial model output."""
import json

MAX_WIRE_BYTES = 65536
MAX_CONTENT = 2000
MAX_EVENTS = 1024


async def collect_json_content(response) -> str:
    pending = bytearray()
    content = []
    chars = events = wire = 0
    finished = False

    def consume(line):
        nonlocal chars, events, finished
        if not line.strip():
            return
        if finished:
            raise ValueError("Unexpected event after completion")
        events += 1
        if events > MAX_EVENTS:
            raise ValueError("Too many model events")
        event = json.loads(line)
        if not isinstance(event, dict) or event.get("error") or type(event.get("done")) is not bool:
            raise ValueError("Invalid model event")
        msg = event.get("message")
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            raise ValueError("Invalid model content")
        part = msg["content"]
        chars += len(part)
        if chars > MAX_CONTENT:
            raise ValueError("Oversized model content")
        content.append(part)
        if event["done"]:
            if event.get("done_reason", "stop") != "stop":
                raise ValueError("Incomplete model response")
            finished = True

    async for chunk in response.aiter_bytes(chunk_size=1024):
        wire += len(chunk)
        if wire > MAX_WIRE_BYTES:
            raise ValueError("Oversized model stream")
        pending.extend(chunk)
        while b"\n" in pending:
            line, _, rest = pending.partition(b"\n")
            pending = bytearray(rest)
            consume(line)
    if pending:
        consume(pending)
    if not finished:
        raise ValueError("Truncated model stream")
    return "".join(content)
