"""Bounded Ollama NDJSON collection. Never publish partial model output."""
import json
from dataclasses import dataclass
from time import perf_counter

MAX_WIRE_BYTES = 65536
MAX_CONTENT = 2000
MAX_EVENTS = 1024


@dataclass
class StreamTiming:
    started: float
    first_content_ms: int | None = None
    done_ms: int | None = None
    event_count: int = 0
    load_ms: int | None = None
    prompt_ms: int | None = None
    generation_ms: int | None = None


def _duration_ms(value):
    return round(value / 1_000_000) if type(value) is int and 0 <= value <= 120_000_000_000 else None


async def collect_json_content(response, timing: StreamTiming | None = None) -> str:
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
        if timing is not None:
            timing.event_count = events
            if part and timing.first_content_ms is None:
                timing.first_content_ms = round((perf_counter() - timing.started) * 1000)
        if event["done"]:
            if event.get("done_reason", "stop") != "stop":
                raise ValueError("Incomplete model response")
            finished = True
            if timing is not None:
                timing.done_ms = round((perf_counter() - timing.started) * 1000)
                timing.load_ms = _duration_ms(event.get('load_duration'))
                timing.prompt_ms = _duration_ms(event.get('prompt_eval_duration'))
                timing.generation_ms = _duration_ms(event.get('eval_duration'))

    async for chunk in response.aiter_bytes():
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
