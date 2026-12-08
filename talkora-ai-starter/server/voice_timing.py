"""Opt-in anonymous numeric voice telemetry; never log model content."""
from contextvars import ContextVar
import json
import logging
import os
import re

timing_id = ContextVar("voice_timing_id", default=None)

def accepted_id(value):
    if os.getenv("TALKORA_VOICE_LATENCY_ENABLED") != "true" or not isinstance(value, str):
        return None
    return value if re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", value) else None

def log_qwen_timing(timing, validated_ms):
    correlation = timing_id.get()
    if not correlation:
        return
    values = {"firstContentMs": timing.first_content_ms, "doneMs": timing.done_ms,
              "validatedMs": validated_ms, "loadMs": timing.load_ms,
              "promptMs": timing.prompt_ms, "generationMs": timing.generation_ms}
    clean = {key: value for key, value in values.items()
             if type(value) is int and 0 <= value <= 120000}
    logging.getLogger("uvicorn.error").info("%s", json.dumps({
        "message": "Voice latency timing", "timingId": correlation,
        "stage": "qwen", "success": True, **clean
    }, separators=(",", ":")))
