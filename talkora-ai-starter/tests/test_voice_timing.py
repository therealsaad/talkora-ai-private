import logging
import json
from types import SimpleNamespace

from server.voice_timing import accepted_id, timing_id, log_qwen_timing

ID = "12345678-1234-4abc-8def-123456789abc"

def test_timing_opt_in_and_whitelist(monkeypatch, caplog):
    monkeypatch.delenv("TALKORA_VOICE_LATENCY_ENABLED", raising=False)
    assert accepted_id(ID) is None
    monkeypatch.setenv("TALKORA_VOICE_LATENCY_ENABLED", "true")
    assert accepted_id("student-private") is None
    assert accepted_id(ID) == ID
    timing = SimpleNamespace(first_content_ms=75, done_ms=300, load_ms=-1,
                             prompt_ms=20, generation_ms=280, student="private")
    token = timing_id.set(ID)
    try:
        with caplog.at_level(logging.INFO, logger="uvicorn.error"):
            log_qwen_timing(timing, 305)
        item = json.loads(caplog.records[-1].getMessage())
        assert item == {"message":"Voice latency timing","timingId":ID,"stage":"qwen",
                        "success":True,"firstContentMs":75,"doneMs":300,"validatedMs":305,
                        "promptMs":20,"generationMs":280}
    finally:
        timing_id.reset(token)
    assert timing_id.get() is None
