# Canonical Miss Julie teaching service (8002)

Use this directory, not the historical qwen-service snapshot. Keep your existing Python environment (CI uses Python 3.11), Ollama installation and model storage. Node/MongoDB is authoritative.

From this directory in PowerShell, with the existing venv active:

```powershell
git status
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q tests
ollama list
```

Set OLLAMA_MODEL to the exact already-installed, reviewed model name in the same terminal that starts Uvicorn. The previously used talkora-qwen:16k is an example, not a download requirement. Explicit OLLAMA_MODEL applies to the canonical KG/Class 1 and grounded Class 2 paths alike; if omitted, every canonical route uses talkora-qwen:16k. All inference calls use 16,384 context tokens and keep_alive=-1 to avoid changing runners. Set the existing matching TALKORA_SERVICE_KEY securely in Node and Python (at least 32 characters); do not print or commit it. Bind loopback only.

```powershell
$env:OLLAMA_URL = 'http://127.0.0.1:11434'
$env:OLLAMA_MODEL = 'talkora-qwen:16k'
python -m uvicorn server.main:app --host 127.0.0.1 --port 8002
```

Preserve existing pilot flags for already authorized lessons. New optional flags must remain off until their matching Node configuration, curriculum review and live acceptance are verified. /health is a process-liveness check, not proof of model generation. Do not use /chat as the classroom API; it is an experimental, gated legacy route. The actual Node bridge is /v1/brain/respond.

Live Qwen speech always uses Azure via Node; Priya 8001 is the prerecorded generation pipeline. Never send real learner history to diagnostic tools.

Related implementation notes: [grade profiles](README_GRADE_PROFILES.md), [grounded teaching](README_GROUNDED_COACH.md), [PDF ingestion](README_CURRICULUM_KNOWLEDGE.md), [reviewed knowledge](README_REVIEWED_KNOWLEDGE.md), [learning recall](README_LEARNING_RECALL.md).

## Qwen warm-up

Startup schedules a local empty Ollama generate request with keep_alive=-1 and 16K context. Disable only for isolated tests with TALKORA_QWEN_STARTUP_WARMUP=false. Authenticated Node callers can POST /v1/brain/warmup with the existing bridge key to retry or confirm loading; it returns 503 if unavailable. No student data or microphone is used. /health remains liveness. Warm-up does not prove teaching quality or voice latency. Model memory may still be reclaimed on restart or resource pressure.

## Local runtime acceptance

With both existing services and Ollama running, use `python -m server.runtime_check` for non-generation readiness. Run `python -m server.runtime_check --generate` explicitly to check actual local inference and Priya WAV output (may warm the existing cache). It reports elapsed times, model and voice identity, not generated text or secrets. This is not a student endpoint, educator review, microphone-to-speaker measurement, or proof that the lesson integration is ready.

## Class 1 Level 2 — Colours

The versioned `/v2/brain/teacher-turn` registry includes the reviewed Colours draft's 76 speaking step IDs (from the Talkor authored manifest). The shared Qwen runner accepts only the two neutral encouragement observations for Colours; raw student speech, colour answers, unregistered steps/revisions, and free-form intents are rejected before inference. Level 1 retains its existing policy. For a local synthetic acceptance, run the canonical service with `TALKORA_GUIDED_QWEN_ENABLED=true`, `TALKORA_GUIDED_CONVERSATION_ENABLED=true` and the existing matching bridge credential; run the Talkor backend's `check-colours-qwen.ts` runner separately. A registered draft is not student publication.
