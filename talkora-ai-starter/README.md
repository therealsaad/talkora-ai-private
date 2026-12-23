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

The canonical local runner is qwen3:4b-instruct (16,384 tokens). No new model download is required on the existing Windows installation. Copy the configuration template once; do not overwrite an existing .env. In .env, set the existing matching TALKORA_SERVICE_KEY (32+ characters) from the backend and retain your already approved flags. Do not paste credentials in chat or commit them.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
python -m pip install -r requirements.txt
python -m server.launch --check
python -m server.launch
```

For later starts, just activate your venv and run `python -m server.launch`. Existing shell variables override .env, so remove old model/flag overrides from that terminal if they conflict. In a separate terminal, `python -m server.launch --ready` uses the same key to check actual runner readiness; an unauthenticated GET to /v1/brain/ready is intentionally denied.

Preserve existing pilot flags for already authorized lessons. New optional flags must remain off until their matching Node configuration, curriculum review and live acceptance are verified. /health is a process-liveness check, not proof of model generation. Do not use /chat as the classroom API; it is an experimental, gated legacy route. The actual Node bridge is /v1/brain/respond.

Live Qwen speech always uses Azure via Node; Priya 8001 is the prerecorded generation pipeline. Never send real learner history to diagnostic tools.

Related implementation notes: [grade profiles](README_GRADE_PROFILES.md), [grounded teaching](README_GROUNDED_COACH.md), [PDF ingestion](README_CURRICULUM_KNOWLEDGE.md), [reviewed knowledge](README_REVIEWED_KNOWLEDGE.md), [learning recall](README_LEARNING_RECALL.md).

## Qwen warm-up

Startup schedules a local empty Ollama generate request with keep_alive=-1 and 16K context. Disable only for isolated tests with TALKORA_QWEN_STARTUP_WARMUP=false. Authenticated Node callers can POST /v1/brain/warmup with the existing bridge key to retry or confirm loading; it returns 503 if unavailable or if Ollama /api/ps does not confirm the canonical model and 16384 context_length. No student data or microphone is used. /health remains liveness. Warm-up does not prove teaching quality or voice latency. Model memory may still be reclaimed on restart or resource pressure.

## Local runtime acceptance

With both existing services and Ollama running, use `python -m server.runtime_check` for non-generation readiness. Run `python -m server.runtime_check --generate` explicitly to check actual local inference and Priya WAV output (may warm the existing cache). It reports elapsed times, model and voice identity, not generated text or secrets. This is not a student endpoint, educator review, microphone-to-speaker measurement, or proof that the lesson integration is ready.

## Class 1 Level 2 — Colours

The versioned `/v2/brain/teacher-turn` registry includes the reviewed Colours draft's 76 speaking step IDs (from the Talkor authored manifest). The shared Qwen runner accepts only the two neutral encouragement observations for Colours; raw student speech, colour answers, unregistered steps/revisions, and free-form intents are rejected before inference. Level 1 retains its existing policy. For a local synthetic acceptance, run the canonical service with `TALKORA_GUIDED_QWEN_ENABLED=true`, `TALKORA_GUIDED_CONVERSATION_ENABLED=true` and the existing matching bridge credential; run the Talkor backend's `check-colours-qwen.ts` runner separately. A registered draft is not student publication.


## Phase 12: protected hosted runtime

The Dockerfile packages the API and reviewed assets, not model weights, .env,
student data or Priya 8001. For a dedicated Linux compute host, the optional
Compose bundle keeps Ollama and the brain in one network namespace, with only
127.0.0.1:8002 published on the host and no Ollama port published. Choose a tested
Ollama image tag in .env, use the same bridge secret as Node, and start:

    docker compose up -d --build
    docker compose exec ollama ollama list
    docker compose exec ollama ollama pull qwen3:4b-instruct
    docker compose ps

Pull only if the model is absent on that new host. Existing native Ollama on
Windows should use the launcher instead; do not duplicate its model storage.
For an NVIDIA-equipped Linux Docker host, use both compose.yml and
compose.gpu.yml with the supported GPU runtime. A CPU host may be too slow.
Use a private authenticated network or a TLS reverse proxy restricted to
backend access; never forward 11434 or open 8002 directly to the public.
A single worker and default one active model request remain intentional:
raise capacity/replicas only after actual load and latency measurement.
