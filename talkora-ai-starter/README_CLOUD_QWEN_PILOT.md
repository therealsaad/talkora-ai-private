# Cloud Qwen synthetic certification (Railway)

This is a separate **operator-only** app, NOT a replacement for server.main or
a production readiness bypass. It accepts only fixed case IDs and sends
repository-authored synthetic rubric messages. No student routes, transcripts,
audio, identities, database or progress. The existing local canonical Ollama
contract, 16K readiness attestation and deterministic teaching fallback remain
untouched. Do not point TALKORA_CLASS1_AI_URL at this service.

## Providers

- Mixlayer: qwen/qwen3.5-4b-free (different from our canonical model).
  https://docs.mixlayer.com/api-reference/inference-ap-is/inference-apis
  https://docs.mixlayer.com/qwen-3-5
- Bytez: Qwen/Qwen3-4B-Instruct-2507 (listed model, authenticated access not yet tested).
  https://bytez.com/model/Qwen/Qwen3-4B-Instruct-2507/related
  https://docs.bytez.com/http-reference/examples/openai-compliant/chatCompletionsExample.md
  https://docs.bytez.com/model-api/docs/billing

All calls use fixed HTTPS endpoints, no redirects, capped output and time,
conservative 16K input budget (not an exact tokenizer count or remote context
attestation), strict verdict parsing, and explicit model identity checks.
The pilot uses non-streaming completions; it never reports student certification.
Mixlayer disables reasoning and requests no persistence; this is not a provider
privacy guarantee. Bytez's free open-model plan permits one concurrent request.
Run one replica and one worker. Auto fallback is explicit and happens only for
transport failure, 408/429/5xx, not wrong verdicts or authentication failures.

## Railway setup

The supplied Railway candidate URL is
`https://talkora-ai-private-production.up.railway.app`. **Do not assume it is
running this pilot app merely because the hostname responds.** Verify the
Railway service root directory is `/talkora-ai-starter`, its start command is
the pilot command below, and its private pilot variables are configured. If
that host currently runs `server.main:app`, keep it as the canonical brain and
create a separate Railway staging service for this pilot. Create the staging
service from this repo, root directory `/talkora-ai-starter` (existing Dockerfile).
Override start command:

    python -m uvicorn server.cloud_pilot_app:app --host 0.0.0.0 --port 8002 --workers 1 --no-access-log

Set PORT=8002 and healthcheck path /health; keep network access private if
possible. Health is process liveness only and does not contact providers.
Set these private variables in that staging service:

    TALKORA_CLOUD_PILOT_ENABLED=YES
    TALKORA_CLOUD_PILOT_KEY=<new independent random 32+ character secret>
    MIXLAYER_API_KEY=<your existing Mixlayer credential>
    BYTEZ_API_KEY=<your existing Bytez credential>

Never commit credentials or add them to Vercel/public environment variables.
Use an authorized account administrator and disable automatic paid top-ups
before running batches. Do not send any learner data until school approval,
provider retention/processing terms, live validation and student release
requirements have all been reviewed.

## Checks

Run offline:

    python -m unittest discover -s tests -p test_cloud_qwen_pilot.py -v

The paired Talkor operator command runs nine calibration smoke cases by default.
The registry suite exposes fixed positive/negative cases in bounded batches,
not automatically: see the Talkor cloud pilot runbook. It is not equivalent
to the existing full Node classroom suite (which must still be run after any
future authorized production integration). No credentials are required by CI.
