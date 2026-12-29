# Phase 1 — real teaching engine provider migration (candidate)

Baseline: AI repository main `af04c99f`; application main `cfda72e0` (26 December 2026). The existing
server.main routes and curriculum-specific answer validators remain in place.
The separate cloud_pilot_app is not a classroom backend.

| Work package | Tasks | State |
|---|---|---|
| Inventory | 1.1 | Existing inference paths, local readiness, synthetic pilot and admission reviewed |
| Transport | 1.2–1.7 | Shared transport integrated; Mixlayer, Bytez and dedicated HTTPS candidates; Ollama remains default; KG and legacy routes remain local |
| Contracts | 1.8–1.10 | Explicit model identity, conservative 16K byte budget, bounded structured output and existing route validation; remote 16K capability unverified |
| Reliability | 1.11–1.14 | Ordered outage-only failover, bounded wall clock, existing admission, process-local cooldown, cancellation propagation, numeric-only usage/timing; no distributed quota or true cloud streaming |
| Release | 1.15–1.20 | BLOCKED: provider terms and capacity, Node bridge/model agreement, deployment, hosted classroom acceptance, production certification |

Cloud inference remains **disabled by default**. The provider chain defaults
to `ollama`; the synthetic candidate path remains restricted to an isolated
staging environment. A separate production candidate gate now exists, but it
requires the production voice guard, bounded Qwen admission, a strong distinct
bridge secret, an explicit local Ollama fallback, exact reviewed Mixlayer/Bytez
model identities, and every approval below set to `YES`:

- `TALKORA_CLOUD_STUDENT_TRAFFIC_ENABLED`
- `TALKORA_CLOUD_PROVIDER_TERMS_APPROVED`
- `TALKORA_CLOUD_CHILD_DATA_APPROVED`
- `TALKORA_CLOUD_CAPACITY_APPROVED`
- `TALKORA_CLOUD_CLASSROOM_ACCEPTANCE_APPROVED`
- `TALKORA_CLOUD_SCHOOL_RELEASE_APPROVED`

These settings are a manual release attestation, not evidence that the approvals
have happened. The service still reports `cloudStudentReleaseCertified=false`
and `remoteContextVerified=false`; remote context length, provider processing
terms, child-data handling, sustained capacity and real classroom quality remain
independently unverified. Never infer privacy from `store=false`.

The canonical authenticated `/v1/brain/respond` route now uses the shared provider
transport only when the production gate is fully satisfied. It sends a reduced
curriculum/turn context to cloud providers rather than child names, avatar,
saved memory, historical mistakes or conversation history. The learner's current
utterance is still necessary for teaching and must not be sent until the school's
provider/data-processing approvals are in place. Node retains authorization,
curriculum validation, progress and memory ownership. Local Ollama remains the
last-resort inference fallback. A valid negative verdict is never retried on a
different provider; only retryable transport/upstream failures can fail over.

Synthetic staging is still separate from production student release. Use an
isolated staging runner with synthetic accounts to exercise the real engine
routes, not the standalone `cloud_pilot_app`. Do not deploy a candidate to the
live Railway service.

## Release evidence still required

1. Verify the actual vendor API, exact model revision, context, JSON behavior,
   approved processing location/retention/no-training terms and child-data
   agreement; do not infer privacy from store=false. Verify dedicated endpoint
   ownership and network egress allowlist.
2. Select measured inference capacity and define admission/latency SLOs;
   implement distributed rate limits, queue ownership and circuit state before
   horizontally scaling. Current counters are per process.
3. Negotiate Node/Python model and provider readiness contracts, matching service
   secret and private Railway origin. Never send credentials to the browser.
   Do not change student publication gates or use synthetic readiness as release.
4. Exercise authenticated synthetic end-to-end Sarvam → real teaching engine →
   Azure → progression, multilingual cases, retries, interrupted speech and
   concurrent classroom usage; verify no false progress or KG regression.
5. Run all CI, deploy staged revision only, verify rollback plus recovery,
   get educator/privacy sign-off and capacity evidence, then separately approve
   production activation. No existing database, UI, curriculum or progress
   changes are required by this transport patch.

6. Obtain a written provider-specific data-processing agreement for school/minor
   data before approving the child-data gate. Mixlayer's current Security page
   describes zero-retention-by-default inference, but its Privacy Policy says
   request/response bodies may be stored in limited circumstances and its Terms
   permit request/response/log/metadata retention for up to one year unless
   separately agreed in writing. Confirm the applicable account settings,
   exception handling, location, subprocessors and contract in writing; do not
   treat `store=false` as the agreement. Bytez retention, training, processing
   location and child-data terms must be separately obtained and reviewed.


## Current release blocker

The code branch does not change Railway or Vercel. The live Node backend still
needs a verified private AI service origin and the same existing 32+ character
`TALKORA_SERVICE_KEY` on both services. Do not point
`TALKORA_CLASS1_AI_URL` at the synthetic pilot host, and do not create or rotate
a production key as part of this code change. Confirm the actual Railway AI
service, private networking, model readiness, matching Node/Python model and
provider settings before any live traffic.

The Node repository must mirror the provider and approval values and verify the
authenticated brain capability contract before declaring cloud voice-ready.
Passing Python unit tests or synthetic provider cases is not production
certification. Keep the existing local-Qwen/default configuration until the
separate hosted classroom and school release review is complete.

## Protected canonical Railway staging (no learner data)

Use a separate staging service/environment, not the currently live backend or standalone pilot. Source this PR branch, root `/talkora-ai-starter`, port 8002, health path `/health`. Start `python -m server.launch --host 0.0.0.0 --port 8002`. Keep access restricted and use a new staging-only bridge key, never a production or pilot key. Do not copy MongoDB, S3 or student credentials to this service.

Set `TALKORA_ENV=staging`, `TALKORA_CLOUD_RUNTIME_STAGE=synthetic`, `TALKORA_PRODUCTION_VOICE_GUARD=false`, `TALKORA_QWEN_ADMISSION_ENABLED=true`, `TALKORA_CLOUD_STUDENT_TRAFFIC_ENABLED=NO`, `TALKORA_CLOUD_PILOT_ENABLED=NO`, `TALKORA_ENABLE_EXPERIMENTAL_CHAT=false`, an explicit cloud-only provider chain, the verified provider model IDs and rotated provider credentials. Keep all production approval flags off. A cloud-only staging chain needs no local Ollama process. Enable only the existing synthetic curriculum test flags needed for the acceptance case. This does not authorize use of real child data.

Check /health for runtimeMode=synthetic-canonical-staging. With the staging bridge key, check /v1/brain/provider-capabilities and the existing authenticated semantic and teaching routes using only authored synthetic examples. /v1/brain/ready must remain 503 in staging; wrong/missing key must be rejected. Record real provider/model and timing, not transcripts or credentials. Do not point production Node to this service. The KG compatibility branch continues to use its existing local inference path. In production the current gate still requires a reachable hosted loopback Ollama fallback and independent provider, privacy, capacity and classroom evidence; cloud-only staging is not a production readiness claim.
