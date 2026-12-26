# Phase 1 — real teaching engine provider migration (candidate)

Baseline: AI repository main 96a9562; application main 2b780cf. The existing
server.main routes and curriculum-specific answer validators remain in place.
The separate cloud_pilot_app is not a classroom backend.

| Work package | Tasks | State |
|---|---|---|
| Inventory | 1.1 | Existing inference paths, local readiness, synthetic pilot and admission reviewed |
| Transport | 1.2–1.7 | Shared transport integrated; Mixlayer, Bytez and dedicated HTTPS candidates; Ollama remains default; KG and legacy routes remain local |
| Contracts | 1.8–1.10 | Explicit model identity, conservative 16K byte budget, bounded structured output and existing route validation; remote 16K capability unverified |
| Reliability | 1.11–1.14 | Ordered outage-only failover, bounded wall clock, existing admission, process-local cooldown, cancellation propagation, numeric-only usage/timing; no distributed quota or true cloud streaming |
| Release | 1.15–1.20 | BLOCKED: provider terms and capacity, Node bridge/model agreement, deployment, hosted classroom acceptance, production certification |

Cloud mode is currently **only for isolated synthetic staging**, not a production
switch. Startup rejects cloud selection in production. A staging configuration
must have a matching 32+ character bridge key, admission enabled, explicit models
and credentials. It must never be connected to production student traffic or data.
The authenticated provider-capabilities route reports configured candidates and
explicitly denies certification. The existing production readiness route returns
503 in cloud candidate mode; semantic capabilities do not impersonate the
canonical Ollama model. Startup does not warm local Ollama in cloud staging.
Use an isolated local staging runner to exercise server.main with synthetic
curriculum turns (not the separate pilot). Do not deploy the candidate to the
production Railway service.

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
