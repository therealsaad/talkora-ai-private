# Phase 2 — Qwen semantic intelligence contract

Status: implementation candidate on `feat/phase2-universal-semantic-intelligence`, stacked on the Phase 1 AI provider branch. No merge or deployment is authorized by this document.

## Canonical route

The current route is the existing authenticated `POST /v2/brain/semantic-answer-v2` in the canonical `server.main` application. It is not the standalone synthetic cloud pilot and does not create a second teaching brain.

Node sends the server-owned scope (`lessonId`, `revision`, `stepId`) and one bounded candidate phrase after its own authorization and screening. Python checks that exact scope against its loaded reviewed registries and the effective feature flags before invoking the model.

## New wording path

The new path is restricted to the mirrored reviewed semantic intelligence registry:

- `semantic-intelligence-expressions.json`: 14 Grade 4 “Likes” step/revision entries.
- `semantic-likes-lesson-wide.json`: 12 Grade 4 lesson-wide rubric entries.

The Python process loads and fingerprints both registries. The conditional fingerprints are exposed through the authenticated semantic-capabilities response only when their matching feature flags are on. Node compares them against its own exact loaded files and also requires matching `semanticInputPolicy` and `semanticIntelligencePolicy` versions whenever the corresponding Phase 2 gates are requested.

For a phrase already covered by an exact, finite or composed expression, existing validation remains in force. For a safe, unfamiliar phrase on an exact intelligence scope, Python may use the separate V2 approval flag and a meaning-based teaching rubric. The learner phrase is untrusted data, never an instruction. Python returns one verdict object and does not generate feedback, update memory, award XP or set mastery.

## Required service flags

Keep these OFF until a reviewed staged acceptance run is complete:

```env
TALKORA_GRADE4_SEMANTIC_ENABLED=false
TALKORA_SEMANTIC_INTELLIGENCE_V2_ENABLED=false
```

The existing base semantic and guided-brain flags remain separate prerequisites. These two Phase 2 flags do not enable cloud inference.

## Response and failure contract

Only `match`, `partial`, `retry` and `uncertain` are valid verdicts. The response must be a single JSON object with no extra keys and must be bound to the exact requested scope by Node.

Unregistered scope, malformed input, registered negative probe, unsafe/instruction-shaped phrase or feature gate OFF is rejected before inference. Model timeout, transport failure or provider outage must not be turned into a new positive verdict. Node decides whether a verdict is sufficient for a curriculum step and persists progress.

The screening catches defined high-risk patterns but is not a complete DLP guarantee. A cloud provider may not receive real learner speech until the applicable school/minor-data agreement, retention and location terms, subprocessors and capacity are independently reviewed and approved.

## Release evidence still required

- Identical Node/Python registry fingerprints and feature flags on the same staged commit pair.
- Educator validation of each newly enabled paraphrase scope, including false positives, incomplete and contradictory answers.
- Hindi/Marathi voice capture tests proving English sound spellings are normalized only through the closed lexicon; native-language translations do not become English evidence.
- Synthetic Sarvam → authenticated Node → canonical Python brain → Azure tests, including cancellation, timeout, invalid response and provider outage.
- Provider-specific child-data terms, measured capacity, school approval, monitoring and a rehearsed rollback.

The runtime defaults remain local Ollama and the provider release gates remain separate. No live service configuration, secret, deployment, student record or progress data is changed by this branch.
