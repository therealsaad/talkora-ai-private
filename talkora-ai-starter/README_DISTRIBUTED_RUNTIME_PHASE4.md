# Phase 4 — distributed runtime coordination (AI brain)

Status: candidate implementation on `feat/phase4-distributed-runtime-coordination`. This branch is stacked on the existing Phase 2 AI draft; it does not authorize a merge, deployment, Redis provisioning or production flag change.

## Implemented in this increment

The canonical FastAPI brain now has an optional Redis-backed Qwen admission queue. When `TALKORA_QWEN_DISTRIBUTED_ADMISSION_ENABLED=true`:

- Every worker in the same configured namespace shares the same global active inference count and bounded FIFO queue.
- Atomic Redis Lua scripts coordinate queue admission, lease promotion, lease renewal and release.
- Leases expire if a worker dies. A worker cannot renew an already expired lease after capacity has been reassigned.
- Queue cancellation removes the opaque waiter token immediately; request cancellation releases the active lease.
- A keepalive renews active leases. If the lease is lost or Redis becomes unavailable, the inference task is cancelled/fails closed.
- Only random opaque tokens and timestamps are stored in Redis. Student IDs, prompts, transcripts, responses and progress are not written there.
- Script keys share one Redis Cluster hash slot when the namespace contains a hash tag; a tag is added automatically when omitted.
- Authenticated provider-capabilities reports `coordination=redis-distributed` only after the service has connected and passed Redis startup checks.

The current process-local semaphore remains the default development path when the feature flag is off.

## Enablement contract

The feature is OFF by default. Do not set these in any live environment as part of this PR:

```env
TALKORA_QWEN_DISTRIBUTED_ADMISSION_ENABLED=false
TALKORA_REDIS_URL=
TALKORA_REDIS_QWEN_NAMESPACE=talkora:qwen:v1
TALKORA_QWEN_MAX_ACTIVE=1
TALKORA_QWEN_MAX_QUEUED=4
TALKORA_QWEN_QUEUE_WAIT_MS=250
TALKORA_QWEN_LEASE_MS=15000
```

When the flag is explicitly enabled, a reachable `redis://` or `rediss://` service is mandatory at startup. Missing or unavailable Redis is a startup failure; inference never silently falls back to a per-worker semaphore. Use separate Redis services or namespaces for distinct environments, apply network ACLs and TLS, and set an appropriate key prefix per brain deployment.

Redis is temporary coordination only. MongoDB remains the canonical student, session, progress, mastery and history store.

## Validation

The AI CI workflow now provides an isolated Redis 7 service to test:
- two independent worker objects share one global active limit;
- queue order and queue overflow are deterministic;
- cancellation removes a queued token;
- a crashed worker's lease expires and capacity recovers;
- an expired owner cannot revive a lease after reassignment;
- unavailable Redis fails closed;
- Redis Cluster script keys use the same hash slot.

These tests validate the Python brain admission component only. They do not prove Railway networking, Redis availability/capacity, cross-region latency, Node-to-brain affinity, provider concurrency or school-scale performance.

## Related Node runtime work and remaining Phase 4 gaps

The matching Node work is being developed separately in [Talkor PR #291](https://github.com/therealsaad/talkor/pull/291), stacked on its Phase 3 draft and also intentionally unmerged:

- Node now has a Redis-backed global voice lease for guided HTTP turns and realtime speech sockets, with global/per-school/one-student capacity and lease renewal.
- Node's one-use realtime tickets, guided recognition receipts, and guided/review/Colours progressive reply tickets use encrypted, scope-bound Redis state when the Node distributed-state flag is enabled. Lua consume is atomic, and issuing a replacement invalidates the older ticket for that exact scope.
- MongoDB remains the source of truth for the student/session/progress records; Redis contains only opaque admission tokens or encrypted short-lived ticket payloads.
- Node's separate Class 2 progressive audio/viseme stream handoff is still process-local. Its production release guard blocks multi-replica enablement while `TALKORA_PROGRESSIVE_SUPPORT_ENABLED=true`. The separate validated-audio prefetch is a best-effort cache; a cache miss must fall back to normal synthesis, never to lost progress or an unbound session.

The remaining joint Phase 4 work is:

1. Move the Class 2 progressive audio/viseme stream and cancellation coordination to a genuinely shared streaming transport, or keep it disabled for multi-replica classrooms.
2. Complete the Map/Set inventory and classify remaining entries as request-local, worker-local caches or correctness-critical distributed state.
3. Add dashboards/alerts for global active/queued/rejected/expired Qwen and voice leases without student IDs or transcripts.
4. Measure MongoDB pool settings and indexes before changing them; do not increase pools until the deployed tier and replica connection budget are known.
5. Provision Redis with approved TLS/ACLs, environment-specific namespaces, persistence/eviction policy, monitoring, failover and a recovery drill only through a separately authorized infrastructure change.

The two draft PRs are code candidates, not evidence of a tested production Redis topology. The AI CI validates the Qwen admission component; the Node CI validates voice admission, ticket/receipt state and transactional learner progress. Neither certifies school-scale capacity, cross-region performance, provider limits or production release.

No live Redis endpoint, production environment, credential, student data, database, S3 object or deployed service was changed.
