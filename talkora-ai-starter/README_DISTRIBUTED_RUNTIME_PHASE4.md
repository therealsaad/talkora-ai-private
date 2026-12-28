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

## Remaining Phase 4 work

- Node has existing MongoDB-backed distributed HTTP rate limits; preserve them. It still needs a reviewed Redis client/lockfile change and shared distributed voice/session admission before multi-replica realtime voice can be considered safe.
- Browser realtime tickets, recognition receipts, progressive audio tickets and the current Node voice admission maps are still process-local.
- Redis deployment, ACLs, TLS, persistence/eviction policy, monitoring, failover and recovery rehearsal are not provisioned by this PR.
- MongoDB atomic progress/idempotency, connection pool sizing, database indexes and session continuity across a brain restart remain separate work packages.
- No live Redis endpoint, production environment, credential, student data, database, S3 object or deployed service was changed.
