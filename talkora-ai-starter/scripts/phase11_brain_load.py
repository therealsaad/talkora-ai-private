"""Explicit, bounded local staging probe. No real student records or provider keys in output."""
import argparse
import asyncio
from collections import Counter
import json
import math
import os
from time import perf_counter

import httpx

URL = "http://127.0.0.1:8002/v1/brain/respond"
BODY = {
    "grade": 2, "levelId": "g02-l01", "studentName": "Learner",
    "studentMessage": "What does glad mean?", "preferredExplanationLanguage": "English",
    "class2Context": {
        "version": 1, "grade": 2, "lessonKey": "g02-l01",
        "activityKey": "class2-l01-v1-vocab-glad", "reviewStatus": "draft",
        "sourceStatus": "unverified", "sourceChapter": "1.1",
        "objectives": ["Understand glad."], "introduction": "Glad means happy.",
        "listeningInput": None, "question": "What does glad mean?",
        "hints": {"en": "Think of a happy feeling."},
        "learner": {"attempts": 2, "supported": 1, "independent": 0}, "strategy": "RETEACH"
    }
}


def percentile(values, p):
    return round(sorted(values)[max(0, math.ceil(len(values)*p)-1)]) if values else None


async def run(total, concurrency, key):
    counts = Counter()
    durations = []
    good = []
    remaining = iter(range(total))
    started = perf_counter()
    async with httpx.AsyncClient(timeout=10.0, trust_env=False, follow_redirects=False,
                                 limits=httpx.Limits(max_connections=concurrency),
                                 headers={"X-Talkora-Service-Key": key}) as client:
        async def worker():
            for _ in remaining:
                t = perf_counter()
                success = False
                try:
                    result = await client.post(URL, json=BODY)
                    if result.status_code == 200:
                        body = result.json()
                        success = (isinstance(body.get("message"), str) and bool(body["message"].strip())
                                   and body.get("activityComplete") is False)
                        counts["validated" if success else "invalid_success"] += 1
                    else:
                        counts[f"http_{result.status_code}"] += 1
                except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                    counts["transport_or_invalid_response"] += 1
                duration = (perf_counter()-t)*1000
                durations.append(duration)
                if success:
                    good.append(duration)
        await asyncio.gather(*(worker() for _ in range(concurrency)))
    return {"kind": "local_synthetic_brain_probe", "requests": total, "concurrency": concurrency,
            "outcomes": dict(counts), "elapsedMs": round((perf_counter()-started)*1000),
            "allResponses": {"p50Ms": percentile(durations,.5), "p95Ms": percentile(durations,.95)},
            "validatedOnly": {"count": len(good), "p50Ms": percentile(good,.5), "p95Ms": percentile(good,.95)},
            "limitation": "Brain HTTP round trip only; not classroom throughput, GPU telemetry or end-to-end audio latency."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, choices=range(1,9), default=1)
    parser.add_argument("--requests", type=int, choices=range(1,61), default=20)
    parser.add_argument("--confirm-isolated-staging", action="store_true")
    args = parser.parse_args()
    key = os.getenv("TALKORA_SERVICE_KEY", "")
    if not args.confirm_isolated_staging or len(key) < 32:
        parser.error("Requires isolated local staging confirmation and existing service key in environment")
    report = asyncio.run(run(args.requests, args.concurrency, key))
    print(json.dumps(report, indent=2))
    if not report["validatedOnly"]["count"] or report["outcomes"].get("invalid_success"):
        raise SystemExit(1)
