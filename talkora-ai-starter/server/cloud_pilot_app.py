"""Isolated Railway application: no student routes, database, audio or progress."""
import asyncio
import hmac
import os
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request

from .runtime_env import load_runtime_env

load_runtime_env()

from .cloud_qwen import PROVIDERS, run_case, synthetic_cases

CASES = synthetic_cases()
lock = asyncio.Lock()

def enabled():
    return os.getenv("TALKORA_CLOUD_PILOT_ENABLED") == "YES"


async def authorized(request: Request):
    secret = os.getenv("TALKORA_CLOUD_PILOT_KEY", "")
    if not enabled() or len(secret) < 32 or secret.startswith("replace-"):
        raise HTTPException(503, "Synthetic cloud pilot disabled")
    if not hmac.compare_digest(secret.encode(), request.headers.get("x-talkora-cloud-pilot-key", "").encode()):
        raise HTTPException(401, "Pilot authentication required")


@asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(timeout=15, follow_redirects=False, trust_env=False) as client:
        app.state.http = client
        yield


app = FastAPI(title="Talkora synthetic cloud Qwen pilot", docs_url=None, redoc_url=None,
              openapi_url=None, lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "syntheticOnly": True, "studentReleaseCertified": False}


@app.get("/v1/cloud-pilot/cases", dependencies=[Depends(authorized)])
async def list_cases(suite: Literal["smoke", "registry"] = "smoke"):
    return {"caseIds": [k for k, v in CASES.items() if v[3] == suite],
            "models": {k: v.model for k, v in PROVIDERS.items()},
            "contextBudget": 16384, "activeContextVerified": False,
            "studentReleaseCertified": False}


@app.post("/v1/cloud-pilot/{provider}/{case_id}", dependencies=[Depends(authorized)])
async def check_case(provider: Literal["mixlayer", "bytez", "auto"], case_id: str, request: Request):
    if case_id not in CASES or request.url.query or (await request.body()):
        raise HTTPException(400, "Select a registered synthetic case; no input body")
    if lock.locked():
        raise HTTPException(429, "Pilot busy")
    async with lock:
        return await run_case(case_id, provider, CASES, request.app.state.http)
