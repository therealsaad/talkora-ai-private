"""Persistent local/hosted 8002 runner; no secret or student data in output."""
import argparse
import asyncio
import os
import sys

import httpx
import uvicorn

from .runtime_env import load_runtime_env


async def _check_config():
    from .brain_readiness import validate_guard
    from .runtime_config import local_ollama_url, CANONICAL_QWEN_MODEL, ollama_model
    key = os.getenv("TALKORA_SERVICE_KEY", "")
    if len(key.strip()) < 32 or key != key.strip() or key.startswith("replace-"):
        raise ValueError("Set the existing matching TALKORA_SERVICE_KEY in the service .env")
    if ollama_model() != CANONICAL_QWEN_MODEL:
        raise ValueError("Use OLLAMA_MODEL=qwen3:4b-instruct")
    local_ollama_url()
    validate_guard()


def main(argv=None):
    load_runtime_env()
    parser = argparse.ArgumentParser(description="Talkora canonical Qwen brain")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--host", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Validate configuration only")
    group.add_argument("--ready", action="store_true", help="Check the authenticated running brain")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    # Non-loopback bind is for an explicitly protected container/private network.
    from .model_provider import synthetic_cloud_candidate
    production_bind = (os.getenv("TALKORA_ENV") == "production"
                       and os.getenv("TALKORA_PRODUCTION_VOICE_GUARD") == "true")
    # Staging may bind on a protected host only with the strict synthetic
    # canonical configuration; _check_config still validates key and admission.
    if args.host != "127.0.0.1" and not (production_bind or synthetic_cloud_candidate()):
        parser.error("Non-loopback binding requires production voice guard or authenticated synthetic canonical staging")
    try:
        asyncio.run(_check_config())
    except (ValueError, RuntimeError):
        print("Brain configuration invalid: check the matching 32+ character service key, canonical local model, guard and admission settings.", file=sys.stderr)
        return 1
    if args.check:
        print("Configuration valid: qwen3:4b-instruct / 16384 context. Not live readiness.")
        return 0
    if args.ready:
        try:
            with httpx.Client(timeout=5, follow_redirects=False, trust_env=False) as client:
                response = client.get(f"http://127.0.0.1:{args.port}/v1/brain/ready",
                                      headers={"X-Talkora-Service-Key": os.environ["TALKORA_SERVICE_KEY"]})
                ready = response.status_code == 200 and response.json().get("ready") is True
        except (httpx.HTTPError, ValueError, AttributeError):
            ready = False
        print("Brain ready" if ready else "Brain not ready (check model, service and matching key)")
        return 0 if ready else 1
    # Keep one ASGI worker per runner. Do not read/print credentials or log URL
    # query strings from requests; Ollama remains local to this network namespace.
    uvicorn.run("server.main:app", host=args.host, port=args.port, workers=1, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
