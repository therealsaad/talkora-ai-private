"""Cloud Qwen transport for fixed synthetic certification only.

Never import this from a student endpoint. Local Ollama remains authoritative.
"""
import asyncio
import json
import os
from dataclasses import dataclass
from hashlib import sha256
from time import monotonic

import httpx

from .runtime_config import OLLAMA_NUM_CTX
from .semantic_calibration import CASES, calibration_request
from .universal_semantic_answer import (
    RUBRICS, DRAFT_RUBRICS, VERSION, UniversalSemanticRequest,
    evaluation_messages, resolve_rubric, validate_universal_verdict,
)

MAX_OUTPUT = 64
MAX_WIRE = 65536
TIMEOUT = 15

@dataclass(frozen=True)
class Provider:
    model: str
    url: str
    key_name: str

PROVIDERS = {
    "mixlayer": Provider("qwen/qwen3.5-4b-free", "https://mixlayer.ai/v1/chat/completions", "MIXLAYER_API_KEY"),
    "bytez": Provider("Qwen/Qwen3-4B-Instruct-2507", "https://api.bytez.com/models/v2/openai/v1/chat/completions", "BYTEZ_API_KEY"),
}

class CloudFailure(Exception):
    def __init__(self, reason: str, retryable: bool = False):
        super().__init__(reason)
        self.reason, self.retryable = reason, retryable


def synthetic_cases():
    """Only server-authored phrases. Requests may select an ID, never supply text."""
    cases = {}
    for case in CASES:
        name, _, _, expected, _ = case
        rubric, req = calibration_request(case)
        cases[name] = (rubric, req, expected, "smoke")
    for rubric in (*RUBRICS.values(), *DRAFT_RUBRICS.values()):
        for phrase, expected, negative in [
            *((p, "match", False) for p in dict.fromkeys(rubric["matches"] + rubric["candidates"])),
            *(([(rubric["negativeProbe"], "retry", True)]) if rubric.get("negativeProbe") else []),
        ]:
            req = UniversalSemanticRequest(version=VERSION, phrase=phrase,
                    **{k: rubric[k] for k in ("lessonId", "revision", "stepId")})
            try:
                resolve_rubric(req, negative_probe=negative)
            except ValueError:
                continue
            identity = json.dumps([req.lessonId, req.revision, req.stepId, phrase, expected])
            case_id = "registry-" + sha256(identity.encode()).hexdigest()[:24]
            cases[case_id] = (rubric, req, expected, "registry")
    return cases


def _request(provider: str, messages: list[dict]):
    spec = PROVIDERS[provider]
    key = os.getenv(spec.key_name, "").strip()
    if not key:
        raise CloudFailure("missing_provider_key")
    # Conservative UTF-8 byte budget, not an attestation of remote active context.
    if len(json.dumps(messages, ensure_ascii=False).encode()) > OLLAMA_NUM_CTX - MAX_OUTPUT - 1024:
        raise CloudFailure("context_budget_exceeded")
    payload = {"model": spec.model, "messages": messages, "temperature": 0,
               "max_tokens": MAX_OUTPUT, "stream": False}
    if provider == "mixlayer":
        payload.update(reasoning_effort="none", store=False,
                       response_format={"type": "json_object"})
    # Bytez documents both OpenAI SDK and a raw Authorization header; use its raw form.
    auth = "Bearer " + key if provider == "mixlayer" else key
    return spec, {"Authorization": auth}, payload


async def _infer(provider: str, messages: list[dict], client: httpx.AsyncClient) -> str:
    spec, headers, payload = _request(provider, messages)
    try:
        async with asyncio.timeout(TIMEOUT):
            async with client.stream("POST", spec.url, headers=headers, json=payload) as response:
                status = response.status_code
                if status != 200:
                    raise CloudFailure("upstream_" + str(status), status in (408, 429) or 500 <= status < 600)
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    data.extend(chunk)
                    if len(data) > MAX_WIRE:
                        raise CloudFailure("oversized_response")
    except (httpx.HTTPError, TimeoutError):
        raise CloudFailure("transport_unavailable", True) from None
    try:
        result = json.loads(data)
        if result.get("error") or result.get("model") != spec.model:
            raise ValueError
        choices = result["choices"]
        if len(choices) != 1 or choices[0]["finish_reason"] != "stop":
            raise ValueError
        msg = choices[0]["message"]
        raw = msg["content"]
        if not isinstance(raw, str) or len(raw) > 512 or msg.get("tool_calls"):
            raise ValueError
        usage = result.get("usage") or {}
        for field in ("prompt_tokens", "total_tokens"):
            if field in usage and (type(usage[field]) is not int or not 0 <= usage[field] <= OLLAMA_NUM_CTX):
                raise ValueError
        return validate_universal_verdict(json.loads(raw))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        raise CloudFailure("invalid_model_response") from None


async def run_case(case_id: str, provider: str, cases: dict, client: httpx.AsyncClient):
    rubric, req, expected, _ = cases[case_id]
    messages = evaluation_messages(rubric, req)
    chain = ("mixlayer", "bytez") if provider == "auto" else (provider,)
    attempts = []
    started = monotonic()
    for name in chain:
        try:
            actual = await _infer(name, messages, client)
        except CloudFailure as exc:
            attempts.append({"provider": name, "reason": exc.reason})
            if exc.retryable and name != chain[-1]:
                continue
            break
        return {"caseId": case_id, "provider": name, "model": PROVIDERS[name].model,
                "verdict": actual, "expected": expected, "passed": actual == expected,
                "attempts": attempts, "elapsedMs": round((monotonic() - started) * 1000),
                "studentReleaseCertified": False}
    return {"caseId": case_id, "provider": None, "model": None, "verdict": None,
            "expected": expected, "passed": False, "attempts": attempts,
            "elapsedMs": round((monotonic() - started) * 1000), "studentReleaseCertified": False}
