"""Shared teaching inference transport. Existing route validators own all decisions.

Cloud candidates are restricted to authenticated, isolated synthetic staging
until model, privacy, capacity and cross-service release contracts are verified.
"""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json as codec
import logging
import os
from time import monotonic
from urllib.parse import urlsplit

import httpx

from .runtime_config import OLLAMA_NUM_CTX, local_ollama_url, ollama_model

LOG = logging.getLogger("uvicorn.error")
ENDPOINTS = {
    "mixlayer": ("https://mixlayer.ai/v1/chat/completions", "MIXLAYER_API_KEY"),
    "bytez": ("https://api.bytez.com/models/v2/openai/v1/chat/completions", "BYTEZ_API_KEY"),
}
MAX_WIRE = 65536
MAX_OUTPUT = 512
DEADLINE = 6.0


@dataclass(frozen=True)
class Provider:
    name: str
    model: str
    url: str
    key_name: str


class ProviderUnavailable(httpx.RequestError):
    def __init__(self, reason, retryable=False, *, upstream_status=None, retry_after=None):
        super().__init__(reason)
        self.retryable = retryable
        self.upstream_status = upstream_status
        self.retry_after = retry_after


def retry_after_seconds(value):
    """Accept only a bounded numeric Retry-After; never log arbitrary headers."""
    if not value or len(value) > 5 or not value.isascii() or not value.isdecimal():
        return None
    return min(int(value), 86400)


def _environment() -> str:
    return (os.getenv("TALKORA_ENV") or os.getenv("ENVIRONMENT")
            or os.getenv("NODE_ENV") or "development").strip().lower()


def _strong_bridge_key() -> bool:
    value = os.getenv("TALKORA_SERVICE_KEY", "").strip()
    return len(value) >= 32 and not value.lower().startswith(
        ("test", "demo", "change-me", "replace-me", "placeholder")
    )


def synthetic_cloud_candidate() -> bool:
    """Cloud inference in a dedicated synthetic-only staging environment."""
    names = tuple(x.strip() for x in os.getenv("TALKORA_MODEL_PROVIDER_CHAIN", "ollama").split(","))
    return (
        _environment() == "staging"
        and os.getenv("TALKORA_CLOUD_RUNTIME_STAGE") == "synthetic"
        and os.getenv("TALKORA_PRODUCTION_VOICE_GUARD") != "true"
        and names != ("ollama",)
    )


def production_cloud_candidate() -> bool:
    """Manual fail-closed release attestation; never enabled by defaults."""
    approvals = (
        "TALKORA_CLOUD_STUDENT_TRAFFIC_ENABLED",
        "TALKORA_CLOUD_PROVIDER_TERMS_APPROVED",
        "TALKORA_CLOUD_CHILD_DATA_APPROVED",
        "TALKORA_CLOUD_CAPACITY_APPROVED",
        "TALKORA_CLOUD_CLASSROOM_ACCEPTANCE_APPROVED",
        "TALKORA_CLOUD_SCHOOL_RELEASE_APPROVED",
    )
    return (
        _environment() == "production"
        and os.getenv("TALKORA_PRODUCTION_VOICE_GUARD") == "true"
        and os.getenv("TALKORA_QWEN_ADMISSION_ENABLED") == "true"
        and _strong_bridge_key()
        and all(os.getenv(name) == "YES" for name in approvals)
    )


def provider_chain():
    names = tuple(x.strip() for x in os.getenv("TALKORA_MODEL_PROVIDER_CHAIN", "ollama").split(","))
    allowed = (*ENDPOINTS, "dedicated", "ollama")
    if not names or len(set(names)) != len(names) or any(n not in allowed for n in names):
        raise ValueError("Invalid model provider chain")
    if "ollama" in names and names[-1] != "ollama":
        raise ValueError("Local fallback must be last")
    if names == ("ollama",):
        return names

    staging = synthetic_cloud_candidate()
    production = production_cloud_candidate()
    if not (staging or production):
        raise ValueError("Cloud candidates require the approved synthetic-staging or production release gates")

    if staging:
        if not _strong_bridge_key() or os.getenv("TALKORA_QWEN_ADMISSION_ENABLED") != "true":
            raise ValueError("Synthetic cloud staging requires bridge authentication and bounded admission")
        if (os.getenv("TALKORA_CLOUD_STUDENT_TRAFFIC_ENABLED", "NO").upper() != "NO"
                or os.getenv("TALKORA_CLOUD_PILOT_ENABLED", "NO").upper() != "NO"
                or os.getenv("TALKORA_ENABLE_EXPERIMENTAL_CHAT", "false").lower() != "false"):
            raise ValueError("Synthetic canonical staging must disable student traffic, the separate pilot and experimental chat")
        if os.getenv("TALKORA_SERVICE_KEY", "").strip() == os.getenv("TALKORA_CLOUD_PILOT_KEY", "").strip():
            raise ValueError("Synthetic canonical staging requires a distinct bridge key")
    if production:
        if names[-1] != "ollama" or "dedicated" in names:
            raise ValueError("Production cloud inference requires the canonical local Ollama fallback")
        if not any(name in ENDPOINTS for name in names[:-1]):
            raise ValueError("Production cloud inference requires an approved cloud provider")
        # Ollama remains private and loopback-only as the deterministic outage fallback.
        local_ollama_url()

    for name in names:
        if name != "ollama":
            provider(name)
    return names

def provider(name):
    model = os.getenv(f"TALKORA_{name.upper()}_MODEL", "").strip()
    if not model or len(model) > 160 or "qwen" not in model.lower():
        raise ValueError("Explicit Qwen model required")
    if production_cloud_candidate():
        approved_models = {
            "mixlayer": "qwen/qwen3.5-4b-free",
            "bytez": "Qwen/Qwen3-4B-Instruct-2507",
        }
        if name not in approved_models or model != approved_models[name]:
            raise ValueError("Production requires the explicitly reviewed provider model identity")
    if name == "dedicated":
        url = os.getenv("TALKORA_DEDICATED_ENDPOINT", "")
        origin = urlsplit(url)
        if (origin.scheme != "https" or not origin.hostname or origin.username or origin.password
                or origin.query or origin.fragment or origin.path != "/v1/chat/completions"):
            raise ValueError("Dedicated HTTPS chat endpoint required")
        key_name = "TALKORA_DEDICATED_API_KEY"
    else:
        url, key_name = ENDPOINTS[name]
    if not os.getenv(key_name, "").strip():
        raise ValueError("Provider credential missing")
    return Provider(name, model, url, key_name)


def capabilities():
    names = provider_chain()
    rows = [{"provider": n, "model": provider(n).model if n != "ollama" else ollama_model()}
            for n in names]
    mode = ("approved-production-candidate" if production_cloud_candidate() and names != ("ollama",)
            else "synthetic-staging" if synthetic_cloud_candidate() and names != ("ollama",)
            else "local")
    return {
        "model": ollama_model(),
        "providerChain": rows,
        "primaryProvider": rows[0]["provider"],
        "primaryModel": rows[0]["model"],
        "requestedContext": OLLAMA_NUM_CTX,
        "remoteContextVerified": False,
        # This code reports the selected path; it never self-certifies student release.
        "cloudStudentReleaseCertified": False,
        "studentTrafficGateEnabled": production_cloud_candidate() and names != ("ollama",),
        "runtimeMode": mode,
        "coordination": "process-local",
        "cloudStreaming": False,
    }


def strict_object(raw):
    def unique(pairs):
        data = {}
        for key, value in pairs:
            if key in data:
                raise ValueError("Duplicate response key")
            data[key] = value
        return data
    def invalid_constant(_):
        raise ValueError("Invalid response constant")
    value = codec.loads(raw, object_pairs_hook=unique, parse_constant=invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("Invalid response object")
    return value


def cloud_payload(spec, source):
    options = source.get("options", {})
    limit = options.get("num_predict", 100)
    messages = source.get("messages")
    if (options.get("num_ctx") != OLLAMA_NUM_CTX
            or type(limit) is not int or not 1 <= limit <= MAX_OUTPUT
            or not isinstance(messages, list)
            or not messages
            or any(not isinstance(m, dict) or set(m) != {"role", "content"}
                   or m["role"] not in ("system", "user", "assistant")
                   or not isinstance(m["content"], str) for m in messages)):
        raise ValueError("Invalid inference envelope")
    # Conservative byte budget, never claim this proves remote context size.
    if len(codec.dumps(messages, ensure_ascii=False).encode()) + limit + 1024 > OLLAMA_NUM_CTX:
        raise ValueError("Inference context budget exceeded")
    result = {"model": spec.model, "messages": messages, "stream": False,
              "max_tokens": limit, "temperature": options.get("temperature", 0)}
    if spec.name == "mixlayer":
        result.update(store=False, reasoning_effort="none", response_format={"type": "json_object"})
    return result


# Single-process cooldown; existing qwen_slot bounds classroom admission.
# Distributed coordination is deliberately not implied by this circuit.
_circuits = {}


async def cloud_request(client, spec, source):
    payload = cloud_payload(spec, source)
    key = os.environ[spec.key_name].strip()
    headers = {"Authorization": key if spec.name == "bytez" else "Bearer " + key}
    started = monotonic()
    try:
        async with client.stream("POST", spec.url, headers=headers, json=payload, follow_redirects=False) as response:
            status = response.status_code
            if status != 200:
                raise ProviderUnavailable(
                    "upstream_status", status in (408, 429) or 500 <= status < 600,
                    upstream_status=status,
                    retry_after=retry_after_seconds(response.headers.get("retry-after"))
                    if status == 429 else None,
                )
            wire = bytearray()
            async for chunk in response.aiter_bytes():
                if len(wire) + len(chunk) > MAX_WIRE:
                    raise ValueError("Oversized inference envelope")
                wire.extend(chunk)
    except httpx.TransportError:
        raise ProviderUnavailable("transport_unavailable", True) from None
    data = strict_object(wire)
    choices = data.get("choices")
    if data.get("error") or data.get("model") != spec.model or not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Provider model or response mismatch")
    choice = choices[0]
    if not isinstance(choice, dict) or choice.get("finish_reason") != "stop":
        raise ValueError("Incomplete inference")
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("tool_calls") or message.get("refusal"):
        raise ValueError("Invalid inference message")
    raw = message.get("content")
    if not isinstance(raw, str) or len(raw.encode()) > 8192:
        raise ValueError("Invalid inference content")
    strict_object(raw)  # Route-specific schema validation still follows.
    usage = data.get("usage")
    if not isinstance(usage, dict):
        raise ValueError("Missing inference usage")
    tokens = [usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")]
    if (any(type(n) is not int or not 0 <= n <= OLLAMA_NUM_CTX for n in tokens)
            or tokens[0] + tokens[1] != tokens[2] or tokens[1] > payload["max_tokens"]):
        raise ValueError("Invalid token usage")
    LOG.info("Model inference provider=%s latencyMs=%d inputTokens=%d outputTokens=%d",
             spec.name, round((monotonic()-started)*1000), tokens[0], tokens[1])
    return httpx.Response(200, json={"message": {"content": raw}, "done": True},
                          headers={"X-Talkora-Provider": spec.name, "X-Talkora-Model": spec.model},
                          request=httpx.Request("POST", spec.url))


async def chat(client, address, *, json, cloud_allowed=False):
    """Return the existing Ollama response envelope, preserving local behavior."""
    names = provider_chain() if cloud_allowed else ("ollama",)
    if names == ("ollama",):
        return await client.post(address + "/api/chat", json=json)
    if json.get("stream"):
        raise ValueError("Cloud streaming is not supported")
    try:
        async with asyncio.timeout(DEADLINE):
            for name in names:
                if name == "ollama":
                    # Only after a retryable outage; never re-evaluate a valid verdict.
                    return await client.post(local_ollama_url() + "/api/chat", json=json)
                failures, reopens = _circuits.get(name, (0, 0))
                if monotonic() < reopens:
                    continue
                try:
                    async with asyncio.timeout(2.5):
                        result = await cloud_request(client, provider(name), json)
                    _circuits.pop(name, None)
                    return result
                except (ProviderUnavailable, TimeoutError) as exc:
                    status = exc.upstream_status if isinstance(exc, ProviderUnavailable) else None
                    retry_after = exc.retry_after if isinstance(exc, ProviderUnavailable) else None
                    retryable = not isinstance(exc, ProviderUnavailable) or exc.retryable
                    LOG.warning("Model inference unavailable provider=%s upstreamStatus=%s retryable=%s retryAfterSeconds=%s",
                                name, status, retryable, retry_after)
                    if not retryable:
                        # Do not silently mask an invalid credential, model or billing contract.
                        raise
                    failures += 1
                    cooldown = 30 if failures >= 3 else 0
                    if status == 429:
                        # A rate-limited provider must not be hammered by subsequent
                        # classroom turns. Fail over within the existing deadline.
                        cooldown = max(cooldown, retry_after or min(2 ** min(failures, 5), 30))
                    _circuits[name] = (failures, monotonic() + cooldown if cooldown else 0)
    except TimeoutError:
        raise ProviderUnavailable("Inference deadline exceeded") from None
    raise ProviderUnavailable("No provider available")


def cloud_selected():
    return provider_chain() != ("ollama",)


@asynccontextmanager
async def stream_chat(client, address, *, json, cloud_allowed=False):
    if cloud_allowed and cloud_selected():
        yield await chat(client, address, json=json, cloud_allowed=True)
    else:
        async with client.stream("POST", address + "/api/chat", json=json) as response:
            yield response
