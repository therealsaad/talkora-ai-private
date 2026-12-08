"""Operator-only local readiness and optional actual generation checks.

No student data, secrets, downloads, Azure calls, or S3 writes. Readiness is
not educational acceptance; timing measures these specific local requests.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
import wave

import httpx

from .runtime_config import local_ollama_url, ollama_model, OLLAMA_NUM_CTX, OLLAMA_KEEP_ALIVE

PRIYA = "http://127.0.0.1:8001"
BRAIN = "http://127.0.0.1:8002"
VOICE = "talkora-priya-v7-female-teacher"


def check_runtime(client: httpx.Client, *, generate: bool = False) -> dict:
    result = {"checks": {}, "generationRequested": generate}
    checks = result["checks"]

    def check(name, action):
        start = time.monotonic()
        try:
            detail = action()
            checks[name] = {"ok": True, **detail}
        except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError, EOFError, wave.Error):
            # Never include upstream response bodies or local credentials.
            checks[name] = {"ok": False}
        checks[name]["elapsedMs"] = round((time.monotonic() - start) * 1000, 1)

    def get_json(url):
        response = client.get(url, follow_redirects=False)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Invalid service response")
        return data

    def models():
        expected = sorted({ollama_model(), ollama_model(grounded=True)})
        available = {item.get("name") or item.get("model") for item in
                     get_json(local_ollama_url() + "/api/tags")["models"] if isinstance(item, dict)}
        if not all(model and model in available for model in expected):
            raise ValueError("Missing configured model")
        return {"models": expected}

    def brain():
        data = get_json(BRAIN + "/health")
        if data.get("status") != "ok" or data.get("model") != ollama_model():
            raise ValueError("Wrong canonical model or brain unavailable")
        return {"model": data["model"]}

    def priya():
        data = get_json(PRIYA + "/health")
        if (data.get("ttsVoiceId") != VOICE or data.get("ttsProvider") != "priya"
                or data.get("ttsModelAvailable") is not True or data.get("ttsReady") is not True):
            raise ValueError("Priya v7 not ready")
        return {"voiceId": VOICE, "loaded": data.get("ttsModelLoaded") is True}

    check("ollamaModels", models)
    check("brainLiveness", brain)
    check("priyaReadiness", priya)
    if generate:
        def model_inference(model):
            response = client.post(local_ollama_url() + "/api/chat", json={
                "model": model, "stream": False, "think": False, "format": "json", "keep_alive": OLLAMA_KEEP_ALIVE,
                "messages": [{"role": "system", "content": "Return JSON with exactly one string key message."},
                             {"role": "user", "content": "Explain the meaning of glad in one short English sentence."}],
                "options": {"num_predict": 80, "temperature": 0, "num_ctx": OLLAMA_NUM_CTX},
            }, timeout=60, follow_redirects=False)
            response.raise_for_status()
            data = response.json()
            output = json.loads(data["message"]["content"])
            if (not isinstance(output, dict) or set(output) != {"message"}
                    or not isinstance(output["message"], str) or not output["message"].strip()):
                raise ValueError("Invalid model output")
            return {"model": model, "outputCharacters": len(output["message"]),
                    "modelReportedMs": round(data["total_duration"] / 1e6, 1)
                    if isinstance(data.get("total_duration"), (int, float)) else None}

        if checks["ollamaModels"]["ok"]:
            for model in sorted({ollama_model(), ollama_model(grounded=True)}):
                check("generate:" + model, lambda model=model: model_inference(model))

        def generate_priya():
            headers = {}
            key = os.getenv("AI_SERVICE_API_KEY", "").strip()
            if key:
                headers["X-Service-API-Key"] = key
            # Original generic curriculum line. It may enter the existing local
            # Priya cache, never the shared S3 bucket or a student record.
            response = client.post(PRIYA + "/v1/tts", headers=headers, json={
                "text": "A happy feeling is called being glad.",
                "voice": VOICE, "language": "en-IN",
            }, timeout=180, follow_redirects=False)
            response.raise_for_status()
            if response.headers.get("x-talkora-voice-id") != VOICE or len(response.content) > 12 * 1024 * 1024:
                raise ValueError("Wrong voice or oversized WAV")
            with wave.open(io.BytesIO(response.content), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
                if not 0.35 <= duration <= 60 or not audio.readframes(audio.getnframes()):
                    raise ValueError("Invalid WAV")
            return {"voiceId": VOICE, "durationSeconds": round(duration, 3),
                    "source": response.headers.get("x-talkora-tts-source", "unknown")}

        if checks["priyaReadiness"]["ok"]:
            check("generatePriya", generate_priya)

    result["ok"] = all(item["ok"] for item in checks.values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true",
                        help="Actually run local Qwen inference and Priya WAV synthesis (may use local cache)")
    args = parser.parse_args()
    with httpx.Client(timeout=5, trust_env=False) as client:
        result = check_runtime(client, generate=args.generate)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
