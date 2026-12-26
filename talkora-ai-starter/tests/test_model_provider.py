import asyncio
import json
import os
import unittest
from unittest.mock import patch

import httpx
from server import model_provider as mp
from server.brain_readiness import BrainReadiness, validate_guard


ENV = {"TALKORA_ENV": "staging", "TALKORA_CLOUD_RUNTIME_STAGE": "synthetic",
       "TALKORA_SERVICE_KEY": "synthetic-test-key-" * 3,
       "TALKORA_QWEN_ADMISSION_ENABLED": "true",
       "TALKORA_MODEL_PROVIDER_CHAIN": "mixlayer,bytez",
       "TALKORA_MIXLAYER_MODEL": "Qwen/test-mixlayer",
       "TALKORA_BYTEZ_MODEL": "Qwen/test-bytez",
       "MIXLAYER_API_KEY": "synthetic-mixlayer", "BYTEZ_API_KEY": "synthetic-bytez"}
PAYLOAD = {"model": "qwen3:4b-instruct", "stream": False,
           "options": {"num_ctx": 16384, "num_predict": 24},
           "messages": [{"role": "user", "content": "A synthetic red ball"}]}


def result(request, model, raw='{"verdict":"match"}'):
    return httpx.Response(200, request=request, json={"model": model,
        "choices": [{"finish_reason": "stop", "message": {"content": raw}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}})


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        mp._circuits.clear()
        self.env = patch.dict(os.environ, ENV, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    async def run_request(self, handler, allowed=True, payload=PAYLOAD):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await mp.chat(client, "http://127.0.0.1:11434",
                                 json=payload, cloud_allowed=allowed)

    async def test_default_local_and_kg(self):
        for allowed in (True, False):
            with patch.dict(os.environ, {"TALKORA_MODEL_PROVIDER_CHAIN": "ollama" if allowed else "mixlayer,bytez"}):
                def handler(req):
                    self.assertEqual(str(req.url), "http://127.0.0.1:11434/api/chat")
                    self.assertEqual(json.loads(req.content), PAYLOAD)
                    return httpx.Response(200, json={"message": {"content": "{}"}})
                self.assertEqual((await self.run_request(handler, allowed)).status_code, 200)

    async def test_production_rejected_and_candidate_not_ready(self):
        with patch.dict(os.environ, {"TALKORA_ENV": "production"}):
            with self.assertRaises(ValueError):
                validate_guard()
        self.assertFalse(await BrainReadiness().check())
        self.assertFalse(mp.capabilities()["cloudStudentReleaseCertified"])

    async def test_failover_and_auth(self):
        seen = []
        def handler(req):
            seen.append(req.url.host)
            if len(seen) == 1:
                self.assertEqual(req.headers["authorization"], "Bearer synthetic-mixlayer")
                self.assertFalse(json.loads(req.content)["store"])
                return httpx.Response(429)
            self.assertEqual(req.headers["authorization"], "synthetic-bytez")
            return result(req, "Qwen/test-bytez")
        r = await self.run_request(handler)
        self.assertEqual(json.loads(r.json()["message"]["content"])["verdict"], "match")
        self.assertEqual(seen, ["mixlayer.ai", "api.bytez.com"])

    async def test_no_failover_on_wrong_identity_or_invalid_json(self):
        for model, raw in (("wrong", "{}"), ("Qwen/test-mixlayer", '{"verdict":"match","verdict":"retry"}')):
            seen = []
            def handler(req):
                seen.append(req.url.host)
                return result(req, model, raw)
            with self.assertRaises(ValueError):
                await self.run_request(handler)
            self.assertEqual(seen, ["mixlayer.ai"])

    async def test_valid_retry_never_rerouted(self):
        seen = []
        def handler(req):
            seen.append(req.url.host)
            return result(req, "Qwen/test-mixlayer", '{"verdict":"retry"}')
        r = await self.run_request(handler)
        self.assertEqual(json.loads(r.json()["message"]["content"])["verdict"], "retry")
        self.assertEqual(len(seen), 1)

    async def test_circuit_and_cancellation(self):
        seen = []
        def handler(req):
            seen.append(req.url.host)
            if req.url.host == "mixlayer.ai":
                return httpx.Response(503)
            return result(req, "Qwen/test-bytez")
        for _ in range(4):
            await self.run_request(handler)
        self.assertEqual(seen.count("mixlayer.ai"), 3)
        async def pending(req):
            await asyncio.sleep(60)
        task = asyncio.create_task(self.run_request(pending))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_real_teaching_engine_semantic_route(self):
        from server.main import app
        from server.universal_semantic_answer import RUBRICS
        row = next(r for r in RUBRICS.values() if r["stepId"] == "spoken-v2-g01-l02-s04-t03")
        packet = {"version": "semantic-answer-v2", "phrase": "this is red",
                  **{k: row[k] for k in ("lessonId", "revision", "stepId")}}
        seen = []
        def handler(req):
            seen.append(req.url.host)
            return result(req, "Qwen/test-mixlayer")
        actual_client = httpx.AsyncClient
        with patch.dict(os.environ, {"TALKORA_UNIVERSAL_SEMANTIC_ENABLED": "true",
                       "TALKORA_SEMANTIC_EVALUATION_ENABLED": "true", "TALKORA_GUIDED_QWEN_ENABLED": "true"}):
            async with actual_client(transport=httpx.ASGITransport(app=app), base_url="http://test") as bridge:
                with patch("server.universal_semantic_answer.httpx.AsyncClient",
                           side_effect=lambda **kw: actual_client(transport=httpx.MockTransport(handler), **kw)):
                    url = "/v2/brain/semantic-answer-v2"
                    self.assertEqual((await bridge.post(url, json=packet)).status_code, 401)
                    response = await bridge.post(url, json=packet, headers={"X-Talkora-Service-Key": ENV["TALKORA_SERVICE_KEY"]})
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()["verdict"], "match")
                    self.assertEqual(seen, ["mixlayer.ai"])
                    response = await bridge.get("/v1/brain/provider-capabilities", headers={"X-Talkora-Service-Key": ENV["TALKORA_SERVICE_KEY"]})
                    self.assertFalse(response.json()["cloudStudentReleaseCertified"])

    async def test_context_and_dedicated(self):
        spec = mp.provider("mixlayer")
        with self.assertRaises(ValueError):
            mp.cloud_payload(spec, {**PAYLOAD, "messages": [{"role": "user", "content": "x" * 17000}]})
        with patch.dict(os.environ, {"TALKORA_MODEL_PROVIDER_CHAIN": "dedicated",
                         "TALKORA_DEDICATED_MODEL": "Qwen/test", "TALKORA_DEDICATED_API_KEY": "test",
                         "TALKORA_DEDICATED_ENDPOINT": "https://example.invalid/v1/chat/completions"}):
            r = await self.run_request(lambda req: result(req, "Qwen/test"))
            self.assertEqual(r.status_code, 200)


if __name__ == "__main__":
    unittest.main()
