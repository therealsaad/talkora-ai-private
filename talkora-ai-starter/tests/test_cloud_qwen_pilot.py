import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from server.cloud_pilot_app import app, CASES
from server.cloud_qwen import PROVIDERS, run_case, _request, CloudFailure

KEYS = {"MIXLAYER_API_KEY": "test-mix", "BYTEZ_API_KEY": "test-bytez"}
CASE = "bag-short"

def completion(provider, verdict="match", **overrides):
    body = {"model": PROVIDERS[provider].model,
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"verdict": verdict})}}]}
    body.update(overrides)
    return httpx.Response(200, json=body)

class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def check(self, provider, handler):
        with patch.dict(os.environ, KEYS):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                return await run_case(CASE, provider, CASES, client)

    async def test_mixlayer_contract(self):
        def handler(req):
            self.assertEqual(str(req.url), PROVIDERS["mixlayer"].url)
            self.assertEqual(req.headers["authorization"], "Bearer test-mix")
            body = json.loads(req.content)
            self.assertEqual(body["model"], PROVIDERS["mixlayer"].model)
            self.assertEqual(body["reasoning_effort"], "none")
            self.assertFalse(body["store"])
            self.assertFalse(body["stream"])
            return completion("mixlayer")
        result = await self.check("mixlayer", handler)
        self.assertTrue(result["passed"])
        self.assertFalse(result["studentReleaseCertified"])

    async def test_bytez_contract(self):
        def handler(req):
            self.assertEqual(str(req.url), PROVIDERS["bytez"].url)
            self.assertEqual(req.headers["authorization"], "test-bytez")
            self.assertEqual(json.loads(req.content)["model"], PROVIDERS["bytez"].model)
            return completion("bytez")
        self.assertTrue((await self.check("bytez", handler))["passed"])

    async def test_rate_limit_fallback_and_provenance(self):
        def handler(req):
            return httpx.Response(429) if "mixlayer" in req.url.host else completion("bytez")
        result = await self.check("auto", handler)
        self.assertTrue(result["passed"])
        self.assertEqual(result["provider"], "bytez")
        self.assertEqual(result["attempts"], [{"provider": "mixlayer", "reason": "upstream_429"}])

    async def test_wrong_answer_not_retried(self):
        seen = []
        def handler(req):
            seen.append(req.url.host)
            return completion("mixlayer", "retry")
        self.assertFalse((await self.check("auto", handler))["passed"])
        self.assertEqual(len(seen), 1)

    async def test_bad_identity_truncation_and_invalid_json_fail_closed(self):
        for override in ({"model": "other"},
                         {"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]},
                         {"choices": [{"finish_reason": "stop", "message": {"content": "not json"}}]},
                         {"usage": {"total_tokens": 16385}}):
            result = await self.check("mixlayer", lambda _: completion("mixlayer", **override))
            self.assertFalse(result["passed"])
            self.assertIsNone(result["verdict"])

    async def test_auth_failure_never_falls_back(self):
        seen = []
        def handler(req):
            seen.append(req.url.host)
            return httpx.Response(401, text="secret diagnostic")
        result = await self.check("auto", handler)
        self.assertEqual(len(seen), 1)
        self.assertNotIn("secret diagnostic", str(result))

    def test_context_limit(self):
        with patch.dict(os.environ, KEYS), self.assertRaises(CloudFailure):
            _request("bytez", [{"role": "user", "content": "x" * 17000}])

class BoundaryTests(unittest.TestCase):
    def test_only_fixed_cases_and_no_student_route(self):
        with patch.dict(os.environ, {"TALKORA_CLOUD_PILOT_ENABLED": "YES", "TALKORA_CLOUD_PILOT_KEY": "x"*32}):
            with TestClient(app) as client:
                auth = {"x-talkora-cloud-pilot-key": "x"*32}
                self.assertEqual(client.get("/v1/cloud-pilot/cases").status_code, 401)
                response = client.get("/v1/cloud-pilot/cases", headers=auth).json()
                self.assertEqual(len(response["caseIds"]), 9)
                self.assertFalse(response["activeContextVerified"])
                self.assertEqual(client.post("/v1/cloud-pilot/mixlayer/unknown", headers=auth).status_code, 400)
                self.assertEqual(client.post("/v1/cloud-pilot/mixlayer/bag-short", headers=auth, json={"phrase": "private"}).status_code, 400)
                self.assertEqual(client.post("/v2/brain/semantic-answer-v2", headers=auth).status_code, 404)
                self.assertEqual(client.get("/v1/brain/ready", headers=auth).status_code, 404)

    def test_disabled(self):
        with patch.dict(os.environ, {"TALKORA_CLOUD_PILOT_ENABLED": "NO"}):
            with TestClient(app) as client:
                self.assertEqual(client.get("/v1/cloud-pilot/cases").status_code, 503)

if __name__ == "__main__":
    unittest.main()
