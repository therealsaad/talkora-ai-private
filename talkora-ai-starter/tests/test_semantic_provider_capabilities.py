import os
import unittest
from unittest.mock import patch

from server import model_provider
from server.universal_semantic_answer import semantic_capabilities


BASE = {
    "TALKORA_ENV": "production",
    "TALKORA_PRODUCTION_VOICE_GUARD": "true",
    "TALKORA_QWEN_ADMISSION_ENABLED": "true",
    "TALKORA_QWEN_MAX_ACTIVE": "1",
    "TALKORA_QWEN_MAX_QUEUED": "4",
    "TALKORA_QWEN_QUEUE_WAIT_MS": "250",
    "TALKORA_SERVICE_KEY": "production-test-bridge-key-" * 2,
    "TALKORA_MODEL_PROVIDER_CHAIN": "mixlayer,bytez,ollama",
    "TALKORA_MIXLAYER_MODEL": "qwen/qwen3.5-4b-free",
    "TALKORA_BYTEZ_MODEL": "Qwen/Qwen3-4B-Instruct-2507",
    "MIXLAYER_API_KEY": "synthetic-mixlayer",
    "BYTEZ_API_KEY": "synthetic-bytez",
    "TALKORA_CLOUD_STUDENT_TRAFFIC_ENABLED": "YES",
    "TALKORA_CLOUD_PROVIDER_TERMS_APPROVED": "YES",
    "TALKORA_CLOUD_CHILD_DATA_APPROVED": "YES",
    "TALKORA_CLOUD_CAPACITY_APPROVED": "YES",
    "TALKORA_CLOUD_CLASSROOM_ACCEPTANCE_APPROVED": "YES",
    "TALKORA_CLOUD_SCHOOL_RELEASE_APPROVED": "YES",
}


class SemanticProviderCapabilitiesTests(unittest.TestCase):
    def test_semantic_capabilities_keep_canonical_fallback_and_report_provider_chain(self):
        with patch.dict(os.environ, BASE, clear=True):
            value = semantic_capabilities()
        self.assertEqual(value["model"], "qwen3:4b-instruct")
        self.assertEqual(value["primaryProvider"], "mixlayer")
        self.assertEqual(value["primaryModel"], "qwen/qwen3.5-4b-free")
        self.assertEqual(
            [item["provider"] for item in value["providerChain"]],
            ["mixlayer", "bytez", "ollama"],
        )
        self.assertTrue(value["studentTrafficGateEnabled"])
        self.assertEqual(value["runtimeMode"], "approved-production-candidate")
        self.assertFalse(value["remoteContextVerified"])
        self.assertFalse(value["inferenceVerified"])
        self.assertFalse(value["studentReleaseCertified"])

    def test_semantic_capabilities_report_local_only_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            value = semantic_capabilities()
        self.assertEqual(value["model"], "qwen3:4b-instruct")
        self.assertEqual(value["providerChain"], [{"provider": "ollama", "model": "qwen3:4b-instruct"}])
        self.assertFalse(value["studentTrafficGateEnabled"])
        self.assertEqual(value["runtimeMode"], "local")
        self.assertFalse(value["studentReleaseCertified"])


if __name__ == "__main__":
    unittest.main()
