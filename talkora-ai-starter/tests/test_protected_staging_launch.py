import asyncio
import os
import unittest
from unittest.mock import patch

from server import launch, model_provider

ENV = {
    "TALKORA_ENV": "staging",
    "TALKORA_CLOUD_RUNTIME_STAGE": "synthetic",
    "TALKORA_PRODUCTION_VOICE_GUARD": "false",
    "TALKORA_CLOUD_STUDENT_TRAFFIC_ENABLED": "NO",
    "TALKORA_CLOUD_PILOT_ENABLED": "NO",
    "TALKORA_ENABLE_EXPERIMENTAL_CHAT": "false",
    "TALKORA_SERVICE_KEY": "staging-bridge-" * 3,
    "TALKORA_QWEN_ADMISSION_ENABLED": "true",
    "TALKORA_MODEL_PROVIDER_CHAIN": "mixlayer,bytez",
    "TALKORA_MIXLAYER_MODEL": "Qwen/test-mixlayer",
    "TALKORA_BYTEZ_MODEL": "Qwen/test-bytez",
    "MIXLAYER_API_KEY": "synthetic-only",
    "BYTEZ_API_KEY": "synthetic-only",
}

class ProtectedStagingLaunchTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, ENV, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_protected_staging_can_bind_without_local_inference(self):
        with patch("server.launch.uvicorn.run") as run:
            self.assertEqual(launch.main(["--host", "0.0.0.0", "--port", "8002"]), 0)
            run.assert_called_once_with("server.main:app", host="0.0.0.0",
                                        port=8002, workers=1, access_log=False)
        self.assertFalse(model_provider.capabilities()["studentTrafficGateEnabled"])

    def test_staging_rejects_unsafe_flags_or_shared_key(self):
        for key, value in (("TALKORA_CLOUD_STUDENT_TRAFFIC_ENABLED", "YES"),
                           ("TALKORA_CLOUD_PILOT_ENABLED", "YES"),
                           ("TALKORA_ENABLE_EXPERIMENTAL_CHAT", "true"),
                           ("TALKORA_CLOUD_PILOT_KEY", ENV["TALKORA_SERVICE_KEY"]),
                           ("TALKORA_SERVICE_KEY", "short"),
                           ("TALKORA_QWEN_ADMISSION_ENABLED", "false")):
            with self.subTest(key=key), patch.dict(os.environ, {key: value}):
                with self.assertRaises((ValueError, RuntimeError)):
                    asyncio.run(launch._check_config())

    def test_nonproduction_local_bind_still_rejected(self):
        with patch.dict(os.environ, {"TALKORA_ENV": "development",
                                    "TALKORA_MODEL_PROVIDER_CHAIN": "ollama"}):
            with self.assertRaises(SystemExit):
                launch.main(["--host", "0.0.0.0"])

if __name__ == "__main__":
    unittest.main()
