import unittest
from fastapi import HTTPException
from pydantic import ValidationError
from server.spoken_preview import SpokenPreviewRequest, preview_context, PROMPTS

class SpokenPreviewTests(unittest.TestCase):
    def test_only_support(self):
        self.assertEqual(len(PROMPTS), 12)
        req=SpokenPreviewRequest(sessionId="spoken-v2-g01-l01-s01",locale="mr",signal="needs_support")
        ctx=preview_context(req)
        self.assertEqual(ctx.grade,1)
        self.assertEqual(ctx.strategy,"RETEACH")
        with self.assertRaises(HTTPException):
            preview_context(SpokenPreviewRequest(sessionId="spoken-v2-g01-l01-s16",locale="en",signal="english_attempt"))
        with self.assertRaises(ValidationError):
            SpokenPreviewRequest(sessionId="spoken-v2-g01-l01-s01",locale="en",signal="english_attempt",transcript="private")

    def test_published_scope(self):
        req=SpokenPreviewRequest(sessionId="spoken-v2-g01-l01-s01",locale="en",signal="english_attempt",audience="published",release="spoken-v2-g01-l01-r1")
        self.assertEqual(preview_context(req).grade,1)
        self.assertEqual(req.release,"spoken-v2-g01-l01-r1")
