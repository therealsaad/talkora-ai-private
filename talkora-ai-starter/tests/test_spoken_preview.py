import unittest
from fastapi import HTTPException
from pydantic import ValidationError
from server.spoken_preview import SpokenPreviewRequest, preview_context, PROMPTS, PreviewUnit, build_preview_index, validate_preview_identity, PREVIEW_INDEX, resolve_preview_session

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

    def test_cross_unit_release_and_context_are_rejected(self):
        hello="spoken-v2-g01-l01"
        colours="spoken-v2-g01-l02"
        good=SpokenPreviewRequest(sessionId=hello+"-s01",locale="en",signal="english_attempt",audience="published",release=hello+"-r1")
        validate_preview_identity(good,1,hello)
        with self.assertRaises(HTTPException):
            validate_preview_identity(good,1,colours)
        with self.assertRaises(HTTPException):
            validate_preview_identity(good,2,hello)
        for audience,release in [("published",None),("published",colours+"-r1"),("staff",hello+"-r1")]:
            with self.assertRaises(HTTPException):
                resolve_preview_session(SpokenPreviewRequest(sessionId=hello+"-s01",locale="en",signal="english_attempt",audience=audience,release=release))

    def test_second_unit_fixture_never_enables_draft_runtime(self):
        level="spoken-v2-g01-l02"
        session=level+"-s01"
        prompt={"question":"Name a colour.","words":["red","blue"],"model":"It is red.","hints":{"hi":"रंग बोलो।","mr":"रंग सांगा."}}
        unit=PreviewUnit(level,level+"-r1",{session:prompt})
        index=build_preview_index((PreviewUnit("spoken-v2-g01-l01","spoken-v2-g01-l01-r1",PROMPTS),unit))
        req=SpokenPreviewRequest(sessionId=session,locale="hi",signal="needs_support",audience="published",release=level+"-r1")
        validate_preview_identity(req,1,level,index)
        self.assertEqual(preview_context(req,index).question,"Name a colour.")
        self.assertNotIn(session,PREVIEW_INDEX)
        with self.assertRaises(HTTPException):
            preview_context(req)
        with self.assertRaises(ValueError):
            build_preview_index((unit,unit))
        with self.assertRaises(ValueError):
            build_preview_index((PreviewUnit(level,level+"-r1",{"spoken-v2-g01-l01-s01":prompt}),))
        with self.assertRaises(ValueError):
            build_preview_index((PreviewUnit(level,level+"-r1",{session:{**prompt,"independent":True}}),))
