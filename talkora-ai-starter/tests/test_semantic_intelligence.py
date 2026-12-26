"""Offline acceptance for actual registered semantic brain route, not provider quality."""
import json
import os
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from server.main import app
from server import universal_semantic_answer as semantic


FLAGS = {
    'TALKORA_ENV': 'test', 'TALKORA_QWEN_STARTUP_WARMUP': 'false',
    'TALKORA_SERVICE_KEY': 'synthetic-semantic-intelligence-bridge-key',
    'TALKORA_GUIDED_QWEN_ENABLED': 'true', 'TALKORA_UNIVERSAL_SEMANTIC_ENABLED': 'true',
    'TALKORA_SEMANTIC_EVALUATION_ENABLED': 'true', 'TALKORA_GRADE4_SEMANTIC_ENABLED': 'true',
    'TALKORA_HELLO_LESSON_WIDE_ENABLED': 'true', 'TALKORA_COLOURS_LESSON_WIDE_ENABLED': 'true',
    'TALKORA_SEMANTIC_RECALL_ENABLED': 'true', 'TALKORA_SEMANTIC_INTELLIGENCE_V2_ENABLED': 'true',
}
HEADERS = {'X-Talkora-Service-Key': FLAGS['TALKORA_SERVICE_KEY']}

def packet(row, phrase):
    return {'version': 'semantic-answer-v2', **{k: row[k] for k in ('lessonId', 'revision', 'stepId')}, 'phrase': phrase}


class SemanticIntelligenceTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, FLAGS, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_shared_expression_policy_scope_and_privacy(self):
        for scope, row in semantic.INTELLIGENCE_ROWS.items():
            with self.subTest(step=scope[2]):
                rubric = semantic.RUBRICS[scope]
                good = semantic.UniversalSemanticRequest(**packet(row, row['positive']))
                bad = semantic.UniversalSemanticRequest(**packet(row, row['negative']))
                self.assertTrue(semantic.intelligence_candidate(rubric, good.phrase))
                self.assertIs(semantic.resolve_rubric(good), rubric)
                self.assertFalse(semantic.intelligence_candidate(rubric, bad.phrase))
                with self.assertRaises(ValueError):
                    semantic.resolve_rubric(bad)
                context = json.loads(semantic.evaluation_messages(rubric, good)[1]['content'])
                self.assertEqual(context['candidatePhrase'], good.phrase)
                with patch.dict(os.environ, {'TALKORA_SEMANTIC_INTELLIGENCE_V2_ENABLED':'false'}):
                    self.assertFalse(semantic.intelligence_candidate(rubric, good.phrase))

    def test_grade4_rubrics_and_recall_gates(self):
        rows = semantic.REGISTRY_ROWS['likes']
        self.assertEqual(len(rows), 12)
        for row in rows:
            with self.subTest(step=row['stepId']):
                req = semantic.UniversalSemanticRequest(**packet(row,row['matches'][0]))
                self.assertEqual(semantic.resolve_rubric(req), row)
                self.assertIn('TALKORA_GRADE4_SEMANTIC_ENABLED', semantic.lesson_wide_flags(req))
                self.assertEqual('TALKORA_SEMANTIC_RECALL_ENABLED' in semantic.lesson_wide_flags(req), row['independent'])
                context = json.loads(semantic.evaluation_messages(row, req)[1]['content'])
                self.assertEqual(context['independent'], row['independent'])
        caps = semantic.semantic_capabilities()
        self.assertEqual(caps['registries']['likes']['count'],12)
        self.assertEqual(caps['registries']['intelligence']['count'],14)
        self.assertFalse(caps['studentReleaseCertified'])

    def test_actual_endpoint_authority_and_partial_cap(self):
        row = semantic.REGISTRY_ROWS['likes'][8]
        url = '/v2/brain/semantic-answer-v2'
        with TestClient(app) as client, patch.object(semantic,'_request_model_verdict',new_callable=AsyncMock) as infer:
            # An independent opinion can use an unfamiliar reviewed composition.
            req = packet(row, 'i really like badminton because it is exciting')
            self.assertEqual(client.post(url,json=req).status_code,401)
            with patch.dict(os.environ,{'TALKORA_GRADE4_SEMANTIC_ENABLED':'false'}):
                self.assertEqual(client.post(url,json=req,headers=HEADERS).status_code,403)
            with patch.dict(os.environ,{'TALKORA_SEMANTIC_RECALL_ENABLED':'false'}):
                self.assertEqual(client.post(url,json=req,headers=HEADERS).status_code,403)
            infer.assert_not_awaited()
            infer.return_value='retry'
            self.assertEqual(client.post(url,json=req,headers=HEADERS).json()['verdict'],'retry')
            infer.return_value='match'
            self.assertEqual(client.post(url,json=req,headers=HEADERS).json()['verdict'],'match')
            partial=packet(row,row['partials'][0])
            self.assertEqual(client.post(url,json=partial,headers=HEADERS).json()['verdict'],'partial')
            n=infer.await_count
            self.assertEqual(client.post(url,json=packet(row,'my name is alex'),headers=HEADERS).status_code,422)
            self.assertEqual(infer.await_count,n)
            with patch.dict(os.environ,{'TALKORA_SEMANTIC_INTELLIGENCE_V2_ENABLED':'false'}):
                self.assertEqual(client.post(url,json=req,headers=HEADERS).status_code,422)
                self.assertEqual(client.post(url,json=partial,headers=HEADERS).json()['verdict'],'partial')
            self.assertEqual(infer.await_count,n)

if __name__=='__main__':
    unittest.main()
