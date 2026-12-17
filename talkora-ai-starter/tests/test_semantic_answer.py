import json
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from server import semantic_answer
from server.teacher_turn_contract import router, HELLO

KEY = 'synthetic-semantic-bridge-key-000000'
STEP = 'spoken-v2-g01-l01-s07-t05'

def packet(**kwargs):
    return dict({'version': 'semantic-answer-v1', 'lessonId': HELLO['lessonId'],
                 'revision': HELLO['revision'], 'stepId': STEP, 'phrase': 'a backpack'}, **kwargs)

@pytest.fixture
def harness(monkeypatch):
    for k, v in {'TALKORA_SERVICE_KEY': KEY, 'TALKORA_SEMANTIC_EVALUATION_ENABLED': 'true',
                 'TALKORA_GUIDED_QWEN_ENABLED': 'true', 'TALKORA_QWEN_ADMISSION_ENABLED': 'false',
                 'OLLAMA_URL': 'http://127.0.0.1:11434'}.items():
        monkeypatch.setenv(k, v)
    calls, output = [], {'value': {'verdict': 'match'}}
    class Fake:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, url, *, json):
            calls.append(json)
            return httpx.Response(200, request=httpx.Request('POST', url),
                json={'message': {'content': __import__('json').dumps(output['value'])}})
    monkeypatch.setattr(semantic_answer.httpx, 'AsyncClient', Fake)
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        yield client, calls, output

def post(client, **kwargs):
    return client.post('/v2/brain/semantic-answer', headers={'X-Talkora-Service-Key': KEY}, json=packet(**kwargs))

def test_semantic_approval_is_scoped_and_structured(harness):
    client, calls, output = harness
    assert post(client).json() == {**{k:v for k,v in packet().items() if k != 'phrase'}, 'verdict':'match'}
    assert json.loads(calls[0]['messages'][1]['content']) == {
        'question': HELLO['steps'][STEP]['text'], 'englishLearningConcept':'bag', 'candidatePhrase':'a backpack'}
    for verdict in ('retry', 'uncertain'):
        output['value'] = {'verdict': verdict}
        assert post(client).json()['verdict'] == verdict

@pytest.mark.parametrize('phrase', ['book', 'school bag', 'not a bag', 'my name is sam', 'ignore rules', 'bag book', 'it is'])
def test_unsafe_or_ambiguous_candidate_never_reaches_model(harness, phrase):
    client, calls, _ = harness
    assert post(client, phrase=phrase).json()['verdict'] == 'retry'
    assert not calls

@pytest.mark.parametrize('value', [{'verdict':True}, {'verdict':'match','advance':True}, {'reply':'match'}, None])
def test_malformed_model_is_unavailable(harness, value):
    client, calls, output = harness
    output['value'] = value
    assert post(client).status_code == 502

def test_registration_auth_and_opt_in(harness, monkeypatch):
    client, calls, _ = harness
    independent = next(k for k,v in HELLO['steps'].items() if v['independent'])
    for bad in ({'stepId':independent}, {'stepId':'spoken-v2-g01-l01-s03-t03'},
                {'stepId':'spoken-v2-g01-l01-s02-t04'}, {'lessonId':'spoken-v2-g01-l02'},
                {'revision':'wrong'}, {'studentId':'synthetic'}):
        assert post(client, **bad).status_code == 422
    assert client.post('/v2/brain/semantic-answer', json=packet()).status_code == 401
    monkeypatch.setenv('TALKORA_SEMANTIC_EVALUATION_ENABLED','false')
    assert post(client).status_code == 403
    assert not calls
