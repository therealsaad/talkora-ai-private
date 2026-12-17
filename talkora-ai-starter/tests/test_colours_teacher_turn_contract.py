"""Use the real v2 HTTP route and shared inference boundary with an offline Ollama double."""
import json as jsonlib
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from server import guided_coach
from server.teacher_turn_contract import COLOURS, RESTRICTED_PROMPT, router

NORMAL = 'spoken-v2-g01-l02-s01-t03'
RECALL = 'spoken-v2-g01-l02-s12-t02'
KEY = 'synthetic-test-only-bridge-key-000000'
OBSERVATIONS = ('The learner completed the speaking task.', 'The learner made a speaking attempt.')
CHOICES = {
    'en': ('Well done!', 'Keep trying!'),
    'hi': ('शाबाश!', 'कोशिश करते रहो।'),
    'mr': ('शाब्बास!', 'प्रयत्न करत राहा.'),
}


def packet(**overrides):
    return dict({
        'version': 'teacher-turn-v2',
        'lessonId': COLOURS['lessonId'],
        'revision': COLOURS['revision'],
        'stepId': NORMAL,
        'locale': 'en',
        'intent': 'encouragement',
        'utterance': OBSERVATIONS[1],
    }, **overrides)


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setenv('TALKORA_SERVICE_KEY', KEY)
    monkeypatch.setenv('TALKORA_GUIDED_CONVERSATION_ENABLED', 'true')
    monkeypatch.setenv('TALKORA_GUIDED_QWEN_ENABLED', 'true')
    monkeypatch.setenv('TALKORA_QWEN_ADMISSION_ENABLED', 'false')
    monkeypatch.setenv('OLLAMA_URL', 'http://127.0.0.1:11434')
    calls = []
    override = {}

    class FakeOllama:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, *, json):
            calls.append((url, json))
            context = jsonlib.loads(json['messages'][1]['content'])
            answer = override.get('reply', context['allowedReplies'][0])
            return httpx.Response(200, request=httpx.Request('POST', url),
                                  json={'message': {'content': jsonlib.dumps({'reply': answer}, ensure_ascii=False)}})

    monkeypatch.setattr(guided_coach.httpx, 'AsyncClient', FakeOllama)
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        yield client, calls, override


def test_manifest_matches_reviewed_speaking_steps():
    assert COLOURS['lessonId'] == 'spoken-v2-g01-l02'
    assert COLOURS['revision'] == 'v1-colours-guided-draft'
    assert len(COLOURS['steps']) == 76
    assert sum(s['independent'] for s in COLOURS['steps'].values()) == 36
    assert COLOURS['steps'][NORMAL]['independent'] is False
    assert COLOURS['steps'][RECALL]['independent'] is True
    assert all(set(step) == {'independent'} for step in COLOURS['steps'].values())


@pytest.mark.parametrize('step', [NORMAL, RECALL])
@pytest.mark.parametrize('locale', ['en', 'hi', 'mr'])
@pytest.mark.parametrize('result', [0, 1])
def test_colours_live_contract_with_offline_ollama(harness, step, locale, result):
    client, calls, _ = harness
    response = client.post('/v2/brain/teacher-turn', headers={'X-Talkora-Service-Key': KEY},
                           json=packet(stepId=step, locale=locale, utterance=OBSERVATIONS[result]))
    assert response.status_code == 200
    assert response.json() == {'version': 'teacher-turn-v2', 'reply': CHOICES[locale][result]}
    assert len(calls) == 1
    url, payload = calls[0]
    assert url == 'http://127.0.0.1:11434/api/chat'
    context = jsonlib.loads(payload['messages'][1]['content'])
    assert set(context) == {'lesson', 'currentQuestion', 'learnerSpeech', 'replyLanguage', 'mode', 'allowedReplies'}
    assert context['lesson'] == 'Colours, Class 1'
    assert context['currentQuestion'] == RESTRICTED_PROMPT
    assert context['learnerSpeech'] == OBSERVATIONS[result]
    assert context['replyLanguage'] == locale
    assert context['mode'] == 'encouragement'
    assert context['allowedReplies'][0] == CHOICES[locale][result]


def test_colours_rejects_unregistered_or_unrestricted_packets_before_inference(harness, monkeypatch):
    client, calls, _ = harness
    headers = {'X-Talkora-Service-Key': KEY}
    for bad in (
        {'revision': 'other'}, {'lessonId': 'spoken-v2-g01-l03'},
        {'stepId': 'spoken-v2-g01-l02-s01-t01'},
        {'stepId': 'spoken-v2-g01-l01-s04-t06'},
        {'utterance': 'red'}, {'intent': 'conversation'},
        {'intent': 'accepted'}, {'intent': 'social', 'utterance': 'Hello'},
        {'studentId': 'synthetic'},
    ):
        assert client.post('/v2/brain/teacher-turn', headers=headers, json=packet(**bad)).status_code == 422
    assert client.post('/v2/brain/teacher-turn', json=packet()).status_code == 401
    monkeypatch.setenv('TALKORA_GUIDED_CONVERSATION_ENABLED', 'false')
    assert client.post('/v2/brain/teacher-turn', headers=headers, json=packet()).status_code == 403
    assert calls == []


def test_wrong_model_reply_is_not_passed_to_student(harness):
    client, calls, override = harness
    override['reply'] = 'Well done!'  # a retry is not an accepted attempt
    response = client.post('/v2/brain/teacher-turn', headers={'X-Talkora-Service-Key': KEY}, json=packet())
    assert response.status_code == 502
    assert len(calls) == 1
