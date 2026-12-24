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
            assert kwargs['trust_env'] is False
            assert kwargs['follow_redirects'] is False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, *, json):
            calls.append((url, json))
            context = jsonlib.loads(json['messages'][1]['content'])
            answer = override.get('value', {'choice': 0} if 'allowedChoices' in context else {'reply': context['allowedReplies'][0]})
            return httpx.Response(200, request=httpx.Request('POST', url),
                                  json={'message': {'content': jsonlib.dumps(answer, ensure_ascii=False)}})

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
    assert set(context) == {'lesson', 'currentQuestion', 'learnerSpeech', 'replyLanguage', 'mode', 'allowedChoices'}
    assert context['lesson'] == 'Colours, Class 1'
    assert context['currentQuestion'] == RESTRICTED_PROMPT
    assert context['learnerSpeech'] == OBSERVATIONS[result]
    assert context['replyLanguage'] == locale
    assert context['mode'] == 'encouragement'
    assert context['allowedChoices'][0] == {'choice': 0, 'reply': CHOICES[locale][result]}
    assert payload['format'] == {'type': 'object', 'properties': {'choice': {'type': 'integer', 'enum': list(range(len(context['allowedChoices'])))}}, 'required': ['choice'], 'additionalProperties': False}
    assert 'Return only JSON with choice' in payload['messages'][0]['content']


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


@pytest.mark.parametrize('invalid', [{'reply': 'Well done!'}, {'choice': -1}, {'choice': 2}, {'choice': True}, {'choice': '0'}, {'choice': 0, 'reply': 'Well done!'}, [], None])
def test_invalid_model_choice_is_not_passed_to_student(harness, invalid):
    client, calls, override = harness
    override['value'] = invalid
    response = client.post('/v2/brain/teacher-turn', headers={'X-Talkora-Service-Key': KEY}, json=packet(locale='mr'))
    assert response.status_code == 502
    assert len(calls) == 1


def test_valid_second_marathi_choice_is_rendered_exactly(harness):
    client, calls, override = harness
    override['value'] = {'choice': 1}
    response = client.post('/v2/brain/teacher-turn', headers={'X-Talkora-Service-Key': KEY}, json=packet(locale='mr'))
    assert response.status_code == 200
    assert response.json() == {'version': 'teacher-turn-v2', 'reply': 'निवांतपणे प्रयत्न करा.'}
    assert len(calls) == 1


def test_hello_keeps_existing_text_schema(harness):
    client, calls, _ = harness
    from server.teacher_turn_contract import HELLO
    step = next(k for k, v in HELLO['steps'].items() if v['independent'])
    response = client.post('/v2/brain/teacher-turn', headers={'X-Talkora-Service-Key': KEY},
                           json=packet(lessonId=HELLO['lessonId'], revision=HELLO['revision'], stepId=step, locale='en'))
    assert response.status_code == 200
    assert response.json() == {'version': 'teacher-turn-v2', 'reply': 'Keep trying!'}
    assert calls[0][1]['format']['properties'] == {'reply': {'type': 'string'}}

@pytest.mark.parametrize('locale', ['en', 'hi', 'mr'])
@pytest.mark.parametrize('result', [0, 1])
def test_reviewed_staff_teacher_turn_uses_local_model(harness, monkeypatch, locale, result):
    client, calls, _ = harness
    headers = {'X-Talkora-Service-Key': KEY}
    data = packet(lessonId='spoken-v2-g02-l03', revision='v1', stepId='spoken-v2-g02-l03-s01',
                  locale=locale, utterance=OBSERVATIONS[result])
    monkeypatch.delenv('TALKORA_CLASS2_SEMANTIC_STAFF_ENABLED', raising=False)
    assert client.post('/v2/brain/teacher-turn', headers=headers, json=data).status_code == 422
    assert calls == []
    monkeypatch.setenv('TALKORA_CLASS2_SEMANTIC_STAFF_ENABLED', 'true')
    response = client.post('/v2/brain/teacher-turn', headers=headers, json=data)
    assert response.status_code == 200
    assert response.json() == {'version': 'teacher-turn-v2', 'reply': CHOICES[locale][result]}
    assert len(calls) == 1
    assert calls[0][0] == 'http://127.0.0.1:11434/api/chat'
    context = jsonlib.loads(calls[0][1]['messages'][1]['content'])
    assert context['learnerSpeech'] == OBSERVATIONS[result]
    assert context['currentQuestion'] == RESTRICTED_PROMPT
