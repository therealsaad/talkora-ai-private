from test_semantic_answer import harness, KEY
from server.universal_semantic_answer import RUBRICS

def packet(step='spoken-v2-g01-l02-s04-t03', phrase='this is red', **overrides):
    row = next(r for r in RUBRICS.values() if r['stepId'] == step)
    return dict({'version': 'semantic-answer-v2', **{k: row[k] for k in ('lessonId', 'revision', 'stepId')},
                 'phrase': phrase}, **overrides)

def test_universal_scope_and_privacy(harness, monkeypatch):
    client, calls, output = harness
    def post(data):
        return client.post('/v2/brain/semantic-answer-v2', json=data, headers={'X-Talkora-Service-Key': KEY})
    assert post(packet()).status_code == 403
    monkeypatch.setenv('TALKORA_UNIVERSAL_SEMANTIC_ENABLED', 'true')
    assert client.post('/v2/brain/semantic-answer-v2', json=packet()).status_code == 401
    assert post(packet()).json()['verdict'] == 'match'
    assert post(packet(phrase='red')).json()['verdict'] == 'partial'
    assert post(packet('spoken-v2-g01-l01-s07-t05', 'a backpack')).json()['verdict'] == 'match'
    for data in (packet(phrase='my name is red'), packet(phrase='this is blue'), packet(phrase='not red'),
                 packet(revision='wrong'), packet(lessonId='spoken-v2-g00-l01'), packet(studentId='synthetic'),
                 dict(packet(), stepId='spoken-v2-g01-l01-s02-t04')):
        assert post(data).status_code == 422
    assert len(calls) == 2
    output['value'] = {'verdict': 'match', 'advance': True}
    assert post(packet()).status_code == 502
    for verdict in ('partial', 'retry', 'uncertain'):
        output['value'] = {'verdict': verdict}
        assert post(packet()).json()['verdict'] == verdict


def test_each_brain_flag_is_required_and_diagnosed(harness, monkeypatch, caplog):
    client, calls, _ = harness
    flags = ('TALKORA_UNIVERSAL_SEMANTIC_ENABLED', 'TALKORA_SEMANTIC_EVALUATION_ENABLED',
             'TALKORA_GUIDED_QWEN_ENABLED')
    for flag in flags:
        monkeypatch.setenv(flag, 'true')
    for flag in flags:
        monkeypatch.delenv(flag)
        with caplog.at_level('WARNING'):
            response = client.post('/v2/brain/semantic-answer-v2', json=packet(),
                                   headers={'X-Talkora-Service-Key': KEY})
        assert response.status_code == 403
        assert flag in caplog.text
        assert KEY not in caplog.text
        assert 'this is red' not in caplog.text
        monkeypatch.setenv(flag, 'true')
    assert not calls


def test_class2_scope_requires_staff_flag_and_negative_probe_is_separate(harness, monkeypatch):
    client, calls, output = harness
    monkeypatch.setenv('TALKORA_UNIVERSAL_SEMANTIC_ENABLED', 'true')
    common = {'X-Talkora-Service-Key': KEY}
    good = packet('spoken-v2-g02-l02-s04', 'this is my bed')
    wrong = packet('spoken-v2-g02-l02-s04', 'this is my kitchen')
    endpoint = '/v2/brain/semantic-answer-v2'
    probe = '/v2/brain/semantic-negative-probe'
    assert client.post(endpoint, json=good, headers=common).status_code == 403
    monkeypatch.setenv('TALKORA_CLASS2_SEMANTIC_STAFF_ENABLED', 'true')
    assert client.post(endpoint, json=good, headers=common).json()['verdict'] == 'match'
    assert client.post(endpoint, json=wrong, headers=common).status_code == 422
    assert client.post(probe, json=wrong, headers=common).status_code == 403
    monkeypatch.setenv('TALKORA_SEMANTIC_NEGATIVE_PROBE_ENABLED', 'true')
    assert client.post(probe, json=wrong).status_code == 401
    assert client.post(probe, json=good, headers=common).status_code == 422
    assert client.post(probe, json=dict(wrong, phrase='my name is red'), headers=common).status_code == 422
    output['value'] = {'verdict':'retry'}
    assert client.post(probe, json=wrong, headers=common).json()['verdict'] == 'retry'
    assert len(calls) == 2


def test_lesson_wide_recall_scope_and_privacy(harness, monkeypatch):
    from server.universal_semantic_answer import LESSON_WIDE
    client, calls, output = harness
    monkeypatch.setenv('TALKORA_UNIVERSAL_SEMANTIC_ENABLED', 'true')
    common = {'X-Talkora-Service-Key': KEY}
    endpoint = '/v2/brain/semantic-answer-v2'
    probe = '/v2/brain/semantic-negative-probe'
    row = packet('spoken-v2-g01-l01-s13-t03', 'girl')
    assert len(LESSON_WIDE) == 40
    assert sum(r['independent'] for r in LESSON_WIDE.values()) == 18
    assert client.post(endpoint, json=row, headers=common).status_code == 403
    monkeypatch.setenv('TALKORA_HELLO_LESSON_WIDE_ENABLED', 'true')
    assert client.post(endpoint, json=row, headers=common).status_code == 403
    monkeypatch.setenv('TALKORA_SEMANTIC_RECALL_ENABLED', 'true')
    assert client.post(endpoint, json=row).status_code == 401
    for r in LESSON_WIDE.values():
        positive = packet(r['stepId'], r['matches'][0])
        assert client.post(endpoint, json=positive, headers=common).json()['verdict'] == 'match'
        assert client.post(endpoint, json=dict(positive, phrase=r['negativeProbe']), headers=common).status_code == 422
    assert client.post(endpoint, json=dict(row, phrase='my name is alice'), headers=common).status_code == 422
    assert client.post(endpoint, json=dict(row, stepId='spoken-v2-g01-l01-s12-t03'), headers=common).status_code == 422
    wrong = dict(row, phrase='boy')
    assert client.post(probe, json=wrong, headers=common).status_code == 403
    monkeypatch.setenv('TALKORA_SEMANTIC_NEGATIVE_PROBE_ENABLED', 'true')
    output['value'] = {'verdict': 'retry'}
    assert client.post(probe, json=wrong, headers=common).json()['verdict'] == 'retry'
    assert len(calls) == 41
