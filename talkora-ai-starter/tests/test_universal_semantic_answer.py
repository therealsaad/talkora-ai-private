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
