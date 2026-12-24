import pytest
from pydantic import ValidationError
from server.teacher_turn_contract import TeacherTurnRequest, resolve_teacher_turn, HELLO, COLOURS, LESSONS

def packet(**kwargs):
    return TeacherTurnRequest(**dict({
        'version': 'teacher-turn-v2', 'lessonId': HELLO['lessonId'],
        'revision': HELLO['revision'], 'stepId': 'spoken-v2-g01-l01-s04-t06',
        'utterance': 'What is a bag?', 'locale': 'en', 'intent': 'conversation',
    }, **kwargs))

def test_registered_adapter_uses_canonical_prompt():
    req = packet()
    resolved, title, age = resolve_teacher_turn(req)
    assert 'Learning focus: bag' in resolved.prompt
    assert resolved.prompt.startswith(HELLO['steps'][req.stepId]['text'])
    assert title == 'Hello and Me, Class 1'
    assert age == 'five to seven'
    assert len(HELLO['steps']) == 58
    assert list(LESSONS)[:5] == [HELLO['lessonId'], COLOURS['lessonId'], 'spoken-v2-g02-l01', 'spoken-v2-g02-l02', 'spoken-v2-g02-l03']
    from server.universal_semantic_answer import DRAFT_RUBRICS
    assert set(list(LESSONS)[5:]) == {r['lessonId'] for r in DRAFT_RUBRICS.values()}
    assert len(LESSONS) == 100

def test_version_and_unregistered_curriculum_are_rejected():
    for bad in ({'version': 'unknown'}, {'prompt': 'Untrusted prompt'}, {'studentId': 'fake'}, {'history': []}, {'advance': True}):
        with pytest.raises(ValidationError):
            packet(**bad)
    for bad in ({'lessonId': 'spoken-v2-g01-l03'}, {'revision': 'other'}, {'stepId': 'spoken-v2-g01-l01-s01-t01'}):
        with pytest.raises(ValueError):
            resolve_teacher_turn(packet(**bad))

def test_independent_and_social_turns_do_not_reveal_learning_targets():
    step = next(k for k, v in HELLO['steps'].items() if v['independent'])
    with pytest.raises(ValueError):
        resolve_teacher_turn(packet(stepId=step))
    reply, _, _ = resolve_teacher_turn(packet(stepId=step, intent='social', utterance='Assalamualaikum'))
    assert reply.mode == 'conversation'
    assert HELLO['steps'][step]['text'] not in reply.prompt
    with pytest.raises(ValueError):
        resolve_teacher_turn(packet(stepId=step, intent='social', utterance='Not a canonical greeting'))
    reply, _, _ = resolve_teacher_turn(packet(stepId=step, intent='encouragement', utterance='The learner made a speaking attempt.'))
    assert reply.mode == 'encouragement'
    assert reply.prompt == 'Give only brief encouragement without answers.'
    with pytest.raises(ValueError):
        resolve_teacher_turn(packet(stepId=step, intent='encouragement', utterance='private text'))

def test_name_task_restricts_identifying_speech():
    step = next(k for k, v in HELLO['steps'].items() if not v['independent'] and any('name' in t for t in v['targets']))
    with pytest.raises(ValueError):
        resolve_teacher_turn(packet(stepId=step, utterance='My name is Sam', intent='accepted'))
    reply, _, _ = resolve_teacher_turn(packet(stepId=step, utterance='What is your name?'))
    assert reply.utterance == 'What is your name?'


def test_colours_social_scope_is_opt_in_and_only_canonical(monkeypatch):
    step = next(k for k, v in COLOURS['steps'].items() if not v['independent'])
    scope = dict(lessonId=COLOURS['lessonId'], revision=COLOURS['revision'], stepId=step)
    monkeypatch.delenv('TALKORA_COLOURS_SOCIAL_ENABLED', raising=False)
    with pytest.raises(ValueError):
        resolve_teacher_turn(packet(**scope, intent='social', utterance='Hello'))
    monkeypatch.setenv('TALKORA_COLOURS_SOCIAL_ENABLED', 'true')
    for locale, word in [('en', 'Hello'), ('hi', 'Namaste'), ('mr', 'Namaskar')]:
        reply, _, _ = resolve_teacher_turn(packet(**scope, intent='social', utterance=word, locale=locale))
        assert reply.utterance == word
        assert reply.mode == 'conversation'
        assert 'Learning focus' not in reply.prompt
    for intent, utterance in [('social', 'Private text'), ('conversation', 'What is red?'), ('accepted', 'It is red.')]:
        with pytest.raises(ValueError):
            resolve_teacher_turn(packet(**scope, intent=intent, utterance=utterance))

def test_reviewed_staff_categorical_only(monkeypatch):
    scope = dict(lessonId='spoken-v2-g02-l03', revision='v1', stepId='spoken-v2-g02-l03-s01',
                 intent='encouragement', utterance='The learner completed the speaking task.')
    monkeypatch.delenv('TALKORA_CLASS2_SEMANTIC_STAFF_ENABLED', raising=False)
    with pytest.raises(ValueError):
        resolve_teacher_turn(packet(**scope))
    monkeypatch.setenv('TALKORA_CLASS2_SEMANTIC_STAFF_ENABLED', 'true')
    reply, _, _ = resolve_teacher_turn(packet(**scope))
    assert reply.mode == 'encouragement'
    assert reply.prompt == 'Give only brief encouragement without answers.'
    for changes in ({'stepId': 'spoken-v2-g02-l03-s11'}, {'revision': 'wrong'},
                    {'intent': 'conversation'}, {'utterance': 'private learner text'}):
        with pytest.raises(ValueError):
            resolve_teacher_turn(packet(**dict(scope, **changes)))
