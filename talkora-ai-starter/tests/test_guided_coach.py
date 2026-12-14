import pytest
from pydantic import ValidationError
from server.guided_coach import GuidedCoachRequest, allowed_actions, validate_action

def packet(**kwargs):
    return GuidedCoachRequest(**dict({
        'revision': 'v4-guided-draft', 'stepId': 'spoken-v2-g01-l01-s01-t04',
        'prompt': 'Now you say hello to me.', 'targets': ['hello', 'hi'],
        'category': 'help', 'locale': 'en', 'independent': False, 'modelAvailable': True,
    }, **kwargs))

def test_guided_action_boundary():
    assert validate_action({'action': 'MODEL'}, packet()) == 'MODEL'
    with pytest.raises(ValueError):
        validate_action({'action': 'ADVANCE'}, packet())
    with pytest.raises(ValueError):
        validate_action({'action': 'MODEL', 'message': 'extra'}, packet())
    with pytest.raises(ValueError):
        validate_action({'action': 'MODEL'}, packet(independent=True))
    assert allowed_actions(packet(locale='mr', independent=True)) == ['BRIDGE']

def test_guided_request_rejects_learner_transcript():
    with pytest.raises(ValidationError):
        packet(transcript='private learner speech')

from server.guided_coach import GuidedConversationRequest, validate_conversation

def conversation(**kwargs):
    return GuidedConversationRequest(**dict({
        'revision': 'v4-guided-draft', 'stepId': 'spoken-v2-g01-l01-s01-t04',
        'prompt': 'Say hello.', 'utterance': 'Assalamualaikum', 'locale': 'en',
    }, **kwargs))

def test_conversation_contract():
    assert conversation().utterance == 'Assalamualaikum'
    assert validate_conversation({'reply': 'Wa Alaikum Assalam! Nice to meet you.'}, 'en').startswith('Wa Alaikum')
    assert validate_conversation({'reply': 'नमस्ते! बहुत अच्छा सवाल।'}, 'hi')
    assert validate_conversation({'reply': 'नमस्कार! छान प्रश्न.'}, 'mr')
    for bad in ({'reply': 'Good!', 'advance': True}, {'reply': 'Visit https://example.com'}, {'reply': 'Tell me your password.'}, {'reply': 'x'*181}):
        with pytest.raises(ValueError):
            validate_conversation(bad, 'en')
    with pytest.raises(ValueError):
        validate_conversation({'reply': 'Hello!'}, 'mr')
    with pytest.raises(ValidationError):
        conversation(studentId='secret')
    with pytest.raises(ValidationError):
        conversation(utterance='x'*241)

def test_conversation_modes():
    assert conversation().mode == 'conversation'
    assert conversation(mode='accepted').mode == 'accepted'
    assert conversation(mode='encouragement', utterance='The learner made a speaking attempt.', prompt='Give only brief encouragement without answers.').mode == 'encouragement'
    with pytest.raises(ValidationError):
        conversation(mode='advance')
