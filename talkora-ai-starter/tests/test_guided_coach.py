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
