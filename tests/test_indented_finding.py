"""Only the layout of an attached finding may opt a plain continuation into block guidance."""
from types import SimpleNamespace

from app.ai.conversation.context import indented_finding


def test_indentation_is_structural_and_scoped_to_plain_delivery():
    record = SimpleNamespace(text='Part one.\nPart two.')
    attachment = SimpleNamespace(result=SimpleNamespace(findings=(record,)))
    request = SimpleNamespace(context=SimpleNamespace(attached_results=(attachment,)),
                              continuation=True, control_mode='plain', text='User:\n    never an opt-in')
    assert not indented_finding(request)
    record.text = 'One.\n  \nTwo.'
    assert not indented_finding(request)
    record.text = 'One.\n    Two.'
    assert indented_finding(request)
    record.text = 'One.\n\tTwo.'
    assert indented_finding(request)
    request.control_mode = 'decision'
    assert not indented_finding(request)
    request.control_mode = 'plain'
    request.continuation = False
    assert not indented_finding(request)
