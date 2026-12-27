"""Exercise eligibility, full source admission and the unmodified protected fallback."""
from types import SimpleNamespace
from unittest.mock import Mock
from dataclasses import replace
from datetime import datetime, timezone
from uuid import uuid4

from app.ai.contracts import ContextRecord, SourceAttribution, ConversationContext, ContextSnapshot, InteractionRequest
from app.ai.conversation.dialogue import InteractionModel
from app.ai.inference.templates import NATIVE_DECISION_PREFILL, EXCHANGE_PREFILL
from app.ai.inference.model import PreparedPrompt
from app.ai.memory.context import L3Projection
from app.ai.memory.retrieval import complementary_exchange, prior_exchanges


def pair(text, session='s', answer='Fine.'):
    def entry(value):
        return SimpleNamespace(turn_id=uuid4(), text=value,
                               source=SimpleNamespace(uri=f'urn:akane:history:p:{session}:digest'))
    return entry(text), entry(answer)


def supplement(*pairs, query='River otter pottery festival and poster'):
    chosen = prior_exchanges(query, pairs, Mock(), Mock())
    return complementary_exchange(query, pairs, chosen, Mock())


def test_supplement_requires_unique_subject_in_same_archive():
    anchor = pair('River otter pottery')
    detail = pair('I drew the poster.')
    assert supplement(anchor, detail) == detail
    assert not supplement(anchor, pair('The poster', 'elsewhere'))
    assert not supplement(anchor, pair('My idea', answer='The poster'))
    assert not supplement(anchor, pair('More pottery'))
    assert not supplement(anchor, detail, pair('Another poster'))
    assert not supplement(anchor, pair('Nope'), detail)
    assert not supplement(anchor, detail, query='River otter poster')
    assert not supplement(anchor, detail, pair('Pottery festival'))
    assert not supplement(anchor, detail, query=anchor[0].text)


class Renderer:
    architecture = 'gemma4'
    context_size = 8192
    spoken_token_grammar = 'test'
    supports_exchange = True

    def prepare(self, messages, *, max_tokens):
        text = '\n'.join(message.content for message in messages)
        return PreparedPrompt(messages, text, tuple(text.encode()), max_tokens)


def test_supplement_stays_local_to_speech_and_requires_full_fit():
    engine = InteractionModel(Renderer(), decision_protocol='spoken')
    profile, session = uuid4(), uuid4()
    records = tuple(ContextRecord(text, (SourceAttribution(role, str(i)),))
                    for i, (text, role) in enumerate([('River otter pottery', 'user'), ('Fin', 'l1'),
                                                       ('I drew the poster.', 'user'), ('Looks good.', 'l1')]))
    projection = L3Projection(profile, session, datetime.now(timezone.utc), 0, None, (), (), (), (), (),
                              automatic=True, history=records[:2], dialogue_supplement=records[2:])
    assert list(projection.history_groups(set(), None)) == [records[:2]]

    def render(p):
        ctx = ConversationContext(ContextSnapshot(session, profile_id=profile), l3_projection=p)
        return engine._assemble(InteractionRequest(session, uuid4(), 'Who did what?', ctx,
                                                    control_mode='decision'), ())
    prompt, sources = render(projection)
    assert prompt.messages[-1].content == EXCHANGE_PREFILL
    assert all(r.sources[0] in sources for r in records)
    assert 'I drew the poster.' in prompt.text and 'I drew the poster.' not in prompt.messages[0].content
    original, _ = render(replace(projection, dialogue_supplement=()))
    assert original.messages[-1].content == NATIVE_DECISION_PREFILL
    for text in ('Fin', 'z' * 9000):
        supplement = (records[2], replace(records[3], text=text))
        fallback, used = render(replace(projection, dialogue_supplement=supplement))
        assert fallback.text == original.text
        assert records[2].sources[0] not in used


def test_excerpt_key_is_local_and_cannot_displace_last_reply():
    from app.ai.contracts import HistoryEntry
    engine = InteractionModel(Renderer(), decision_protocol='spoken')
    profile, session, previous = uuid4(), uuid4(), uuid4()
    history = (HistoryEntry(previous, 'user', 'What did we make?'),
               HistoryEntry(previous, 'assistant', 'A paper bird.'))
    projection = L3Projection(profile, session, datetime.now(timezone.utc), 1, None, (), (), (), (), history,
                              automatic=True)
    ctx = ConversationContext(ContextSnapshot(session, 1, profile_id=profile), l3_projection=projection)
    req = InteractionRequest(session, uuid4(), 'What day?', ctx, control_mode='decision')
    def render():
        return engine._assemble(req, history)[0]
    original = render()
    for key in [(uuid4(), session, previous), (profile, uuid4(), previous), (profile, session, uuid4())]:
        engine._excerpt_reply = key
        assert render().text == original.text
    engine._excerpt_reply = (profile, session, previous)
    assert 'excerpts' in render().messages[0].content
    engine._model.context_size = len(original.tokens) + original.max_tokens
    assert render().text == original.text
