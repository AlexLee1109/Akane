from types import SimpleNamespace

from app.ai.conversation.context_selection import ContextPlanner, Selection


def test_quote_cost_reuses_only_committed_selection():
    calls = []

    def render(selection, quotes=()):
        calls.append((selection, quotes))
        length = 10 + sum(map(len, selection.summary)) + sum(map(len, quotes))
        return SimpleNamespace(tokens=range(length), max_tokens=5)

    planner = ContextPlanner(render, 30, (), 0, 5, 4)
    assert planner.admit(quotes=('abc',))[0]
    assert planner.admit(quotes=('abc', 'def'))[1] == 'memory_budget'
    assert len(calls) == 3
    assert planner.admit(Selection(summary=('12345',)))[1] == 'segment_budget'
    assert planner.bare_tokens == 10
    assert planner.admit(Selection(summary=('1234',)))[0]
    assert planner.bare_tokens == 14
    assert planner.admit(quotes=('abc', 'de'))[0]
    assert len(planner.prompt.tokens) - planner.bare_tokens == 5
    assert planner.admit(quotes=('x' * 12,))[1] == 'context_budget'
    assert planner.quotes == ('abc', 'de')


def test_reply_reference_requires_completed_specific_evidence():
    from uuid import uuid4
    from app.ai.contracts import HistoryEntry
    from app.ai.conversation.context import _reply_reference

    first, second = uuid4(), uuid4()
    query = 'Who picked Velvet Harbor?'
    groups = {first: [HistoryEntry(first, 'user', 'Choose a title.'),
                      HistoryEntry(first, 'assistant', 'Velvet Harbor.')],
              second: [HistoryEntry(second, 'user', 'Rain again.')]}
    assert _reply_reference(query, groups) == first
    assert _reply_reference('Velvet?', groups) is None
    assert _reply_reference('Velvet curtains?', groups) is None
    groups[second] = [HistoryEntry(second, 'user', 'Drop Harbor.')]
    assert _reply_reference(query, groups) is None
    groups[second] = [HistoryEntry(second, 'assistant', 'Velvet Harbor.', 'failed')]
    assert _reply_reference(query, groups) is None


def test_overflow_keeps_native_reply_with_its_user_and_both_protected_turns():
    from datetime import datetime, timezone
    from uuid import uuid4
    from app.ai.contracts import ContextSnapshot, ConversationContext, HistoryEntry, InteractionRequest
    from app.ai.conversation.dialogue import InteractionModel
    from app.ai.memory.context import L3Projection
    from app.ai.inference.model import PreparedPrompt

    class Model:
        architecture = 'gemma4'
        context_size = 8192

        def prepare(self, messages, *, max_tokens):
            text = '\n'.join(m.content for m in messages)
            return PreparedPrompt(messages, text, tuple(range(len(text))), max_tokens)

    profile, session = uuid4(), uuid4()
    turns = [uuid4() for _ in range(4)]
    history = tuple(entry for turn, (user, reply) in zip(turns, [
        ('Title?' + ' x' * 200, 'Velvet Harbor.'),
        ('Sample' + ' y' * 200, 'Understood.'),
        ('Tea?', 'Sure.'), ('Done.', 'Okay.'),
    ], strict=True) for entry in (HistoryEntry(turn, 'user', user), HistoryEntry(turn, 'assistant', reply)))
    snap = ContextSnapshot(session, 4, recent=history, profile_id=profile)
    projection = L3Projection(profile, session, datetime.now(timezone.utc), 4, None, (), (), (), (), (),
                              automatic=True, segment_mode=True)
    req = InteractionRequest(session, uuid4(), 'Who picked Velvet Harbor?',
                             ConversationContext(snap, l3_projection=projection))
    model = Model()
    engine = InteractionModel(model, identity='Fixture')
    full, _ = engine._assemble(req, history)
    model.context_size = len(full.tokens) + full.max_tokens - 1
    prompt, _ = engine._assemble(req, history)
    assert engine.last_automatic_info.retained_turn_ids == (turns[0], *turns[2:])
    assert [(m.role, m.content) for m in prompt.messages if m.role in ('user', 'assistant')] == [
        *((e.role, e.text) for e in history[:2] + history[4:]), ('user', req.text)]
    assert len(prompt.tokens) + prompt.max_tokens <= model.context_size
