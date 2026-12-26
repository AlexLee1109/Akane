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
