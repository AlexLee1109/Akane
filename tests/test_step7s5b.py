"""Real locked L3 reads through both consumers, without sampling."""

from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.ai.contracts import ContextRecord, InteractionRequest, TaskStatus
from app.ai.continuity import semantic
from app.ai.continuity.context import ContextAssembler
from app.ai.continuity.json_store import JSONContinuityStore
from app.ai.conversation.cancellation import TurnCancellationOwner
from app.ai.conversation.interaction import InteractionModel
from app.ai.conversation.model import PreparedPrompt
from app.ai.host import ConversationHost
from scripts.evaluate_step7s5b import Case, DEV, seed


class ByteCounter:
    context_size = 20000

    def prepare(self, messages, *, max_tokens):
        text = '\n'.join(message.content for message in messages)
        return PreparedPrompt(messages, text, tuple(text.encode()), max_tokens)


def capture(tmp_path, case):
    token = TurnCancellationOwner().begin(uuid4())
    profile = uuid4()
    with JSONContinuityStore(tmp_path / 'profile', profile) as store:
        session = seed(store, case, token)
    with JSONContinuityStore(tmp_path / 'profile', profile) as store:
        assembly = ContextAssembler(store).assemble(
            session, use_summary=True, memory_ids=(), max_recent_turns=8, cancellation=token, automatic=True,
            segment_mode=True, automatic_memory_exclusions=(), memory_query=case.query)
    context = assembly.context
    if case.attach:
        first = context.snapshot.recent[0]
        context = replace(context, task_support=ContextRecord(first.text, (first.source,)))
    request = InteractionRequest(session.conversation_id, token.turn_id, case.query, context)
    return SimpleNamespace(last_context_assembly=assembly), request, token


@pytest.mark.parametrize('case', DEV, ids=lambda case: case.name)
def test_evidence_after_reload(tmp_path, monkeypatch, case):
    # Isolate ranking from optional platform vector availability. The standalone
    # evaluation separately runs these cases with the production embeddings.
    monkeypatch.setattr(semantic, '_encoder', lambda: object())
    monkeypatch.setattr(semantic, '_encode', lambda _, text: (1., 0.) if
                        text == case.query or 'jasmine' in text else (0., 1.))
    host, request, token = capture(tmp_path, case)
    model = ByteCounter()
    if case.name == 'pressure':
        model.context_size = 4200
    engine = InteractionModel(model, identity='test', max_tokens=32)
    history = request.context.snapshot.recent
    if case.name == 'memory pressure':
        baseline = replace(request, context=replace(request.context, l3_projection=replace(
            request.context.l3_projection, memories=())))
        prompt, _ = engine._assemble(baseline, history)
        model.context_size = len(prompt.tokens) + prompt.max_tokens
    prompt, _ = engine._assemble(request, history)
    assert len(prompt.tokens) + 32 <= model.context_size
    assert prompt.messages[-1].content == case.query
    if 'pressure' in case.name:
        assert engine.last_automatic_info.retained_turn_ids[-2:] == tuple(e.turn_id for e in history[-4::2])
    context = ConversationHost._reasoning_context(host, request, token)
    if case.operation == 'local':
        assert not context.recent
        assert context.memories[0].memory_id == host.last_context_assembly.memories[0].memory_id
    if case.compact:
        assert context.recent[0].sources[0].owner == 'user'
        assert context.recent[1].sources[0].owner == 'l1'
        assert all(r.sources[0] not in {e.source for e in history} for r in context.recent)
    records = (*context.recent, *(m.record for m in context.memories))
    if request.context.task_support:
        records += (request.context.task_support,)
    for rendered in (prompt.text, '\n'.join(r.text for r in records)):
        assert all(rendered.count(s) == 1 for s in case.required)
        assert not any(s in rendered for s in case.forbidden)


def test_worker_excludes_credentials_pending_work_and_duplicate_support(tmp_path):
    case = Case('boundary', 'Compare Atlas room capacity against the budget.',
                history=('Atlas room capacity is 10 seats.', 'Atlas room budget $60.',
                         'Atlas room password=fixture-only-value', 'Atlas room capacity pending.'), attach=True)
    host, request, token = capture(tmp_path, case)
    pending = request.context.snapshot.recent[-2].turn_id
    request = replace(request, context=replace(request.context, task_statuses=(
        TaskStatus('queued', 'Atlas room capacity', origin_turn=pending),)))
    context = ConversationHost._reasoning_context(host, request, token)
    assert [record.text for record in context.recent] == [case.history[1], '[fixture]']
    assert request.context.task_support.sources[0] not in context.sources


def test_approved_attachment_keeps_both_labels_without_replaying_the_exchange(tmp_path):
    case = Case('attachment', 'Compare the Birch label options.',
                quotes=('Birch label stock is cream.',), operation='local', attach=True)
    host, request, token = capture(tmp_path, case)
    prompt, _ = InteractionModel(ByteCounter(), identity='test')._assemble(request, request.context.snapshot.recent)
    assert 'User-approved' in prompt.text and 'attached_task_quote' in prompt.text
    assert prompt.text.count(case.quotes[0]) == 1
    assert prompt.text.count('[fixture]') == 1
    assert not ConversationHost._reasoning_context(host, request, token).sources
