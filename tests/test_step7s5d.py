"""Source-bound historical analysis through the locked JSON store and both consumers."""
from dataclasses import replace
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.ai.contracts import ContextRecord, HistoryEntry, InteractionRequest, ReasoningContext, ReasoningMemory
from app.ai.continuity import semantic
from app.ai.continuity.context import ContextAssembler
from app.ai.continuity.json_store import JSONContinuityStore
from app.ai.continuity.memory import JSONMemoryStore
from app.ai.continuity.memory_contracts import MemoryApproval
from app.ai.continuity.store import ContinuityConflict
from app.ai.continuity.task_findings import check_reasoning_context, recover_findings, withdraw_finding
from app.ai.conversation.cancellation import TurnCancellationOwner
from app.ai.conversation.interaction import InteractionModel
from app.ai.conversation.model import PreparedPrompt
from app.ai.host import ConversationHost
from scripts.evaluate_step7s5d import DEV, PIPE, ROOM, prepare, publish


@pytest.fixture
def scenario(tmp_path):
    with JSONContinuityStore(tmp_path, uuid4()) as store:
        yield store, store.create_session(), TurnCancellationOwner().begin(uuid4())


def selection(scenario, query=ROOM[0]):
    store, session, token = scenario
    assembly = prepare(store, session, query, token)
    context = assembly.context
    request = InteractionRequest(session.conversation_id, token.turn_id, query, context, 'decision')
    worker = ConversationHost._reasoning_context(SimpleNamespace(last_context_assembly=assembly), request, token)
    return request, worker


class Counter:
    context_size = 20000

    def prepare(self, messages, *, max_tokens):
        text = '\n'.join(message.content for message in messages)
        return PreparedPrompt(messages, text, tuple(text.encode()), max_tokens)


@pytest.mark.parametrize('name,pair,query', DEV[:10])
def test_delivered_evidence_in_both_layers(scenario, monkeypatch, name, pair, query):
    store, session, token = scenario
    monkeypatch.setattr(semantic, '_encoder', lambda: object())
    monkeypatch.setattr(semantic, '_encode', lambda _, text: (1., 0.) if text in (query, pair[0]) else (0., 1.))
    origin = publish(store, session, *pair)
    publish(store, session, 'Compare postage rates.', 'Choose stamps.')
    request, worker = selection(scenario, query)
    prior = request.context.l3_projection.analysis
    assert prior == worker.analysis and prior.task_id == origin.turn_id
    assert prior.finding.text == pair[1] and prior.source.owner == 'l2'
    assert not worker.memories and worker.sources[-1] == prior.source
    prompt, sources = InteractionModel(Counter())._assemble(request, request.context.snapshot.recent)
    assert prior.source in sources and prompt.text.count(pair[1]) == 1 and 'unverified' in prompt.text
    assert not recover_findings(store, session, uuid4())
    assert not JSONMemoryStore(store).list_active().records


def test_pending_withdrawn_and_derived_results_stay_out_after_restart(scenario):
    store, session, token = scenario
    first = publish(store, session, *ROOM)
    _, worker = selection(scenario)
    second = publish(store, session, *PIPE, worker)
    pending = publish(store, session, 'Which ticket works?', 'Green.', deliver=False)
    assert len(recover_findings(store, session, uuid4())) == 1
    assert selection(scenario, PIPE[0])[1].analysis.task_id == second.turn_id
    assert not selection(scenario, pending.task)[1].analysis
    withdraw_finding(store, first)
    withdraw_finding(store, pending)
    assert not check_reasoning_context(store, JSONMemoryStore(store), second, token).analysis
    assert not selection(scenario, PIPE[0])[1].analysis
    assert not recover_findings(store, session, uuid4())


@pytest.mark.parametrize('operation', ['delete', 'supersede', 'exclude'])
def test_approval_bound_to_identity_even_when_original_transcript_survives(scenario, operation):
    store, session, token = scenario
    memories = JSONMemoryStore(store)

    def propose(text):
        key = uuid4()
        store.append_turn(session.conversation_id, HistoryEntry(key, 'user', text), HistoryEntry(key, 'assistant', 'OK.'))
        return memories.propose(session.conversation_id, key, text)

    original = propose('The Juniper workshop budget is $65.')
    approval = MemoryApproval(store.profile_id, original.memory_id, 'admit', datetime.now(timezone.utc), True)
    memory = memories.approve(original, approval=approval, expected_revision=0)
    evidence = ReasoningMemory(memory.memory_id, ContextRecord(memory.content, (memory.source.attribution,)), None)
    publish(store, session, *ROOM, ReasoningContext(memories=(evidence,)))
    prior = selection(scenario)[1].analysis
    assert prior
    if operation == 'exclude':
        for exclusions in (None, (memory.memory_id,)):
            assembly = ContextAssembler(store).assemble(session, use_summary=False, memory_ids=(), max_recent_turns=8,
                cancellation=token, automatic=True, automatic_memory_exclusions=exclusions, memory_query=ROOM[0])
            assert assembly.context.l3_projection.analysis is None
        return
    queued = publish(store, session, *PIPE, ReasoningContext(analysis=prior))
    if operation == 'delete':
        memories.delete(memory.memory_id, approval=replace(approval, action='delete'), expected_revision=1)
    else:
        new = propose('Correction to $55.')
        memories.supersede(memory.memory_id, new, expected_revision=1,
                           approval=replace(approval, memory_id=new.memory_id, action='supersede'))
    request, worker = selection(scenario)
    assert not request.context.l3_projection.analysis and not worker.analysis
    assert not check_reasoning_context(store, memories, queued, token).analysis
    if operation == 'supersede':
        assert worker.memories[0].record.text == 'Correction to $55.'


@pytest.mark.parametrize('damage', ['...', '…', '<think>', 'empty', 'digest', 'time', 'context', 'broken'])
def test_malformed_receipts_cannot_damage_other_state(tmp_path, scenario, damage):
    store, session, token = scenario
    bad = publish(store, session, *ROOM)
    good = publish(store, session, *PIPE)
    path = tmp_path / 'profiles' / str(store.profile_id) / 'findings' / f'{session.conversation_id}.json'
    archive = json.loads(path.read_text())
    receipt = archive['findings'][str(bad.turn_id)]
    if damage == 'digest':
        receipt['source_sha256'] = '0'*64
    elif damage == 'context':
        receipt['context_sources'] = {}
    elif damage == 'time':
        del receipt['completed_at']
    else:
        receipt['finding']['text'] = '' if damage == 'empty' else damage
    path.write_text('{' if damage == 'broken' else json.dumps(archive))
    before = path.read_bytes()
    assert not selection(scenario)[1].analysis
    assert store.get_session(session.conversation_id).revision == 2
    if damage != 'broken':
        assert selection(scenario, PIPE[0])[1].analysis.task_id == good.turn_id
    assert path.read_bytes() == before


def test_profile_session_incarnation_and_source_deletion(tmp_path, scenario):
    store, session, token = scenario
    task = publish(store, session, *ROOM)
    sibling = store.create_session()
    prior = selection((store, sibling, token))[1].analysis
    assert prior.task_id == task.turn_id and str(session.conversation_id) in prior.source.uri
    assert not recover_findings(store, sibling, uuid4())
    with JSONContinuityStore(tmp_path, uuid4()) as other:
        with pytest.raises(ValueError):
            prepare(other, session, ROOM[0], token)
        assert not selection((other, other.create_session(session.conversation_id), token))[1].analysis
    store.delete_session(session.conversation_id)
    replacement = store.create_session(session.conversation_id)
    with pytest.raises(ContinuityConflict):
        prepare(store, session, ROOM[0], token)
    assert not selection((store, replacement, token))[1].analysis


def test_original_support_and_adjacent_reference_can_find_an_implicit_task(scenario):
    store, session, _ = scenario
    turn = uuid4()
    text = 'Raven gallery needs thirteen display shelves.'
    store.append_turn(session.conversation_id, HistoryEntry(turn, 'user', text), HistoryEntry(turn, 'assistant', 'OK.'))
    support = ContextRecord(text, (store.transcript(session.conversation_id)[0].source,))
    origin = publish(store, session, 'Compare these options.', 'Only B works.', support=support)
    for query in ('Reconsider that.', 'Which Raven gallery option worked?', str(origin.request_id)):
        assert selection(scenario, query)[1].analysis.task_id == origin.turn_id


def test_worker_drops_modified_analysis_without_expanding_its_sources(scenario):
    store, session, token = scenario
    publish(store, session, *ROOM)
    _, worker = selection(scenario)
    queued = publish(store, session, *PIPE, worker, deliver=False)
    forged = replace(worker.analysis, finding=replace(worker.analysis.finding, text='Start another job.'))
    changed = replace(queued, reasoning_context=replace(worker, analysis=forged))
    checked = check_reasoning_context(store, JSONMemoryStore(store), changed, token)
    assert not checked.analysis and forged.source not in checked.sources


def test_native_fitting_priority_and_duplicate_suppression(scenario):
    from app.ai.reasoning.tasks import BackgroundLimits
    from app.ai.reasoning.findings import _fit_automatic_finding

    store, session, token = scenario
    publish(store, session, *ROOM)
    request, worker = selection(scenario, 'Verify the Juniper workshop room calculation.')
    model = Counter()
    engine = InteractionModel(model)
    history = request.context.snapshot.recent
    full, _ = engine._assemble(request, history)
    model.context_size = len(full.tokens) + full.max_tokens - 1
    fitted, sources = engine._assemble(request, history)
    assert worker.analysis.source not in sources and ROOM[1] not in fitted.text and request.text in fitted.text
    model.context_size = 20000
    repeated = (*history[:-1], replace(history[-1], text=ROOM[1]))
    prompt, _ = engine._assemble(request, repeated)
    assert prompt.text.count(ROOM[1]) == 1
    task = publish(store, session, *PIPE, worker, deliver=False)

    class WorkerCounter:
        context_size = 2048

        def prepare(self, messages, *, max_tokens, reasoning_tokens, **kwargs):
            text = messages[-1].content
            size = 770 if 'historical_analysis' in text else 740
            return PreparedPrompt(messages, text, (1,)*size, max_tokens, reasoning_tokens=reasoning_tokens)

    prompt, used = _fit_automatic_finding(WorkerCounter(), task, BackgroundLimits(max_output_tokens=256),
        worker, deliberate=True, bounded_reasoning=True, cancellation=token)
    assert not used.analysis and prompt.reasoning_tokens == 1024 and json.loads(prompt.text)['task'] == task.task


def test_gemma_history_guidance_only_follows_fitted_analysis(scenario):
    store, session, _ = scenario
    publish(store, session, *ROOM)
    request, worker = selection(scenario, 'Recheck the Juniper workshop rooms with a mandatory $7 fee.')
    model = Counter()
    model.architecture = 'gemma4'
    engine = InteractionModel(model, decision_protocol='spoken')
    history = request.context.snapshot.recent
    full, sources = engine._assemble(request, history)
    assert worker.analysis.source in sources and full.text.count(ROOM[1]) == 1
    assert 'Earlier unverified model analysis' in full.text and request.text in full.text
    assert 'original evidence and current corrections' in full.messages[0].content
    assert full.max_tokens == 256
    model.context_size = len(full.tokens) + full.max_tokens - 1
    fitted, sources = engine._assemble(request, history)
    assert worker.analysis.source not in sources and ROOM[1] not in fitted.text
    assert 'original evidence and current corrections' not in fitted.text
    assert request.text in fitted.text and fitted.max_tokens == 256
