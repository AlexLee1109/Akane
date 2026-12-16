"""Bounded discovery and delivery against disposable profiles."""
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from hashlib import sha256
import json
import os
from uuid import UUID, uuid4

import pytest

from app.ai.reasoning.scheduler import InferenceScheduler
from app.ai.contracts import DelegationResult, DetachedBinding, TaskReference, required_finding_sources
from app.ai.continuity.task_findings import archive_finding, check_reasoning_context
from app.ai.conversation.decisions import DelegateDecision
from app.ai.reasoning.findings import validated_finding
from scripts import evaluate_step7s5b as b, evaluate_step7s5f as f


def test_directory_order_and_clutter(tmp_path, monkeypatch):
    token = b.TurnCancellationOwner().begin(uuid4())
    with b.JSONContinuityStore(tmp_path, uuid4()) as store:
        session = store.create_session()
        source = store.create_session(UUID(int=1))
        f.append(store, source, *f.PROJECT)
        for i in range(31):
            store.create_session(UUID(int=i+2))
        for i in range(40):
            os.close(os.open(f'other-{i}', os.O_CREAT | os.O_EXCL, 0o600, dir_fd=store._sessions_dir))
        scan = os.scandir
        with scan(store._sessions_dir) as entries:
            files = sorted(entries, key=lambda e: e.name)
        visited = []
        for reverse in (False, True):
            with monkeypatch.context() as mp:
                mp.setattr(os, 'scandir', lambda fd: nullcontext(iter(files[::-1] if reverse else files)))
                with store._locked():
                    siblings = list(store._other_sessions(session.conversation_id, token))
                visited.append([data['conversation_id'] for data, _ in siblings])
        print('sibling counts', list(map(len, visited)))
        assert len(visited[0]) == 32 and set(visited[0]) == set(visited[1])
        assert f.select(store, session, f.PARA, token, 'L2')[1].history[0].text == f.PROJECT[0]


def test_repeated_reply_keeps_both_user_facts(tmp_path):
    token = b.TurnCancellationOwner().begin(uuid4())
    with b.JSONContinuityStore(tmp_path, uuid4()) as store:
        a, target = store.create_session(), store.create_session()
        for color in ('red', 'blue'):
            f.append(store, a, f'Mosaic launch uses {color}.', 'Confirmed.')
        history = f.select(store, target, 'What does Mosaic launch use?', token, 'L2')[1].history
        assert [r.text for r in history] == ['Mosaic launch uses blue.', 'Confirmed.', 'Mosaic launch uses red.']
        assert [r.sources[0].owner for r in history] == ['user', 'l1', 'user']


@pytest.mark.parametrize('older', [True, False])
def test_recovered_synthesis_includes_fitted_inputs(tmp_path, older):
    from app.ai.background.l2_memory import check_model_holders
    if not all(path and path.is_file() for path in (b.SETTINGS.next_l1_model_path, b.SETTINGS.next_l2_model_path)):
        pytest.skip('requires both local vocabularies')
    pytest.importorskip('llama_cpp')
    for name, path in b.SETTINGS.model_files():
        check_model_holders(path, name=name)
    token = b.TurnCancellationOwner().begin(uuid4())
    profile = uuid4()
    task = 'Recheck Juniper workshop rooms against the earlier budget, the fee and the seating requirements.'
    local = 'Juniper workshop rooms require an additional permit of $4.'
    later = 'Correction. The permit is now $8.'
    answer = 'Neither option qualifies.'
    with b.JSONContinuityStore(tmp_path, profile) as store, ExitStack() as cleanup:
        a, target = store.create_session(), store.create_session()
        f.juniper(store, a, conflict=True)
        if older:
            f.append(store, target, local, 'Acknowledged.')
        for i in range(10):
            f.append(store, target, f'Notes {i}.', 'OK.')
        session = store.get_session(target.conversation_id)
        front, back = InferenceScheduler(), InferenceScheduler()
        cleanup.callback(front.shutdown)
        cleanup.callback(back.shutdown)
        with b.vocabulary('L1') as model:
            engine = b.InteractionModel(model, decision_protocol='spoken')
            host = b.ConversationHost(profile, target.conversation_id, engine, front, object(), store=store,
                                      background_scheduler=back, asynchronous_delegation=True)
            assembly = f.prepare(store, session, task, token)
            host.last_context_assembly = assembly
            request = b.InteractionRequest(target.conversation_id, token.turn_id, task, assembly.context, 'decision')
            first, _ = engine._assemble(request, request.context.snapshot.recent)
            authorized = host._authorize_task(DelegateDecision(None, ('u0',)), request, token).request
        job = replace(authorized, delivery_turn_id=None, source_turn_id=token.turn_id, detached=DetachedBinding(
            host.runtime_epoch, sha256(task.encode()).hexdigest(), authorized.reasoning_context.sources))
        store.append_turn(target.conversation_id, f.HistoryEntry(token.turn_id, 'user', task, attribution=request.source),
                          f.HistoryEntry(token.turn_id, 'assistant', 'Accepted.'))
        context = check_reasoning_context(store, b.JSONMemoryStore(store), job, token)
        with b.vocabulary('L2') as model:
            prompt, fitted = b._fit_automatic_finding(model, job, b.BackgroundLimits(max_output_tokens=256, max_seconds=120),
                context, deliberate=True, bounded_reasoning=True, cancellation=token)
            assert prompt.reasoning_tokens == 1024 and json.loads(prompt.messages[-1].content)['task'] == task
        required = (local if older else f.PUBLIC, f.LIMIT, f.OFFERS, f.FEE)
        assert f.PUBLIC in first.text
        assert (f.PUBLIC in prompt.text) == (not older)
        assert all(x in first.text and x in prompt.text for x in required)
        finding = b.ContextRecord(answer, (*required_finding_sources(job), *fitted.sources))
        payload = DelegationResult(token.turn_id, target.conversation_id, token.turn_id, 'completed', (finding,))
        archive_finding(store, job, validated_finding(job, payload, 2048), token)
        f.append(store, target, later, 'Understood.')
    with b.JSONContinuityStore(tmp_path, profile) as store, ExitStack() as cleanup, b.vocabulary('L1') as model:
        front, back = InferenceScheduler(), InferenceScheduler()
        cleanup.callback(front.shutdown)
        cleanup.callback(back.shutdown)
        engine = b.InteractionModel(model, decision_protocol='spoken')
        host = b.ConversationHost(profile, target.conversation_id, engine, front, object(), store=store,
                                  background_scheduler=back, asynchronous_delegation=True)
        host.restore_task_findings(host.session)
        assert host.status(job.request_id).request.detached.context_sources == fitted.sources

        def stream(prompt, *, cancellation):
            yield 'Synthetic continuation.'

        model.stream = stream
        host.deliver_continuation(host.session, TaskReference(job.request_id, host.runtime_epoch),
                                  b.TurnCancellationOwner().begin(uuid4()))
        rendered = engine.last_prompt
        print('tokens', len(first.tokens), len(prompt.tokens), len(rendered.tokens), 'bound', len(fitted.sources),
              'occurrences', [rendered.text.count(x) for x in required])
        assert rendered.max_tokens == 384 and len(rendered.tokens) <= 4096 - 384
        assert all(x in rendered.text for x in (task, later, answer))
        assert all(rendered.text.count(x) == 1 for x in required)
        assert 'unverified model analysis' in rendered.text
    with b.JSONContinuityStore(tmp_path, profile) as store:
        assert not f.recover_findings(store, store.get_session(target.conversation_id), uuid4())
        with store._locked():
            assert list(store._load(target.conversation_id)[0]['continuations']) == [str(job.request_id)]


def test_pressure_preserves_approved_limit(tmp_path):
    case = b.Case('limit', 'Compare Alpine rental prices against the Alpine rental budget.',
                  quotes=('Alpine rental budget is 55 credits.',),
                  history=('Alpine rental prices: ' + 'x ' * 473 + ' ends here.',))
    token = b.TurnCancellationOwner().begin(uuid4())
    with b.JSONContinuityStore(tmp_path, uuid4()) as store:
        s = b.seed(store, case, token)
        ev = f.select(store, s, case.query, token, 'L2')[1]
        assert not ev.recent and ev.memories[0].record.text == case.quotes[0]


def test_replaced_span_keeps_dialogue_without_poisoning_publication(tmp_path):
    from scripts.evaluate_step7s5g3 import DEV, seed

    token = b.TurnCancellationOwner().begin(uuid4())
    name, kind, query, data, *_ = next(row for row in DEV if row[0] == 'mixed')
    with b.JSONContinuityStore(tmp_path, uuid4()) as store:
        s = seed(store, name, kind, data, token)
        request, worker = f.select(store, s, query, token, 'L2')
        assert data[1] in request.context.snapshot.recent[0].text
        assert not worker.recent and [m.record.text for m in worker.memories] == [data[2]]
        job = f.publish(store, s, query, 'The current paint is umber.', worker, deliver=False)
        restored, = f.recover_findings(store, s, uuid4())
        assert restored[0].reasoning_context == worker and restored[0].turn_id == job.turn_id


def test_over_window_ancestor_is_not_inferred(tmp_path):
    token = b.TurnCancellationOwner().begin(uuid4())
    with b.JSONContinuityStore(tmp_path, uuid4()) as store:
        root, child, target = (store.create_session() for _ in range(3))
        f.publish(store, root, *f.PIPE)
        evidence = f.select(store, child, f.PIPE[0], token, 'L2')[1]
        task = 'Determine Shore transport costs.'
        job = f.publish(store, child, task, 'Transport costs $30.', evidence)
        assert f.select(store, target, task, token, 'L2')[1].analysis.task_id == job.turn_id
        for i in range(63):
            f.publish(store, root, f'Review parcel {i}.', 'Parcel arrived.')
        assert f.select(store, target, str(job.turn_id), token, 'L2')[1].analysis is None


def test_visible_dialogue_and_omitted_candidates_are_not_replayed(tmp_path):
    from app.ai.conversation.context import compact_background
    from app.ai.contracts import AttachedResult, DeliveryClaim, ReasoningContext
    from datetime import datetime, timezone

    token = b.TurnCancellationOwner().begin(uuid4())
    with b.JSONContinuityStore(tmp_path, uuid4()) as store:
        case = b.Case('echo', 'Compare Scarlet cargo options.',
                      history=('Scarlet cargo minimum 12.', 'Scarlet cargo maximum 45.'))
        s = b.seed(store, case, token)
        request, worker = f.select(store, s, case.query, token, 'L2')
        assert len(worker.recent) == 4
        job = f.publish(store, s, case.query, 'Both fit.', worker, deliver=False)
        now = datetime.now(timezone.utc)
        claim = DeliveryClaim(TaskReference(job.turn_id, job.detached.runtime_epoch), uuid4(), s.profile_id,
                              s.conversation_id, s.created_at, uuid4(), s.revision+1, job.detached.source_sha256,
                              sha256(b'Both fit.').hexdigest())
        subset = ReasoningContext(recent=worker.recent[:2])
        finding = b.ContextRecord('Both fit.', (*required_finding_sources(job), *subset.sources))
        result = DelegationResult(job.turn_id, s.conversation_id, job.turn_id, 'completed', (finding,))
        attachment = AttachedResult(job.turn_id, s.profile_id, job, result, now, now, claim.target_turn_id, claim)
        full = request.context.snapshot
        for snapshot in (full, replace(full, recent=())):
            message, _ = compact_background((attachment,), (), snapshot)
            assert ('minimum 12' in message.content) == (not snapshot.recent)
            assert 'maximum 45' not in message.content



def test_retry_evidence_is_separate_from_execution_authority(tmp_path):
    from app.ai.contracts import TaskStatus
    from app.ai.provenance import SourceAttribution

    def acknowledge(session, text):
        turn = uuid4()
        user = f.HistoryEntry(turn, 'user', text, attribution=SourceAttribution('user', f'{turn}:user'))
        store.append_turn(session.conversation_id, user, f.HistoryEntry(turn, 'assistant', 'Synthetic acknowledgment.'))
        return turn

    from app.ai.background.l2_memory import check_model_holders

    if not b.SETTINGS.next_l1_model_path or not b.SETTINGS.next_l1_model_path.is_file():
        pytest.skip('requires local Gemma vocabulary')
    pytest.importorskip('llama_cpp')
    check_model_holders(b.SETTINGS.next_l1_model_path, name='Gemma L1')
    with b.JSONContinuityStore(tmp_path, uuid4()) as store, b.vocabulary('L1') as model:
        engine = b.InteractionModel(model, decision_protocol='spoken')
        token = b.TurnCancellationOwner().begin(uuid4())
        for name in ('restated', 'brief', 'two', 'distant', 'withdrawn', 'consumed'):
            target = store.create_session()
            first = 'Compare Hawthorn cabin quotes of $15 and $21.'
            query = 'Please try that comparison again.'
            states = []
            if name in ('withdrawn', 'consumed'):
                job = f.publish(store, target, first, 'Saving is $6.')
                if name == 'withdrawn':
                    f.withdraw_finding(store, job)
                query = 'Please recheck the Hawthorn cabin quotes.'
            else:
                if name == 'distant':
                    first = 'Compare Hawthorn cabin quotes. ' + 'Full week including taxes. ' * 3 + 'Total $191.'
                if name == 'restated':
                    query += ' ' + first
                turn = acknowledge(target, first)
                states.append(TaskStatus('failed', first[:96], origin_turn=turn))
                if name == 'two':
                    other = 'Compare lake cabin prices.'
                    turn = acknowledge(target, other)
                    states.append(TaskStatus('cancelled', other, origin_turn=turn))
                if name == 'distant':
                    for i in range(10):
                        f.append(store, target, f'Note {i}', 'OK.')
            session = store.get_session(target.conversation_id)
            request, _ = f.select(store, session, query, token, 'L1')
            request = replace(request, context=replace(request.context, task_statuses=tuple(states)))
            prompt, _ = engine._assemble(request, request.context.snapshot.recent)
            assert query in prompt.text and 'Synthetic acknowledgment.' not in prompt.text
            assert all(s.label in prompt.text and s.state in prompt.text for s in states)
            assert ('Saving is $6.' in prompt.text) == (name == 'consumed')
            assert '$191' not in prompt.text and not f.recover_findings(store, session, uuid4())
            print('retry', name, len(prompt.tokens), len(states))
