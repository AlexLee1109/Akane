"""Exercise actual companion admission and JSON storage with controlled inference."""
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
from threading import Event, Thread
from uuid import UUID, uuid4

import pytest

from app.ai.reasoning.tasks import TaskState
from app.ai.reasoning.findings import AUTOMATIC_FINDING_SCHEMA
from app.ai.reasoning.scheduler import InferenceScheduler
from app.ai.contracts import ContextRecord, ContextSnapshot, DelegationRequest, DelegationResult, DetachedBinding, HistoryEntry
from app.ai.continuity.context import ContextAssembler
from app.ai.continuity.task_findings import recover_findings
from app.ai.conversation.cancellation import CancellationToken
from app.ai.conversation.decisions import INTENT_ONLY_SCHEMA
from app.ai.conversation.model import PreparedPrompt
from app.ai.reasoning.reasoning import DetachedExecutor
from app.ai.provenance import SourceAttribution
from app.companion import next_adapter


class Model:
    context_size = 4096

    def __init__(self, path, role):
        self.model_path = path
        self.architecture = 'gemma4' if role == 'l1' else 'qwen35'
        self.deliveries = []
        self.before_reply = lambda cancellation: None
        self.before_delivery = lambda cancellation: None
        self.delegate = False

    def prepare(self, messages, *, max_tokens):
        return PreparedPrompt(messages, '\n'.join(message.content for message in messages), (1,) * 40, max_tokens)

    def stream(self, prompt, *, cancellation):
        if prompt.json_schema == AUTOMATIC_FINDING_SCHEMA:
            yield json.dumps({'text': 'The total is nine.'})
            return
        if self.delegate and prompt.json_schema == INTENT_ONLY_SCHEMA:
            yield json.dumps({'mode': 'delegate', 'context_refs': ['u0']})
            return
        if 'The application is ready to deliver' in prompt.text:
            self.deliveries.append(prompt)
            self.before_delivery(cancellation)
            response = 'The verified fixture total is nine.'
        else:
            self.before_reply(cancellation)
            response = 'Foreground fixture reply.'
        cancellation.raise_if_cancelled()
        yield json.dumps({'mode': 'reply', 'text': response}) if prompt.json_schema else response

    def close(self):
        pass


@pytest.fixture
def companion(tmp_path, monkeypatch):
    l1, l2 = tmp_path / 'gemma.gguf', tmp_path / 'qwen.gguf'
    l1.touch()
    l2.touch()
    monkeypatch.setenv('AKANE_NEXT_DATA_DIR', str(tmp_path / 'store'))
    monkeypatch.setattr(next_adapter, 'SETTINGS', replace(next_adapter.SETTINGS, next_runtime='independent',
        next_auto_delegation=True, next_async_delegation=True, next_l2_lazy_load=False,
        next_l1_model_path=l1, next_l2_model_path=l2))
    monkeypatch.setattr(next_adapter, 'NativeModel', Model)
    monkeypatch.setattr('app.core.config.gguf_architecture', lambda path: 'gemma4' if path == l1 else 'qwen35')

    def open_runtime(startup, path, *, role, **options):
        scheduler = InferenceScheduler()
        startup.callback(scheduler.shutdown)
        model = Model(path, role)
        startup.callback(model.close)
        return next_adapter._ModelRuntime(model, scheduler)

    monkeypatch.setattr(next_adapter, '_open_runtime', open_runtime)

    def start():
        app = next_adapter.NextCompanion()
        app.start()
        return app

    return start


def seed_job(app, key='popup', *, invalid=False, status='completed'):
    session = app._session(key)
    turn = uuid4()
    task = 'Compare the fixture options and calculate the total.'
    user = SourceAttribution('user', f'{turn}:user')
    app._store.append_turn(session.conversation_id, HistoryEntry(turn, 'user', task, attribution=user),
                          HistoryEntry(turn, 'assistant', 'Acknowledged fixture task.'),
                          expected_created_at=session.created_at, expected_revision=session.revision)
    request = DelegationRequest(turn, session.conversation_id, turn, task,
        ContextSnapshot(session.conversation_id, session.revision, profile_id=session.profile_id),
        source_turn_id=turn, source_context=(ContextRecord(task, (user,)),), session_created_at=session.created_at,
        detached=DetachedBinding(app._host.runtime_epoch, sha256(task.encode()).hexdigest()))

    class Worker:
        def execute(self, request, *, cancellation):
            if status != 'completed':
                return DelegationResult(turn, session.conversation_id, turn, status,
                                        error='Fixture analysis failed.' if status == 'failed' else None)
            source = SourceAttribution('l2', f'model-generated:{turn}')
            return DelegationResult(turn, session.conversation_id, turn, 'completed',
                                    (ContextRecord('The total is nine.', (source,) if invalid else (source, user)),))

    worker = DetachedExecutor(app._store, Worker(), 2048)
    job = app._scheduler.submit_background(session.profile_id, request, worker, budget_seconds=5,
                                          reserve=True, commit_finding=worker.commit_finding)
    app._scheduler.publish_reserved(session.profile_id, job.job_id, queue_seconds=5)
    result = app._scheduler.wait_result(session.profile_id, job.job_id, timeout=3)
    assert result.status == (TaskState.FAILED if invalid else TaskState(status.upper()))
    return job.job_id


def wait_for(app, predicate):
    with app._lock:
        assert app._lock.wait_for(predicate, timeout=4)


def test_controlled_delegation_runs_worker_and_delivers_without_another_request(companion):
    with closing(companion()) as app:
        app._native_model.delegate = True
        text = 'Compare the fixture workshop supplies, calculate the available units, and explain the total.'
        active = app.reserve('popup', 'work', include_messages=False, text=text)
        accepted = app.run_turn(active, text, skip_memory=False, on_delta=lambda _: None)
        assert accepted['outcome'] == 'completed' and accepted['inference']['route'] == 'delegated'
        wait_for(app, lambda: len(app.messages()) == 3)
        assert [row['role'] for row in app.messages()] == ['user', 'assistant', 'assistant']
        assert app.messages()[-1]['content'] == 'The verified fixture total is nine.'
        assert app._native_model.deliveries[0].max_tokens == 384


@pytest.mark.parametrize('scope', ['same', 'new_support', 'newer_exchange', 'other_session'])
def test_exact_pending_repeat_uses_existing_status_within_its_source_scope(companion, scope):
    with closing(companion()) as app, app._scheduler.pause_background(
        cancellation=CancellationToken(uuid4(), Event()),
    ):
        model = app._native_model
        text = 'Check the fixture’s packing constraints and calculate the total.'

        def send(key, request_id, message, *, context_turn_id=None):
            active = app.reserve(key, request_id, include_messages=False, text=message,
                                 context_turn_id=context_turn_id)
            return app.run_turn(active, message, skip_memory=False, on_delta=lambda _: None)

        context_turn_id = None
        if scope == 'new_support':
            initial = send('popup', 'support', 'The red box is reserved for the later shift.')
            assert initial['outcome'] == 'completed'
            context_turn_id = UUID(app.messages('popup')[0]['id'])
        model.delegate = True
        accepted = send('popup', 'original', text)
        assert accepted['task']['status'] == 'queued'
        if scope == 'newer_exchange':
            model.delegate = False
            correction = send('popup', 'correction', 'The required minimum is now twelve.')
            assert correction['outcome'] == 'completed' and 'task' not in correction
            model.delegate = True

        key = 'other' if scope == 'other_session' else 'popup'
        repeat = send(key, 'repeat', text, context_turn_id=context_turn_id)
        assert repeat['outcome'] == 'completed'
        first_pass = app._host.delegation_status()['passes'][0]
        if scope == 'same':
            assert 'task' not in repeat and first_pass['mode'] == 'plain'
            context = app._host.last_request.context
            assert len(context.task_statuses) == 1 and context.task_statuses[0].repeats_request
            assert '"repeats_request":true' in app._host.interaction.last_prompt.text
            assert [receipt['task_id'] for receipt in app.list_tasks('popup')['tasks']] == [
                accepted['task']['task_id']]
        else:
            assert first_pass['mode'] == 'decision'
            assert repeat['task']['task_id'] != accepted['task']['task_id']


def test_idle_delivery_is_durable_assistant_only_and_does_not_cross_sessions(companion):
    with closing(companion()) as app:
        with app._lock:
            first = seed_job(app)
            second = seed_job(app, 'other')
            seed_job(app, 'malformed', invalid=True)
            seed_job(app, 'cancelled', status='cancelled')
            seed_job(app, 'failed', status='failed')
        wait_for(app, lambda: all(app.task(key, job)['status'] == 'consumed'
                                  for key, job in (('popup', first), ('other', second))))
        for key in ('popup', 'other'):
            transcript = app.snapshot(key)
            assert (transcript['revision'], transcript['version']) == (1, 2)
            assert [turn['role'] for turn in transcript['turns']] == ['user', 'assistant', 'assistant']
            assert transcript['turns'][-1]['content'] == 'The verified fixture total is nine.'
        with pytest.raises(next_adapter.JobNotFound):
            app.task('other', first)
        assert len(app.messages('malformed')) == 2
        assert len(app.messages('cancelled')) == len(app.messages('failed')) == 2
        assert not recover_findings(app._store, app._session('popup'), uuid4())
    with closing(companion()) as restarted:
        assert len(restarted.messages('popup')) == 3
        assert len(restarted.messages('other')) == 3
        assert len(restarted._native_model.deliveries) == 0
        for key in ('cancelled', 'failed', 'malformed'):
            assembly = ContextAssembler(restarted._store).assemble(restarted._session(key),
                use_summary=False, memory_ids=(), max_recent_turns=8, cancellation=CancellationToken(uuid4(), Event()),
                automatic=True, automatic_memory_exclusions=(), memory_query='Compare the fixture options and calculate the total.')
            # Identical tasks succeeded elsewhere. Failed origins can never supply the result.
            prior = assembly.context.l3_projection.analysis
            assert prior.task_id in {first, second} and prior.origin
            assert prior.finding.text == 'The total is nine.'
            assert not restarted.list_tasks(key)['tasks']


def test_delivery_waits_for_user_and_a_new_user_preempts_running_delivery(companion):
    with closing(companion()) as app:
        entered, release = Event(), Event()
        app._native_model.before_reply = lambda _: (entered.set(), release.wait(3))
        with app._lock:
            task = seed_job(app)
            foreground = app.reserve('popup', 'first-user', include_messages=False, text='Current user input.')
        reply = Thread(target=lambda: app.run_turn(foreground, 'Current user input.', skip_memory=False,
                                                   on_delta=lambda _: None))
        reply.start()
        assert entered.wait(2)
        assert app.task('popup', task)['status'] == 'ready'
        assert app._delivery is None
        delivering = Event()

        def wait_for_preemption(cancellation):
            delivering.set()
            assert cancellation._parent._signal.wait(3)
            cancellation.raise_if_cancelled()

        app._native_model.before_delivery = wait_for_preemption
        release.set()
        reply.join(3)
        assert not reply.is_alive()
        assert delivering.wait(2)
        wait_for(app, lambda: app._delivery is not None)
        assert app.list_tasks('popup')['worker']['delivering_task'] == str(task)
        active = app.reserve('popup', 'second-user', include_messages=False, text='New correction.')
        assert app.task('popup', task)['status'] == 'ready'
        app._native_model.before_delivery = lambda _: None
        result = app.run_turn(active, 'New correction.', skip_memory=False, on_delta=lambda _: None)
        assert result['outcome'] == 'completed'
        wait_for(app, lambda: app.task('popup', task)['status'] == 'consumed')
        history = app.messages()
        assert [entry['content'] for entry in history if entry['role'] == 'user'][-2:] == [
            'Current user input.', 'New correction.']
        assert len([entry for entry in history if entry['content'] == 'The verified fixture total is nine.']) == 1
        delivery_prompt = app._native_model.deliveries[-1]
        assert [message.content for message in delivery_prompt.messages if message.role == 'user'][-1] == 'New correction.'
        assert any(message.role == 'tool' and json.loads(message.content) == {'finding_delivery': True}
                   for message in delivery_prompt.messages)


def test_failed_delivery_is_recovered_after_restart_without_regenerating_committed_reply(companion):
    with closing(companion()) as app:
        def fail(_):
            raise RuntimeError('Fixture synthesis failed.')
        app._native_model.before_delivery = fail
        task = seed_job(app)
        wait_for(app, lambda: app.task('popup', task).get('delivery_error'))
        assert len(app.messages()) == 2
        assert len(recover_findings(app._store, app._session('popup'), uuid4())) == 1
    with closing(companion()) as restarted:
        wait_for(restarted, lambda: len(restarted.messages()) == 3)
        assert restarted.task('popup', task)['status'] == 'consumed'
        assert len(restarted._native_model.deliveries) == 1
    with closing(companion()) as restarted:
        assert len(restarted.messages()) == 3
        assert not restarted._native_model.deliveries


def test_ambiguous_continuation_write_and_replaced_session_cannot_duplicate_delivery(companion, monkeypatch):
    from app.ai.continuity import json_store

    publish = json_store._publish

    def unclear_commit(directory, name, data, cancellation):
        publish(directory, name, data, cancellation)
        if data.get('continuations'):
            raise OSError('Fixture interruption after durable publication.')

    with closing(companion()) as app:
        with app._lock:
            removed = seed_job(app, 'removed')
            app.reset('removed')
            monkeypatch.setattr(json_store, '_publish', unclear_commit)
            valid = seed_job(app)
        wait_for(app, lambda: app.task('popup', valid)['status'] == 'consumed')
        assert app.messages('removed') == []
        with pytest.raises(next_adapter.JobNotFound):
            app.task('removed', removed)
        assert len(app.messages()) == 3
        assert len(app._native_model.deliveries) == 1


@pytest.mark.parametrize('prior', ['completed', 'failed', 'cancelled'])
def test_repeat_guard_distinguishes_available_work_from_terminal_failures(companion, prior):
    # Hold delivery until the second request has observed the real receipt.
    with closing(companion()) as app, app._lock:
        original = seed_job(app, status=prior)
        message = app.messages('popup')[0]['content']
        app._native_model.delegate = True
        with app._scheduler.pause_background(cancellation=CancellationToken(uuid4(), Event())):
            active = app.reserve('popup', 'retry', include_messages=False, text=message)
            response = app.run_turn(active, message, skip_memory=False, on_delta=lambda _: None)
            first = app._host.delegation_status()['passes'][0]
            assert response['outcome'] == 'completed'
            if prior == 'completed':
                assert first['mode'] == 'plain' and 'task' not in response
                assert app.task('popup', original)['status'] == 'ready'
                assert len(app.list_tasks('popup')['tasks']) == 1
            else:
                assert first['mode'] == 'decision'
                retry = UUID(response['task']['task_id'])
                assert retry != original and app.task('popup', original)['status'] == prior
                assert app.task('popup', retry, cancel=True)['status'] == 'cancelled'


def test_consumption_does_not_block_recall_but_explicit_withdrawal_survives_restart(companion):
    text = 'Compare the fixture workshop supplies, calculate the available units, and explain the total.'

    def analysis(app):
        return ContextAssembler(app._store).assemble(app._session('popup'), use_summary=False, memory_ids=(),
            max_recent_turns=8, cancellation=CancellationToken(uuid4(), Event()), automatic=True,
            automatic_memory_exclusions=(), memory_query=text).context.l3_projection.analysis

    with closing(companion()) as app:
        app._native_model.delegate = True
        active = app.reserve('popup', 'withdraw', include_messages=False, text=text)
        accepted = app.run_turn(active, text, skip_memory=False, on_delta=lambda _: None)
        job = UUID(accepted['task']['task_id'])
        wait_for(app, lambda: app.task('popup', job)['status'] == 'consumed')
        assert analysis(app).task_id == job
        app._scheduler.invalidate_result(app._host.profile_id, job)
        assert analysis(app) is None
    with closing(companion()) as app:
        assert not analysis(app) and not app.list_tasks('popup')['tasks']
        assert len(app.messages()) == 3


def test_continuation_retains_prior_dialogue_without_repeating_audit_ids(companion):
    with closing(companion()) as app:
        session = app._session('popup')
        for index in range(7):
            key = uuid4()
            app._store.append_turn(session.conversation_id, HistoryEntry(key, 'user', f'Constraint {index}.'),
                                   HistoryEntry(key, 'assistant', f'Response {index}.'))
        job = seed_job(app)
        wait_for(app, lambda: app.task('popup', job)['status'] == 'consumed')
        prompt, = app._native_model.deliveries
        assert 'history_metadata' not in prompt.text and prompt.max_tokens == 384
        assert str(job) in prompt.text and 'The total is nine.' in prompt.text
        assert all(f'Constraint {index}.' in prompt.text for index in range(7))


def test_continuation_keeps_original_task_and_later_correction_distinct(companion):
    with closing(companion()) as app:
        correction = 'Correction. The minimum is now twelve.'
        with app._lock:
            job = seed_job(app)
            session = app._session('popup')
            turn = uuid4()
            app._store.append_turn(session.conversation_id, HistoryEntry(turn, 'user', correction),
                                   HistoryEntry(turn, 'assistant', 'Understood.'))
        wait_for(app, lambda: app.task('popup', job)['status'] == 'consumed')
        prompt, = app._native_model.deliveries
        assert prompt.max_tokens == 384
        system = prompt.messages[0].content
        assert 'hard limits and later corrections' in system and 'missing' in system
        assert 'original user task' in system and 'external verification' in system
        assert [m.content for m in prompt.messages if m.role == 'user'][-1] == correction
        item, = json.loads(prompt.messages[-1].content)['items']
        assert item['supplied'][0]['text'] == 'Compare the fixture options and calculate the total.'
        assert item['findings'][0]['text'] == 'The total is nine.'
        assert item['findings'][0]['sources'][0]['owner'] == 'l2'
        assert not recover_findings(app._store, app._session('popup'), uuid4())


@pytest.mark.parametrize('corrected', [True, False])
def test_continuation_fits_real_template_under_history_pressure(companion, monkeypatch, corrected):
    from app.core.config import SETTINGS
    from app.ai.background.l2_memory import check_model_holders
    from scripts.evaluate_step7s5b import vocabulary

    if not SETTINGS.next_l1_model_path or not SETTINGS.next_l1_model_path.is_file():
        pytest.skip('requires local Gemma vocabulary')
    pytest.importorskip('llama_cpp')
    check_model_holders(SETTINGS.next_l1_model_path, name='L1')
    with vocabulary('L1') as model, closing(companion()) as app:
        monkeypatch.setattr(app._native_model, 'prepare', model.prepare)
        with app._lock:
            session = app._session('popup')
            for index in range(6):
                key = uuid4()
                app._store.append_turn(session.conversation_id, HistoryEntry(key, 'user', f'Old {index}.' + ' text' * 600),
                                       HistoryEntry(key, 'assistant', 'OK.'))
            job = seed_job(app)
            key = uuid4()
            correction = 'Correction. Use the new minimum of twelve.'
            if corrected:
                app._store.append_turn(session.conversation_id, HistoryEntry(key, 'user', correction),
                                       HistoryEntry(key, 'assistant', 'OK.'))
        wait_for(app, lambda: app.task('popup', job)['status'] == 'consumed')
        prompt, = app._native_model.deliveries
        assert len(prompt.tokens) + prompt.max_tokens <= 4096 and prompt.max_tokens == 384
        assert 'Old 0.' not in prompt.text and 'Old 5.' in prompt.text and 'history_metadata' not in prompt.text
        assert (correction in prompt.text) == corrected and 'The total is nine.' in prompt.text
        assert 'Compare the fixture options and calculate the total.' in prompt.text


def test_withdrawal_before_automatic_write_prevents_continuation_and_recovery(companion, monkeypatch):
    from app.ai.continuity.task_findings import withdraw_finding

    with closing(companion()) as app:
        commit = app._store.commit_continuation

        def revoke(claim, reply, cancellation):
            withdraw_finding(app._store, app._host.status(claim.task.task_id).request)
            return commit(claim, reply, cancellation)

        monkeypatch.setattr(app._store, 'commit_continuation', revoke)
        task = seed_job(app)
        wait_for(app, lambda: app.task('popup', task).get('delivery_error'))
        assert len(app.messages()) == 2
    with closing(companion()) as restarted:
        assert not recover_findings(restarted._store, restarted._session('popup'), uuid4())
        assert len(restarted.messages()) == 2 and not restarted._native_model.deliveries
