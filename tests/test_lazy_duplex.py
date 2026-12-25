"""Lazy model ownership through the actual scheduler, host, and local transport."""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread, current_thread
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import UUID, uuid4

from app.ai.memory.context import AutomaticContextPolicy
from app.ai.memory.maintenance import SEGMENT_SCHEMA
from app.ai.reasoning.tasks import TaskState
from app.ai.inference.resources import (
    UNIFIED_NATIVE_MEMORY, L2ResourceError, MemoryReading, check_memory, guard_sequential_work, guarded_l2_load,
)
from app.ai.reasoning.findings import AUTOMATIC_FINDING_SCHEMA, validated_finding
from app.ai.reasoning.scheduler import InferenceScheduler, JobConflict, JobNotFound
from app.ai.memory.findings import recover_findings
from app.ai.contracts import (
    ContextRecord, DelegationRequest, HistoryEntry, SourceAttribution, TaskReference, DelegateDecision,
)
from app.ai.inference.cancellation import GenerationCancelled, TurnCancellationOwner
from app.ai.conversation.routing import MODE_FIRST_FINAL_SCHEMA, INTENT_ONLY_SCHEMA
from app.ai.inference.model import GenerationMetrics, NativeProfile, _load_with_checkpoints
from app import config, server, session as session_runtime
from scripts.gguf_fixture import metadata_only_gguf
from scripts.native_memory_history import RECALIBRATED_MEMORY
from test_independent_runtime import Model, SOURCE


ACK = 'I’ll check the supplied options.'
FINDING = 'B has three seats at $18.'
NORMAL = MemoryReading(65, 1, 1000, 100)


class NativeAdmissionTests(unittest.TestCase):
    def test_model_file_and_reserve_must_fit_before_cold_load(self):
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / 'qwen.gguf'
            with model_path.open('wb') as handle:
                handle.truncate(5 * 2**30)
            reading = SimpleNamespace(available=35, pressure=1, swap_mib=659, pageout_mib=1919,
                                      available_vm_bytes=6 * 2**30)
            token = TurnCancellationOwner().begin(uuid4())
            with (patch('app.ai.inference.resources.check_model_holders'),
                  self.assertRaisesRegex(L2ResourceError, 'VM pool')):
                guarded_l2_load(lambda _: self.fail('Second model reached the native constructor.'),
                                token, Event().set, model_path=model_path, read=lambda: reading, quiet_seconds=0)

    def test_crossing_reserve_during_native_load_releases_model(self):
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / 'qwen.gguf'
            model_path.touch()
            entry = replace(NORMAL, available_vm_bytes=14 * 2**30)
            reading = iter((entry, entry, replace(entry, available_vm_bytes=4 * 2**30)))
            token = TurnCancellationOwner().begin(uuid4())
            released = Event()
            with (patch('app.ai.inference.resources.check_model_holders'),
                  self.assertRaisesRegex(L2ResourceError, 'VM pool')):
                guarded_l2_load(lambda _: SimpleNamespace(close=released.set), token, Event().set,
                                model_path=model_path, read=lambda: next(reading), quiet_seconds=0)
            self.assertTrue(released.is_set())

    def test_recalibrated_load_rechecks_headroom_before_context_allocation(self):
        policy = RECALIBRATED_MEMORY
        entry = replace(NORMAL, available=24, available_vm_bytes=7800 * 2**20)
        observed = iter((entry, entry, entry, replace(entry, available_vm_bytes=1792 * 2**20)))
        token = TurnCancellationOwner().begin(uuid4())
        released = Event()
        api = SimpleNamespace(llama_progress_callback=lambda callback: callback,
                              ggml_abort_callback=lambda callback=None: callback)

        class Binding:
            def __init__(self):
                self._stack = True
                self.model_params = SimpleNamespace()
                self._model = SimpleNamespace()
                raise AssertionError('Context allocation started after headroom crossed the pre-context floor.')

            def close(self):
                released.set()

        def construct(stop):
            return _load_with_checkpoints(Binding, api, stop)

        with self.assertRaisesRegex(L2ResourceError, '2147483648 bytes'):
            guarded_l2_load(construct, token, Event().set, read=lambda: next(observed), quiet_seconds=0,
                            interval=10, solo_floor=policy.gemma_entry_bytes, memory_policy=policy)
        self.assertTrue(released.is_set())

    def test_restoration_waits_for_reclaimed_memory_before_constructing(self):
        policy = UNIFIED_NATIVE_MEMORY
        normal = replace(NORMAL, available_vm_bytes=policy.gemma_entry_bytes)
        low = replace(normal, available_vm_bytes=policy.gemma_entry_bytes - 1)
        readings = iter((low, normal, normal))
        token = TurnCancellationOwner().begin(uuid4())
        ready = object()
        self.assertIs(guarded_l2_load(lambda _: ready, token, Event().set,
                                      read=lambda: next(readings), quiet_seconds=.01,
                                      allocation_bytes=policy.gemma_allocation_bytes, memory_policy=policy,
                                      wait_for_reclaim=True), ready)

    def test_recalibrated_policy_requires_confirmed_normal_pressure_and_valid_counters(self):
        policy = RECALIBRATED_MEMORY
        entry = replace(NORMAL, available=20, available_vm_bytes=policy.gemma_entry_bytes)
        policy.check(entry, entry, minimum_vm_bytes=policy.gemma_entry_bytes, entry=True)
        for reading in (replace(entry, pressure=0), replace(entry, pressure=2), replace(entry, available=19),
                        replace(entry, pageout_mib=entry.pageout_mib + 8.01),
                        replace(entry, pageout_mib=entry.pageout_mib - 0.01)):
            with self.subTest(reading=reading), self.assertRaises(L2ResourceError):
                policy.check(reading, entry, minimum_vm_bytes=policy.gemma_entry_bytes, entry=True)

    def test_recalibrated_running_limit_signals_resource_cancellation(self):
        baseline = replace(NORMAL, available=24, available_vm_bytes=1792 * 2**20)
        reading = baseline
        token = TurnCancellationOwner().begin(uuid4())
        with (self.assertRaises(GenerationCancelled) as interrupted,
              guard_sequential_work(token, read=lambda: reading, interval=0.001, memory_policy=RECALIBRATED_MEMORY)):
            reading = replace(baseline, swap_mib=baseline.swap_mib + 0.01)
            self.assertTrue(token._signal.wait(2))
        self.assertEqual(interrupted.exception.cause.origin, 'native_resource_guard')

    def test_resident_foreground_accepts_warning_and_existing_swap_with_one_initial_sample(self):
        policy = UNIFIED_NATIVE_MEMORY
        warning = replace(NORMAL, pressure=2, available_vm_bytes=policy.running_reserve_bytes)
        readings = iter((warning,))
        with guard_sequential_work(TurnCancellationOwner().begin(uuid4()), read=lambda: next(readings),
                                   interval=10, memory_policy=policy, foreground=True):
            pass
        with self.assertRaisesRegex(L2ResourceError, 'pressure level 2'):
            policy.check(warning, warning, entry=True)
        for unsafe, cause in ((replace(warning, pressure=4), 'pressure level 4'),
                              (replace(warning, swap_mib=warning.swap_mib + 33), 'swap increased'),
                              (replace(warning, pageout_mib=warning.pageout_mib + 33), 'pageouts increased')):
            with self.subTest(cause=cause), self.assertRaisesRegex(L2ResourceError, cause):
                policy.check(unsafe, warning, foreground=True)

    def test_resident_foreground_logs_critical_pressure_during_generation(self):
        reading = replace(NORMAL, pressure=2, available_vm_bytes=2 * 2**30)
        token = TurnCancellationOwner().begin(uuid4())
        with (self.assertLogs('app.ai.inference.resources', 'WARNING') as logs,
              self.assertRaises(GenerationCancelled),
              guard_sequential_work(token, read=lambda: reading, interval=.001,
                                    memory_policy=UNIFIED_NATIVE_MEMORY, foreground=True)):
            reading = replace(reading, pressure=4)
            self.assertTrue(token._signal.wait(1))
        self.assertEqual(token.cause.origin, 'native_resource_guard')
        self.assertTrue(any('Resident Gemma stopped' in row and 'pressure level 4' in row for row in logs.output))


class TrackedModel(Model):
    def prepare(self, messages, *, max_tokens, **options):
        return replace(super().prepare(messages, max_tokens=max_tokens), **options)

    def __init__(self, *args):
        super().__init__(*args)
        self.released = Event()

    def close(self):
        assert self.closed == 0
        super().close()
        self.released.set()


class SpokenModel(TrackedModel):
    supports_spoken_decisions = True
    spoken_token_grammar = 'test grammar'

    def stream_spoken(self, prompt, *, cancellation):
        self.last_metrics = GenerationMetrics(len(prompt.tokens), prompt.max_tokens, finish_reason='stop')
        text = next(message.content for message in reversed(prompt.messages) if message.role == 'user')
        if text in self.delegation_inputs:
            yield DelegateDecision(None, ('u0',))
        else:
            yield 'Direct fixture reply.'


class LazyDuplexTests(unittest.TestCase):
    def create(self, *, enabled=True, exclusive=False, memory_policy=None, overlap=False, concurrent=True, spoken=False,
               profiled=False):
        self.enterContext(patch.object(session_runtime.Application, '_deliver_ready', lambda companion: None))
        overlap = overlap or profiled
        exclusive = exclusive or overlap
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        l1, l2 = root / 'gemma.gguf', root / 'qwen.gguf'
        if profiled:
            l1, l2 = root / config._GEMMA_PATH, root / config._QWEN_PATH
            l1.parent.mkdir()
        l1.write_bytes(metadata_only_gguf('gemma4'))
        l2.write_bytes(metadata_only_gguf('qwen35'))
        self.calls, self.models, self.attempts, self.admissions = [], [], [], []
        self.now = 0.0
        self.loader = lambda _stop: None
        self.read = lambda: replace(NORMAL, available_vm_bytes=12 * 2**30) if exclusive else NORMAL
        self.resource_clock = monotonic
        self.worker = lambda _: json.dumps({'text': FINDING})
        self.delegation_inputs = {SOURCE}

        def factory(path, *, context_size, load_cancelled=None, profile=None, turns=None):
            assert turns is None
            assert (profile is not None) == profiled
            role = 'gemma4' if path == l1 else 'qwen35'
            if exclusive:
                assert all(model.closed for model in self.models if not overlap or model.architecture == role)
            self.attempts.append(role)
            if role == 'qwen35':
                self.loader(load_cancelled)
            cls = SpokenModel if spoken and role == 'gemma4' else TrackedModel
            model = cls(path, context_size, role, self.calls)
            model.delegation_inputs = self.delegation_inputs
            self.models.append(model)
            if role == 'gemma4':
                model.responses.update({INTENT_ONLY_SCHEMA: '{"mode":"delegate","context_refs":["u0"]}',
                    MODE_FIRST_FINAL_SCHEMA: json.dumps({'mode': 'reply', 'text': ACK}), None: 'Direct fixture reply.'})
            else:
                model.responses.update({AUTOMATIC_FINDING_SCHEMA: lambda token: self.worker(token),
                    SEGMENT_SCHEMA: '{"text":"The user described fictional supplies and no purchase."}'})
            return model

        def guard(launch, token, abort, *, model_path, **options):
            if exclusive:
                assert options['memory_policy'] is (memory_policy or UNIFIED_NATIVE_MEMORY)
                self.admissions.append((model_path, options['allocation_bytes'], options['wait_for_reclaim']))
                return guarded_l2_load(launch, token, abort, model_path=model_path, read=lambda: self.read(),
                                       quiet_seconds=.02, interval=.01, **options)
            assert model_path == l2
            return guarded_l2_load(launch, token, abort, read=lambda: self.read(), clock=lambda: self.resource_clock(),
                                   quiet_seconds=0, interval=0.01)

        factory.requires_exclusive_local_memory = exclusive
        factory.supports_independent_overlap = overlap and not profiled
        if profiled:
            def resolve(role, path, context, outputs, *, embedding='auto'):
                return NativeProfile(embedding, embedding, 'qualified', (), outputs, outputs)
            factory.native_profile = resolve
            self.enterContext(patch.object(session_runtime.resources, 'calibrated_host', return_value=True))
            self.holders = self.enterContext(patch.object(session_runtime.resources, 'check_resident_holder'))
        settings = replace(session_runtime.SETTINGS, next_runtime='independent', next_l2_lazy_load=True,
            next_auto_delegation=enabled, next_async_delegation=enabled, next_l1_model_path=l1,
            next_l2_model_path=l2, next_l1_context_size=4096, next_l2_context_size=2048, next_l2_idle_unload_seconds=60,
            next_l2_concurrent=concurrent, project_root=root)
        with ExitStack() as startup:
            patches = self.enterContext(ExitStack()) if exclusive else startup
            for patcher in (patch.object(session_runtime, 'SETTINGS', settings),
                            patch.object(session_runtime, 'NativeModel', factory),
                            patch.object(session_runtime, 'guarded_l2_load', guard),
                            patch.object(session_runtime, 'InferenceScheduler',
                                         lambda **kw: InferenceScheduler(clock=lambda: self.now, **kw))):
                patches.enter_context(patcher)
            if exclusive:
                self.clear = patches.enter_context(patch('app.ai.inference.resources.check_model_holders'))
                patches.enter_context(patch.object(session_runtime, 'local_native_memory', return_value=UNIFIED_NATIVE_MEMORY))
                patches.enter_context(patch.object(session_runtime.resources, 'mac_memory', lambda: self.read()))
                patches.enter_context(patch.object(session_runtime.resources, 'guard_sequential_work',
                    lambda token, **options: guard_sequential_work(token, interval=.01, **options)))
            self.companion = session_runtime.Application(policy=AutomaticContextPolicy(
                segment_exchanges=4, advanced_memory=spoken, periodic_interval_seconds=None),
                native_memory_policy=memory_policy)
            self.companion.root = root / 'state'
            self.addCleanup(self.companion.close)
            self.companion.start()
        self.scheduler = self.companion._l2.scheduler
        self.gemma = self.models[0]

    def status(self):
        return self.companion.runtime_status()['l2']

    def turn(self, request_id='analysis', message=SOURCE, *, session='popup', selection=None, skip_memory=False):
        active = self.companion.reserve(session, request_id, include_messages=True, text=message, use_task=selection)
        return self.companion.run_turn(active, message, skip_memory=skip_memory, on_delta=lambda _: None)

    def finish(self, task_id):
        return self.scheduler.wait_result(session_runtime._PROFILE_ID, task_id, timeout=3)

    def expire_idle(self, model):
        with self.scheduler._condition:
            self.assertTrue(self.scheduler._condition.wait_for(lambda: self.scheduler._idle_until is not None, 0.5))
            self.now = self.scheduler._idle_until
            self.scheduler._condition.notify_all()
        self.assertTrue(model.released.wait(2))
        with self.scheduler._condition:
            self.assertTrue(self.scheduler._condition.wait_for(lambda: not self.scheduler._evicting, 2))

    def held_load(self):
        entered, resume = Event(), Event()
        self.addCleanup(resume.set)

        def load(stop):
            entered.set()
            if not resume.wait(4):
                raise RuntimeError('Fixture did not release the load.')
            if stop():
                raise RuntimeError('Constructor observed cancellation.')

        self.loader = load
        return entered, resume

    def test_idle_start_conversation_and_polling_use_gemma_only(self):
        self.create()
        self.assertTrue(self.companion.ready)
        self.assertEqual(self.status()['lifecycle_state'], 'unloaded')
        self.assertFalse(self.status()['loaded'])
        self.assertEqual(self.turn('hello', 'Hello.')['reply'], 'Direct fixture reply.')
        self.assertEqual(self.companion.list_tasks('popup')['tasks'], [])
        self.assertEqual(self.companion.snapshot()['revision'], 1)
        self.assertEqual(self.attempts, ['gemma4'])

    def test_production_overlap_keeps_gemma_available_during_load_and_reasoning(self):
        self.create(overlap=True)
        entered, resume = self.held_load()
        reasoning, complete = Event(), Event()
        self.addCleanup(complete.set)

        def worker(token):
            reasoning.set()
            self.assertTrue(complete.wait(3))
            token.raise_if_cancelled()
            return json.dumps({'text': FINDING})

        self.worker = worker
        self.assertEqual(self.turn('hello', 'Hello.')['reply'], 'Direct fixture reply.')
        self.assertEqual(self.attempts, ['gemma4'])
        self.assertFalse(self.status()['loaded'])
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(entered.wait(2))
        self.assertEqual(self.turn('loading', 'Hi.')['outcome'], 'completed')
        self.assertEqual(self.companion.task('popup', task)['status'], 'loading')
        resume.set()
        self.assertTrue(reasoning.wait(2))
        self.assertEqual(self.turn('running', 'Hello again.')['outcome'], 'completed')
        self.assertIsNone(self.scheduler.get_result(session_runtime._PROFILE_ID, task))
        self.assertEqual(self.gemma.closed, 0)
        complete.set()
        self.assertEqual(self.finish(task).status, TaskState.COMPLETED)
        self.assertEqual([(allocation, reclaim) for _, allocation, reclaim in self.admissions],
                         [(UNIFIED_NATIVE_MEMORY.gemma_allocation_bytes, False),
                          (UNIFIED_NATIVE_MEMORY.qwen_allocation_bytes, False)])
        self.read = lambda: replace(NORMAL, available_vm_bytes=1792 * 2**20)
        self.assertEqual(self.turn('warm-chat', 'Still raining.')['outcome'], 'completed')
        self.worker = lambda _: json.dumps({'text': FINDING})
        next_task = UUID(self.turn('again')['task']['task_id'])
        self.assertEqual(self.finish(next_task).status, TaskState.COMPLETED)
        self.assertEqual(self.attempts, ['gemma4', 'qwen35'])
        self.assertEqual(self.status()['warm_start_count'], 1)

    def test_experimental_progress_inside_reply_and_single_delivery(self):
        self.create(profiled=True)
        status = self.status()
        self.assertEqual(status['concurrency_state'], 'experimental_requested')
        self.assertTrue(status['experimental_allowed'])
        self.assertFalse(status['pair_qualified'] or status['cooperative'] or session_runtime._QUALIFIED_PAIRS)
        self.assertIsNot(self.scheduler, self.companion._l1.scheduler)
        began, reply, progressed, done = Event(), Event(), Event(), Event()
        self.addCleanup(done.set)
        self.addCleanup(reply.set)
        events = []

        def worker(token):
            events.append('q1')
            began.set()
            self.assertTrue(reply.wait(3))
            token.raise_if_cancelled()
            self.assertTrue(self.gemma.active and self.models[1].active)
            events.append('q2')
            progressed.set()
            self.assertTrue(done.wait(3))
            events.append('q3')
            return json.dumps({'text': FINDING})

        def chat(token):
            events.append('g1')
            reply.set()
            self.assertTrue(progressed.wait(2))
            token.raise_if_cancelled()
            events.append('g2')
            return 'Direct fixture reply.'

        self.worker = worker
        receipt = self.turn()['task']
        task = UUID(receipt['task_id'])
        self.assertTrue(began.wait(2))
        self.assertEqual(self.status()['concurrency_state'], 'both_resident')
        self.gemma.responses[None] = chat
        self.assertEqual(self.turn('chat', 'Hello again.')['outcome'], 'completed')
        done.set()
        self.assertEqual(self.finish(task).status, TaskState.COMPLETED)
        self.assertEqual(events, ['q1', 'g1', 'q2', 'g2', 'q3'])
        self.assertEqual(self.attempts, ['gemma4', 'qwen35'])
        self.holders.assert_called_with(self.gemma.model_path)
        self.assertEqual(self.companion._host.executor.last_prompt.reasoning_tokens, 1024)
        self.gemma.responses[MODE_FIRST_FINAL_SCHEMA] = json.dumps({'mode': 'reply', 'text': FINDING})
        reference = TaskReference(task, UUID(receipt['runtime_epoch']))
        delivered = self.turn('select', 'What did it find?', selection=reference)
        self.assertEqual(delivered['task']['status'], 'consumed')
        self.assertEqual(self.turn('select', 'What did it find?', selection=reference), delivered)
        with self.assertRaises(JobConflict):
            self.turn('again', 'Repeat.', selection=reference)
        self.companion.reset()
        self.assertEqual(self.companion.messages('popup'), [])
        self.clear.reset_mock()
        self.companion.close()
        self.clear.assert_any_call(self.models[1].model_path)
        self.assertEqual([m.closed for m in self.models], [1, 1])

    def test_experimental_holder_refusal_does_not_park_or_retry(self):
        self.create(profiled=True)
        self.holders.side_effect = L2ResourceError('Resident GGUF ownership is uncertain.')
        task = UUID(self.turn()['task']['task_id'])
        self.assertEqual(self.finish(task).status, TaskState.FAILED)
        self.assertEqual(self.status()['concurrency_state'], 'refused')
        self.assertIn('ownership', self.status()['concurrency_reason'])
        self.assertEqual(self.attempts, ['gemma4'])
        self.assertFalse(self.gemma.closed)

    def test_cooperative_foreground_commits_before_same_worker_resumes(self):
        self.create(overlap=True, spoken=True)
        turns = session_runtime.resources.DeviceTurns()
        self.enterContext(patch.object(session_runtime.resources, 'check_resident_holder'))
        self.companion._residency.adaptive = True
        self.companion._residency.turns = self.companion._l2.model.turns = turns
        events = []
        running, demand = Event(), Event()
        self.gemma.synchronize = lambda: events.append('foreground')
        original = turns.request

        def request(active):
            original(active)
            if active and running.is_set():
                demand.set()

        def worker(token):
            model = self.models[-1]
            model.synchronize = lambda: events.append('worker')
            running.set()
            assert demand.wait(2)
            turns.checkpoint(token, model.synchronize)
            events.append(self.companion.snapshot()['revision'])
            return json.dumps({'text': FINDING})

        turns.request = request
        self.worker = worker
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(running.wait(2))
        events.clear()
        self.assertEqual(self.turn('during', 'Hello.')['outcome'], 'completed')
        self.assertEqual(self.finish(task).status, TaskState.COMPLETED)
        self.assertEqual(events, ['worker', 'foreground', 2, 'worker'])
        self.assertEqual(self.attempts, ['gemma4', 'qwen35'])
        self.expire_idle(self.models[-1])
        self.assertTrue(self.companion.foreground_ready)

    def test_overlap_capacity_refusal_keeps_gemma_available(self):
        self.create(overlap=True)
        self.read = lambda: replace(NORMAL, available_vm_bytes=8 * 2**30)
        task = UUID(self.turn()['task']['task_id'])
        outcome = self.finish(task)
        self.assertEqual(outcome.status, TaskState.FAILED)
        self.assertIn('requires 9663676416 bytes', outcome.error)
        self.assertEqual(self.attempts, ['gemma4'])
        self.assertTrue(self.companion.foreground_ready)
        self.assertEqual(self.gemma.closed, 0)
        self.assertEqual(self.turn('after-refusal', 'Hello.')['outcome'], 'completed')

    def test_adaptive_cold_shortfall_uses_one_protected_handoff(self):
        self.create(profiled=True)
        self.read = lambda: replace(NORMAL, available_vm_bytes=(10 if self.gemma.closed else 8) * 2**30)
        task = UUID(self.turn()['task']['task_id'])
        self.assertEqual(self.finish(task).status, TaskState.COMPLETED)
        self.assertEqual(self.attempts, ['gemma4', 'qwen35', 'gemma4'])
        self.assertEqual(self.status()['last_lease_reason'], 'incremental_capacity')
        self.assertEqual(self.status()['concurrency_state'], 'protected_fallback')
        self.assertIn('9663676416', self.status()['concurrency_reason'])
        self.assertFalse(self.status()['loaded'])
        self.assertTrue(self.companion.foreground_ready)
        self.assertEqual([m.closed for m in self.models], [1, 1, 0])

    def test_adaptive_does_not_park_on_an_unsafe_cold_reading(self):
        self.create(overlap=True)
        self.companion._residency.adaptive = True
        for index, unsafe in enumerate((dict(pressure=2), dict(available=9), dict(pageout_mib=-1),
                                        dict(available_vm_bytes=1024 * 2**20))):
            self.read = lambda: replace(NORMAL, **dict({'available_vm_bytes': 8 * 2**30}, **unsafe))
            job = self.companion.submit_job('popup', f'Compare the options {index}.')
            self.assertEqual(self.finish(UUID(job['job_id'])).status, TaskState.FAILED)
        self.assertEqual(self.attempts, ['gemma4'])
        self.assertEqual(self.gemma.closed, 0)

    def test_adaptive_failure_after_load_starts_cannot_switch_to_protected(self):
        self.create(overlap=True)
        self.companion._residency.adaptive = True

        def fail(stop):
            raise session_runtime.resources.L2CapacityError('late capacity failure')

        self.loader = fail
        task = UUID(self.turn()['task']['task_id'])
        self.assertEqual(self.finish(task).status, TaskState.FAILED)
        self.assertEqual(self.attempts, ['gemma4', 'qwen35'])
        self.assertEqual(self.gemma.closed, 0)

    def test_deferred_cold_maintenance_keeps_capture_and_resumes_at_idle(self):
        self.create(exclusive=True, concurrent=False)
        host, store = self.companion._host, self.companion._store
        session = host.session.conversation_id
        for index in range(6):
            turn = uuid4()
            store.append_turn(session, HistoryEntry(turn, 'user', f'Original note {index}. ' * 14),
                              HistoryEntry(turn, 'assistant', 'Fictional detail remained unverified. ' * 7))
        compactor = host.automatic.compactor
        token = TurnCancellationOwner().begin(uuid4())
        with host._foreground_lease(token.turn_id, token):
            operation = compactor.start_segment(session, cancellation=token, max_exchanges=4)
            self.assertEqual(compactor.summaries.get_segments(session).frontier, 0)
            self.assertEqual(self.scheduler.get_job(store.profile_id, operation.job_id).status, TaskState.PENDING)
        with self.assertRaises(TimeoutError):
            self.scheduler.wait_result(store.profile_id, operation.job_id, timeout=.1)
        self.assertEqual(self.attempts, ['gemma4'])
        self.assertEqual(compactor.finish(operation).end, 4)
        self.assertEqual(compactor.summaries.get_segments(session).frontier, 4)
        self.assertEqual(self.attempts, ['gemma4', 'qwen35', 'gemma4'])

    def test_foreground_request_signals_a_parked_l2_to_restore_gemma(self):
        self.create(exclusive=True, concurrent=False)
        self.read = lambda: replace(NORMAL, available_vm_bytes=(8 if not self.gemma.closed else 10) * 2**30)
        entered, resume = self.held_load()
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(entered.wait(2))
        with self.assertRaises(session_runtime.ForegroundParked):
            self.turn('parked', 'Hello.')
        resume.set()
        result = self.finish(task)
        self.assertEqual(result.status, TaskState.CANCELLED)
        self.assertEqual(result.cancellation_cause.origin, 'foreground_preemption')
        self.assertTrue(self.companion.foreground_ready)
        self.assertEqual(self.turn('restored', 'Hello.')['outcome'], 'completed')

    def test_unsafe_host_pressure_leaves_gemma_resident(self):
        self.create(overlap=True)
        self.read = lambda: replace(NORMAL, pressure=2, available_vm_bytes=7 * 2**30)
        result = self.finish(UUID(self.companion.submit_job('popup', 'Compare the options.')['job_id']))
        self.assertEqual(result.status, TaskState.FAILED)
        self.assertEqual(self.attempts, ['gemma4'])
        self.assertTrue(self.companion.foreground_ready)
        self.assertEqual(self.turn('warning-chat', 'Hello.')['outcome'], 'completed')
        self.read = lambda: replace(NORMAL, pressure=4, available_vm_bytes=7 * 2**30)
        with self.assertLogs('app.ai.inference.resources', level='WARNING') as logs:
            self.assertEqual(self.turn('critical-chat', 'Hello.')['outcome'], 'failed')
        self.assertTrue(any('Resident Gemma rejected' in row and 'pressure level 4' in row for row in logs.output))
        self.read = lambda: replace(NORMAL, available_vm_bytes=7 * 2**30)
        self.assertEqual(self.turn('still-ready', 'Hello.')['outcome'], 'completed')

    def test_concurrent_pressure_stops_qwen_before_unload_and_keeps_foreground(self):
        self.create(profiled=True)
        working = Event()

        def worker(token):
            working.set()
            self.assertTrue(token._parent._signal.wait(2))
            self.assertFalse(self.models[-1].closed)
            token.raise_if_cancelled()

        self.worker = worker
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(working.wait(2))
        self.read = lambda: replace(NORMAL, available_vm_bytes=1280 * 2**20)
        result = self.finish(task)
        self.assertEqual(result.status, TaskState.CANCELLED)
        self.assertEqual(result.cancellation_cause.origin, 'native_resource_guard')
        self.assertEqual(self.status()['last_unload_reason'], 'resource_pressure')
        self.assertEqual(self.status()['concurrency_state'], 'resource_interruption')
        self.assertIn('VM pool', self.status()['concurrency_reason'])
        self.read = lambda: replace(NORMAL, available_vm_bytes=1792 * 2**20)
        self.assertEqual(self.turn('resume', 'Hello again.')['outcome'], 'completed')
        self.assertFalse(self.gemma.closed)

    def test_idle_qwen_eviction_reacts_to_pressure_without_a_new_turn(self):
        self.create(overlap=True)
        task = UUID(self.turn()['task']['task_id'])
        self.assertEqual(self.finish(task).status, TaskState.COMPLETED)
        self.read = lambda: replace(NORMAL, pressure=2, available_vm_bytes=7 * 2**30)
        self.assertTrue(self.models[-1].released.wait(3))
        self.assertFalse(self.gemma.closed)
        self.assertEqual(self.companion.task('popup', task)['status'], 'ready')

    def test_foreground_reclaims_idle_qwen_when_it_needs_headroom(self):
        self.create(overlap=True)
        task = UUID(self.turn()['task']['task_id'])
        self.assertEqual(self.finish(task).status, TaskState.COMPLETED)
        qwen = self.models[-1]
        self.read = lambda: replace(NORMAL, available_vm_bytes=(1800 if qwen.closed else 1300) * 2**20)
        result = self.turn('reclaim', 'Hello.')
        self.assertEqual(result['outcome'], 'completed')
        self.assertTrue(qwen.released.is_set())
        self.assertEqual(self.status()['last_unload_reason'], 'foreground_preemption')
        self.assertEqual(self.companion.task('popup', task)['status'], 'ready')

    def test_warning_foreground_replies_while_an_active_qwen_yields(self):
        self.create(overlap=True)
        working = Event()

        def worker(token):
            working.set()
            self.assertTrue(token._parent._signal.wait(2))
            token.raise_if_cancelled()

        self.worker = worker
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(working.wait(2))
        foreground = current_thread()
        self.read = lambda: replace(NORMAL, available_vm_bytes=7 * 2**30,
                                    pressure=2 if current_thread() is foreground else 1)
        self.assertEqual(self.turn('warning-reclaim', 'Hello.')['outcome'], 'completed')
        result = self.finish(task)
        self.assertEqual(result.cancellation_cause.origin, 'foreground_preemption')
        self.assertTrue(self.models[-1].released.wait(2))
        self.assertFalse(self.gemma.closed)

    def test_concurrent_loading_cancellation_does_not_close_gemma(self):
        self.create(profiled=True)
        entered, resume = self.held_load()
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(entered.wait(2))
        self.assertEqual(self.status()['concurrency_state'], 'waiting_for_admission')
        self.assertEqual(self.companion.task('popup', task, cancel=True)['status'], 'cancelling')
        self.assertEqual(self.turn('cancelled-load-chat', 'Hello.')['outcome'], 'completed')
        self.assertFalse(self.gemma.closed)
        self.assertIsNone(self.scheduler.get_result(session_runtime._PROFILE_ID, task))
        resume.set()
        self.assertEqual(self.finish(task).status, TaskState.CANCELLED)
        self.assertFalse(self.status()['loaded'])

    def test_concurrent_shutdown_waits_for_both_native_leases(self):
        self.create(profiled=True)
        worker_started, foreground_started, release = Event(), Event(), Event()
        self.addCleanup(release.set)

        def held(started):
            def generate(token):
                started.set()
                self.assertTrue(release.wait(4))
                token.raise_if_cancelled()
            return generate

        self.worker = held(worker_started)
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(worker_started.wait(2))
        self.gemma.responses[None] = held(foreground_started)
        results = []
        reply = Thread(target=lambda: results.append(self.turn('pending', 'Hello.')))
        reply.start()
        self.assertTrue(foreground_started.wait(2))
        self.companion.begin_shutdown()
        self.assertTrue(all(not model.closed for model in self.models))
        self.assertIsNone(self.scheduler.get_result(session_runtime._PROFILE_ID, task))
        release.set()
        reply.join(3)
        self.assertEqual(results[0]['outcome'], 'cancelled')
        self.companion.close()
        self.assertEqual(self.finish(task).status, TaskState.CANCELLED)
        self.assertEqual([model.closed for model in self.models], [1, 1])

    def test_concurrent_followup_projects_origin_dialogue_and_approved_recall(self):
        self.create(overlap=True, spoken=True)
        gallery = 'For the gallery, Birch room holds six paintings and Ash room holds four.'
        preference = 'For my gallery room I always require step-free access.'
        previous = self.turn('gallery', gallery)
        self.turn('unrelated', 'I put a cactus on my desk.')
        memory = self.turn('preference', preference, session='notes')
        memory_id = memory['messages'][-2]['id']
        approved, = self.companion.edit_memory(proposal={
            'session_id': 'notes', 'source_turn_id': memory_id, 'text': preference, 'confirmed': True,
        })
        self.turn('private', 'My private gallery room has a marble floor.', session='notes')
        followup = 'Which gallery room would you choose, given what we discussed?'
        self.delegation_inputs.add(followup)
        task = UUID(self.turn('followup', followup)['task']['task_id'])
        result = self.finish(task)
        self.assertEqual(result.status, TaskState.COMPLETED, result.error)
        request = self.scheduler.get_job(session_runtime._PROFILE_ID, task).request
        record = self.companion._recall_store.get(UUID(approved['id']))
        prompt = json.loads(self.companion._host.executor.last_prompt.messages[-1].content)
        self.assertEqual(prompt, {'task': followup, 'recent_dialogue': [
            {'speaker': 'user', 'text': gallery}, {'speaker': 'assistant', 'text': 'Direct fixture reply.'},
        ], 'approved_memories': [{'text': preference, 'framing': None,
                                  'stated_on': record.source.turn_created_at.date().isoformat()}]})
        self.assertEqual(request.reasoning_context.memories[0].memory_id, UUID(approved['id']))
        self.assertIn(previous['messages'][-2]['id'], request.reasoning_context.recent[0].sources[0].source_id)
        self.assertIn(memory_id, request.reasoning_context.memories[0].record.sources[0].source_id)
        recovered, = recover_findings(self.companion._store, self.companion._host.session, uuid4())
        self.assertEqual(validated_finding(recovered[0], recovered[1], 2048), result.payload.findings[0])
        archive, = self.companion.root.rglob('findings/*.json')
        self.assertNotIn(preference, archive.read_text())

    def test_revoked_approval_during_lazy_load_never_reaches_qwen(self):
        self.create(overlap=True, spoken=True)
        preference = 'For my gallery room I always require step-free access.'
        memory = self.turn('preference', preference, session='notes')
        approved, = self.companion.edit_memory(proposal={
            'session_id': 'notes', 'source_turn_id': memory['messages'][-2]['id'],
            'text': preference, 'confirmed': True,
        })
        entered, resume = self.held_load()
        followup = 'Compare the gallery room options with the access requirement I gave you.'
        self.delegation_inputs.add(followup)
        task = UUID(self.turn('work', followup)['task']['task_id'])
        self.assertTrue(entered.wait(2))
        self.companion.edit_memory(memory_id=approved['id'], delete=True)
        resume.set()
        result = self.finish(task)
        self.assertEqual(result.status, TaskState.FAILED)
        self.assertIn('Approved reasoning context changed', result.error)
        self.assertIsNone(self.companion._host.executor.last_prompt)
        self.assertEqual(self.turn('still-ready', 'Hello.')['outcome'], 'completed')

    def test_skip_memory_keeps_recalled_evidence_out_of_worker_prompt(self):
        self.create(overlap=True, spoken=True)
        preference = 'For my gallery room I always require step-free access.'
        memory = self.turn('preference', preference, session='notes')
        self.companion.edit_memory(proposal={
            'session_id': 'notes', 'source_turn_id': memory['messages'][-2]['id'],
            'text': preference, 'confirmed': True,
        })
        followup = 'Compare the gallery room options with the access requirement I gave you.'
        self.delegation_inputs.add(followup)
        task = UUID(self.turn('work', followup, skip_memory=True)['task']['task_id'])
        result = self.finish(task)
        self.assertEqual(result.status, TaskState.COMPLETED, result.error)
        prompt = json.loads(self.companion._host.executor.last_prompt.messages[-1].content)
        self.assertEqual(prompt, {'task': followup})

    def test_invalid_automatic_source_is_rejected_before_cold_loading(self):
        self.create()
        turn = uuid4()
        host = self.companion._host
        unauthorized = DelegationRequest(turn, host.session.conversation_id, turn, 'Read the source.',
            delivery_turn_id=turn, source_context=(ContextRecord('L3 text', (SourceAttribution('l3', 'summary'),)),))
        job = self.scheduler.submit_background(host.profile_id, unauthorized, host.executor)

        self.assertEqual(self.finish(job.job_id).status, TaskState.FAILED)
        self.assertEqual(self.status()['cold_start_count'], 0)
        self.assertEqual(self.attempts, ['gemma4'])

    def test_queued_tasks_share_one_cold_start_and_warm_reuse_then_evict_and_reload(self):
        self.create()
        entered, resume = self.held_load()
        first = self.turn()
        task = UUID(first['task']['task_id'])
        self.assertTrue(entered.wait(2))
        self.assertEqual((first['reply'], first['revision']), (ACK, 1))
        self.assertEqual(self.companion.task('popup', task)['status'], 'loading')
        manual = UUID(self.companion.submit_job('popup', 'Compare the fictional options.')['job_id'])
        self.assertEqual((self.status()['active_jobs'], self.status()['pending_jobs']), (1, 1))
        self.assertEqual(self.attempts, ['gemma4', 'qwen35'])
        resume.set()
        self.assertEqual(self.finish(task).status, TaskState.COMPLETED)
        self.assertEqual(self.finish(manual).status, TaskState.COMPLETED)
        self.assertEqual((self.status()['cold_start_count'], self.status()['warm_start_count']), (1, 1))
        qwen = self.models[-1]
        self.expire_idle(qwen)
        self.assertEqual((self.status()['lifecycle_state'], self.status()['last_unload_reason']), ('unloaded', 'idle'))
        self.assertEqual(self.companion.snapshot()['revision'], 1)
        self.assertEqual(self.companion.task('popup', task)['status'], 'ready')
        replay = self.turn()
        self.assertEqual(replay['task']['task_id'], str(task))
        self.companion.select_session('other')
        with self.assertRaises(JobNotFound):
            self.companion.task('other', task)
        self.gemma.responses[MODE_FIRST_FINAL_SCHEMA] = json.dumps({'mode': 'reply', 'text': f'Here is the finding. {FINDING}'})
        selection = TaskReference(task, UUID(first['task']['runtime_epoch']))
        delivered = self.turn('later', 'What did the saved finding say?', selection=selection)
        self.assertEqual(delivered['task']['status'], 'consumed')
        self.assertIn(FINDING, self.calls[-1][1].text)
        self.assertEqual(self.turn('later', 'What did the saved finding say?', selection=selection), delivered)
        with self.assertRaises(JobConflict):
            self.turn('different', 'Repeat the saved finding.', selection=selection)
        self.assertEqual(self.attempts, ['gemma4', 'qwen35'])
        for cycle in range(2):
            accepted = self.turn(f'reload-{cycle}', SOURCE.replace('$20', f'${21 + cycle}'))
            self.assertEqual(self.finish(UUID(accepted['task']['task_id'])).status, TaskState.COMPLETED)
            self.expire_idle(self.models[-1])
        self.assertEqual([model.closed for model in self.models], [0, 1, 1, 1])

    def test_cancel_during_loading_leaves_lease_until_unwind_and_next_task_can_load(self):
        self.create()
        entered, resume = self.held_load()
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(entered.wait(2))
        self.assertEqual(self.companion.task('popup', task, cancel=True)['status'], 'cancelling')
        following = UUID(self.companion.submit_job('popup', 'A separate task.')['job_id'])
        self.assertIsNone(self.scheduler.get_result(session_runtime._PROFILE_ID, task))
        self.assertEqual(self.status()['pending_jobs'], 1)
        self.loader = lambda _stop: None
        resume.set()
        self.assertEqual(self.finish(task).status, TaskState.CANCELLED)
        self.assertEqual(self.finish(following).status, TaskState.COMPLETED)
        self.assertEqual(self.attempts, ['gemma4', 'qwen35', 'qwen35'])

    def test_unsafe_cold_admission_backs_off_without_constructing_qwen(self):
        self.create()
        self.read = lambda: replace(NORMAL, available=30)
        for name in ('first', 'second'):
            identifier = UUID(self.turn(name)['task']['task_id'])
            result = self.finish(identifier)
            self.assertEqual(result.status, TaskState.FAILED)
            self.assertIsNone(result.payload)
            status = self.companion.task('popup', identifier)
            self.assertEqual((status['status'], status['failure']), ('failed', 'l2_load'))
            self.assertEqual(status['execution'], {'backend': 'local', 'dispatched': True, 'inference_started': False})
        self.assertIn('31%', self.status()['last_load_failure'])
        self.assertEqual(self.status()['cold_start_count'], 1)
        self.assertEqual(self.companion.runtime_status()['background'], 'load_failed')
        self.assertEqual(self.attempts, ['gemma4'])
        self.assertEqual(self.turn('direct', 'Hello.')['outcome'], 'completed')

    def test_constructor_failure_is_bounded_private_and_does_not_close_l1(self):
        self.create()

        def fail(_stop):
            raise RuntimeError('a private local diagnostic')

        self.loader = fail
        for name in ('initial', 'backoff'):
            task_id = UUID(self.turn(name)['task']['task_id'])
            self.assertEqual(self.finish(task_id).status, TaskState.FAILED)
        self.assertEqual(self.status()['last_load_failure'], 'Qwen L2 initialization failed.')
        self.assertEqual(self.attempts, ['gemma4', 'qwen35'])
        self.assertEqual(self.gemma.closed, 0)
        self.assertEqual(self.turn('later', 'Hello.')['outcome'], 'completed')

    def test_pressure_during_constructor_stops_without_a_finding(self):
        self.create()
        entered, resume = self.held_load()
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(entered.wait(2))
        self.read = lambda: replace(NORMAL, pressure=2)
        with self.scheduler._condition:
            self.assertTrue(self.scheduler._condition.wait_for(
                lambda: self.scheduler.get_job(session_runtime._PROFILE_ID, task).load_aborting, 2))
        self.assertEqual(self.companion.task('popup', task)['status'], 'cancelling')
        resume.set()
        result = self.finish(task)
        self.assertEqual(result.status, TaskState.FAILED)
        self.assertIsNone(result.payload)
        self.assertFalse(self.status()['loaded'])

    def test_cold_time_is_separate_and_a_queued_detached_job_can_expire(self):
        self.create()
        entered, resume = self.held_load()
        first = UUID(self.turn()['task']['task_id'])
        self.assertTrue(entered.wait(2))
        with patch.object(self.companion._host, '_overlap_safe', True):
            queued = UUID(self.turn('second', SOURCE.replace('$20', '$22'))['task']['task_id'])
        self.assertEqual(self.companion.task('popup', queued)['status'], 'queued')
        self.now = 25.0
        self.assertEqual(self.companion.task('popup', queued)['status'], 'failed')
        self.assertNotEqual(self.companion.task('popup', first)['status'], 'failed')
        resume.set()
        self.assertEqual(self.finish(first).status, TaskState.COMPLETED)
        self.assertEqual(self.attempts, ['gemma4', 'qwen35'])

    def test_sequential_finding_survives_old_deadline_and_is_archived_before_selection(self):
        self.create(exclusive=True)
        self.loader = lambda _: setattr(self, 'now', 30.0)

        def worker(token):
            self.now += 25.0
            token.raise_if_cancelled()
            return json.dumps({'text': FINDING})

        self.worker = worker
        receipt = self.turn()['task']
        task = UUID(receipt['task_id'])
        self.assertEqual(self.finish(task).status, TaskState.COMPLETED)
        self.assertTrue(self.companion.foreground_ready)
        self.assertEqual(self.attempts, ['gemma4', 'qwen35', 'gemma4'])
        self.assertEqual([model.closed for model in self.models], [1, 1, 0])
        self.assertEqual(self.companion.task('popup', task)['status'], 'ready')
        self.assertEqual(len(recover_findings(self.companion._store, self.companion._host.session, uuid4())), 1)
        current_gemma = self.models[-1]
        current_gemma.responses[MODE_FIRST_FINAL_SCHEMA] = json.dumps({'mode': 'reply', 'text': FINDING})
        reference = TaskReference(task, UUID(receipt['runtime_epoch']))
        delivered = self.turn('select', 'What did it find?', selection=reference)
        self.assertEqual(delivered['task']['status'], 'consumed')
        self.assertEqual(self.turn('select', 'What did it find?', selection=reference), delivered)
        with self.assertRaises(JobConflict):
            self.turn('again', 'What did it find?', selection=reference)

    def test_recalibrated_sequential_path_admits_restores_and_publishes_below_old_floors(self):
        self.create(exclusive=True, memory_policy=UNIFIED_NATIVE_MEMORY, concurrent=False)
        task = UUID(self.turn()['task']['task_id'])
        self.assertEqual(self.finish(task).status, TaskState.COMPLETED)
        self.assertEqual(self.attempts, ['gemma4', 'qwen35', 'gemma4'])
        self.assertEqual([model.closed for model in self.models], [1, 1, 0])
        self.assertTrue(self.companion.foreground_ready)
        self.assertEqual(self.companion.task('popup', task)['status'], 'ready')

    def test_sequential_resource_stop_defers_restore_and_discards_partial_work(self):
        from app.ai.memory.storage import JSONContinuityStore

        self.create(exclusive=True, concurrent=False, spoken=True)
        app = self.companion
        healthy = self.read

        def worker(token):
            self.read = lambda: replace(healthy(), pressure=2)
            self.assertTrue(token._parent._signal.wait(2))
            token.raise_if_cancelled()

        self.worker = worker
        task = UUID(self.turn()['task']['task_id'])
        result = self.finish(task)
        self.assertEqual(result.status, TaskState.CANCELLED)
        self.assertEqual(result.cancellation_cause.origin, 'native_resource_guard')
        self.assertIsNone(result.payload)
        self.assertEqual(app.task('popup', task)['failure'], 'l2_resources')
        self.assertEqual(app._residency.phase, 'restore_failed')
        self.assertEqual([m.closed for m in self.models], [1, 1])
        self.assertEqual(self.status()['active_jobs'], 0)
        self.assertFalse(self.status()['loaded'])
        with self.assertRaises(session_runtime.ForegroundParked):
            self.turn('too-soon', 'Hello.')
        self.read = healthy
        with patch.object(session_runtime.resources, 'monotonic', return_value=app._residency.retry_after + 1):
            self.assertEqual(self.turn('safe', 'Hello.')['outcome'], 'completed')
        self.assertTrue(app.foreground_ready)
        session = app._session('popup')
        app.close()
        with JSONContinuityStore(app.root, session.profile_id) as store:
            self.assertFalse(recover_findings(store, session, uuid4()))
            self.assertEqual(len(store.transcript(session.conversation_id)), 4)

    def test_default_metal_drain_holds_new_inference_during_cold_loading(self):
        self.create()
        entered, resume = self.held_load()
        first = UUID(self.turn()['task']['task_id'])
        self.assertTrue(entered.wait(2))
        waiting, responses = Event(), []
        pause = self.scheduler.pause_background

        @contextmanager
        def observed_pause(**options):
            waiting.set()
            with pause(**options):
                yield

        next_turn = Thread(target=lambda: responses.append(self.turn('new-chat', 'Hello again.')))
        with patch.object(self.scheduler, 'pause_background', observed_pause):
            next_turn.start()
            try:
                self.assertTrue(waiting.wait(2))
                self.assertEqual([family for family, _ in self.calls], ['gemma4', 'gemma4'])
                self.assertTrue(self.companion.ready)
            finally:
                resume.set()
                next_turn.join(3)
        self.assertFalse(next_turn.is_alive())
        self.assertEqual(self.finish(first).status, TaskState.COMPLETED)
        self.assertEqual(responses[0]['reply'], 'Direct fixture reply.')

    def test_deadline_aborts_constructor_without_releasing_the_lease_early(self):
        self.create()
        entered, resume = self.held_load()
        fake_now = [0.0]
        self.resource_clock = lambda: fake_now[0]
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(entered.wait(2))
        fake_now[0] = 21.0
        with self.scheduler._condition:
            self.assertTrue(self.scheduler._condition.wait_for(
                lambda: self.scheduler.get_job(session_runtime._PROFILE_ID, task).load_aborting, 2))
        self.assertIsNone(self.scheduler.get_result(session_runtime._PROFILE_ID, task))
        resume.set()
        result = self.finish(task)
        self.assertEqual(result.status, TaskState.FAILED)
        self.assertIn('deadline expired', result.error)

    def test_overlap_does_not_allow_foreground_to_cross_a_cold_constructor(self):
        self.create()
        entered, resume = self.held_load()
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(entered.wait(2))
        admitted, finished = Event(), Event()
        result = []
        pause = self.scheduler.pause_background

        @contextmanager
        def observe(*, cancellation):
            admitted.set()
            with pause(cancellation=cancellation, drain_active=False, drain_loading=True):
                yield

        def foreground():
            result.append(self.turn('foreground', 'Hi.'))
            finished.set()

        with patch.object(self.scheduler, 'pause_background', observe):
            thread = Thread(target=foreground)
            thread.start()
            try:
                self.assertTrue(admitted.wait(2))
                self.assertFalse(finished.wait(.15))
            finally:
                resume.set()
                thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result[0]['revision'], 2)
        self.assertEqual(self.finish(task).status, TaskState.COMPLETED)

    def test_l3_uses_the_same_lazy_owner_and_publishes_before_idle_eviction(self):
        self.create(enabled=False)
        host, store = self.companion._host, self.companion._store
        session = host.session.conversation_id
        for index in range(6):
            turn = uuid4()
            store.append_turn(session, HistoryEntry(turn, 'user', f'Original note {index}. ' * 14),
                              HistoryEntry(turn, 'assistant', 'Fictional detail remained unverified. ' * 7))
        compactor = host.automatic.compactor
        self.assertIs(compactor.model, self.companion._l2.model)
        operation = compactor.start_segment(session, cancellation=TurnCancellationOwner().begin(uuid4()), max_exchanges=4)
        published = compactor.finish(operation)
        self.assertEqual(published.end, 4)
        self.assertEqual(self.calls[-1][0], 'qwen35')
        self.expire_idle(self.models[-1])
        self.assertEqual(compactor.summaries.get_segments(session).frontier, 4)
        self.assertEqual(self.turn('recall', 'What did we discuss?')['outcome'], 'completed')
        self.assertIn('fictional supplies', self.calls[-1][1].text)
        self.assertEqual(self.attempts, ['gemma4', 'qwen35'])

    def test_shutdown_during_loading_waits_for_constructor_unwind(self):
        self.create()
        entered, resume = self.held_load()
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(entered.wait(2))
        closer = Thread(target=self.companion.close)
        closer.start()
        try:
            with self.scheduler._condition:
                self.assertTrue(self.scheduler._condition.wait_for(lambda: self.scheduler._stopping, 2))
            self.assertTrue(closer.is_alive())
            self.assertEqual(self.gemma.closed, 0)
            self.assertIsNone(self.scheduler.get_result(session_runtime._PROFILE_ID, task))
        finally:
            resume.set()
            closer.join(3)
        self.assertFalse(closer.is_alive())
        self.assertEqual(self.finish(task).status, TaskState.CANCELLED)
        self.assertEqual(self.gemma.closed, 1)

    def test_shutdown_during_reasoning_cancels_then_closes_once(self):
        self.create()
        working, resume = Event(), Event()

        def worker(token):
            working.set()
            if not resume.wait(4):
                raise RuntimeError('Fixture did not release generation.')
            token.raise_if_cancelled()
            return json.dumps({'text': FINDING})

        self.worker = worker
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(working.wait(2))
        self.assertEqual(self.companion.task('popup', task)['status'], 'running')
        qwen = self.models[-1]
        closer = Thread(target=self.companion.close)
        closer.start()
        try:
            with self.scheduler._condition:
                self.assertTrue(self.scheduler._condition.wait_for(lambda: self.scheduler._stopping, 2))
            self.assertTrue(closer.is_alive())
            self.assertEqual(qwen.closed, 0)
        finally:
            resume.set()
            closer.join(3)
        self.assertFalse(closer.is_alive())
        self.assertEqual(self.finish(task).status, TaskState.CANCELLED)
        self.assertEqual([model.closed for model in self.models], [1, 1])

    def test_new_work_waits_for_idle_native_teardown_before_loading(self):
        self.create()
        task = UUID(self.turn()['task']['task_id'])
        self.assertEqual(self.finish(task).status, TaskState.COMPLETED)
        qwen = self.models[-1]
        closing, release = Event(), Event()
        close = qwen.close

        def wait_to_close():
            closing.set()
            if not release.wait(3):
                raise TimeoutError('Fixture did not release eviction.')
            close()

        qwen.close = wait_to_close
        try:
            with self.scheduler._condition:
                self.assertTrue(self.scheduler._condition.wait_for(lambda: self.scheduler._idle_until is not None, 0.5))
                self.now = self.scheduler._idle_until
                self.scheduler._condition.notify_all()
            self.assertTrue(closing.wait(2))
            queued = UUID(self.companion.submit_job('popup', 'Read a different fixture.')['job_id'])
            self.assertEqual(self.status()['lifecycle_state'], 'unloading')
            self.assertEqual(self.status()['pending_jobs'], 1)
            self.assertEqual(self.attempts, ['gemma4', 'qwen35'])
        finally:
            release.set()
        self.assertEqual(self.finish(queued).status, TaskState.COMPLETED)
        self.assertEqual(qwen.closed, 1)
        self.assertEqual(self.attempts, ['gemma4', 'qwen35', 'qwen35'])


class LoadCheckpointTests(unittest.TestCase):
    def test_binding_progress_or_context_abort_unwinds_partial_allocation(self):
        for interrupted in ('weights', 'context', None):
            with self.subTest(interrupted=interrupted):
                flag, released, detached = Event(), [], []
                api = SimpleNamespace(llama_progress_callback=lambda callback: callback,
                    ggml_abort_callback=lambda callback=None: callback,
                    llama_set_abort_callback=lambda *_: detached.append(True))

                class Binding:
                    def __init__(self):
                        self._stack = True
                        self.model_params = SimpleNamespace()
                        self.context_params = SimpleNamespace()
                        if interrupted == 'weights':
                            flag.set()
                            if not self.model_params.progress_callback(0.5, None):
                                raise RuntimeError('Synthetic load aborted.')
                        self._model = SimpleNamespace()
                        if interrupted == 'context':
                            flag.set()
                            if self.context_params.abort_callback(None):
                                raise RuntimeError('Synthetic context aborted.')
                        self._ctx = SimpleNamespace(ctx=object())

                    def close(self):
                        released.append(True)

                if interrupted:
                    with self.assertRaisesRegex(RuntimeError, 'Synthetic .* aborted'):
                        _load_with_checkpoints(Binding, api, flag.is_set)
                    self.assertEqual((released, detached), ([True], []))
                else:
                    binding = _load_with_checkpoints(Binding, api, flag.is_set)
                    flag.set()
                    self.assertTrue(binding.model_params.progress_callback(1.0, None))
                    self.assertFalse(binding.context_params.abort_callback(None))
                    self.assertEqual((released, detached), ([], [True]))

    def test_swap_and_pageout_limits_accept_boundary_and_refuse_growth(self):
        check_memory(replace(NORMAL, swap_mib=1064, pageout_mib=228), NORMAL, floor=31, swap_limit=64)
        with self.assertRaisesRegex(L2ResourceError, 'swap'):
            check_memory(replace(NORMAL, swap_mib=1065), NORMAL, floor=31, swap_limit=64)
        with self.assertRaisesRegex(L2ResourceError, 'pageouts'):
            check_memory(replace(NORMAL, pageout_mib=229), NORMAL, floor=6, swap_limit=256)


def test_http_ack_and_health_are_available_while_lazy_qwen_is_loading(monkeypatch):
    from companion_http import http, listener, read, assert_voiced_reply, voiced_transport

    monkeypatch.setattr(server, 'SETTINGS', replace(server.SETTINGS, server_api_token='isolated-test-credential'))
    case = LazyDuplexTests()
    case.create()
    entered, resume = case.held_load()
    try:
        with voiced_transport(), listener(case.companion) as url:
            initial = read(url, '/health')
            assert initial['status'] == 'ok' and not initial['inference']['l2']['loaded']
            with http(url, '/api/chat/stream', {'message': SOURCE, 'request_id': 'cold'}) as response:
                events = [json.loads(line) for line in response]
            assert_voiced_reply(events, ACK)
            assert events[-1]['reply'] == ACK and entered.wait(2)
            assert not resume.is_set()
            task = events[-1]['task']['task_id']
            assert read(url, f'/api/tasks/{task}')['status'] == 'loading'
            assert read(url, '/health')['inference']['l2']['lifecycle_state'] == 'loading'
            # Controlled overlap exercises the existing software path. Native
            # owners continue to use the default Metal drain in production.
            with patch.object(case.companion._host, '_overlap_safe', True):
                direct = read(url, '/api/chat', {'message': 'Hello again.', 'request_id': 'direct'})
            assert direct['reply'] == 'Direct fixture reply.' and direct['revision'] == 2
            resume.set()
            assert case.finish(UUID(task)).status == TaskState.COMPLETED
            case.expire_idle(case.models[-1])
            assert read(url, f'/api/tasks/{task}')['status'] == 'ready'
            assert not read(url, '/health')['inference']['l2']['loaded']
            receipt = events[-1]['task']
            selection = {key: receipt[key] for key in ('task_id', 'runtime_epoch')}
            delivered = read(url, '/api/chat', {'message': 'What did it find?', 'request_id': 'late', 'use_task': selection})
            assert delivered['task']['status'] == 'consumed' and delivered['revision'] == 3
            assert case.attempts == ['gemma4', 'qwen35']
    finally:
        resume.set()
        case.doCleanups()
