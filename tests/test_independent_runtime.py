"""Production ownership contracts with independent scripted model instances."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch
from uuid import UUID, uuid4
from weakref import ref

from app.ai.memory.context import AutomaticContextPolicy, AutomaticPromptInfo
from app.ai.memory.maintenance import SEGMENT_SCHEMA
from app.ai.reasoning.tasks import TaskState
from app.ai.reasoning.findings import AUTOMATIC_FINDING_SCHEMA
from app.ai.reasoning.scheduler import InferenceScheduler, JobNotFound
from app.ai.contracts import HistoryEntry
from app.ai.conversation.decisions import MODE_FIRST_FINAL_SCHEMA, INTENT_ONLY_SCHEMA
from app.ai.inference.model import PreparedPrompt
from app import session as session_runtime
from app import config
from scripts.gguf_fixture import metadata_only_gguf


SOURCE = ('  Compare the fictional prices and seats. A costs $20, seats two. B costs $18, seats three. '
          'Need three seats. Use only the supplied figures. 茜  ')


class Model:
    def __init__(self, path, context_size, family, calls):
        self.model_path, self.context_size, self.architecture = path, context_size, family
        self.calls = calls
        self.responses = {}
        self.closed = 0
        self.active = False

    def prepare(self, messages, *, max_tokens):
        text = '\n'.join(message.content for message in messages)
        return PreparedPrompt(messages, text, (1,) * (len(text.encode()) // 3), max_tokens)

    def stream(self, prompt, *, cancellation):
        assert not self.active and not self.closed
        self.active = True
        self.calls.append((self.architecture, prompt))
        try:
            answer = self.responses.get(prompt.json_schema, 'Fixture response.')
            yield answer(cancellation) if callable(answer) else answer
        finally:
            self.active = False

    def close(self):
        assert not self.active
        self.closed += 1


class Scheduler(InferenceScheduler):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.stops = 0
        self.waiting_for_background = Event()

    @contextmanager
    def pause_background(self, *, cancellation):
        self.waiting_for_background.set()
        with super().pause_background(cancellation=cancellation):
            yield

    def shutdown(self, **kwargs):
        super().shutdown(**kwargs)
        self.stops += 1


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.l1, self.l2 = self.root / 'first.gguf', self.root / 'second.gguf'
        self.l1.write_bytes(metadata_only_gguf('gemma4'))
        self.l2.write_bytes(metadata_only_gguf('qwen35'))
        self.models, self.schedulers, self.calls = [], [], []
        self.factory_overrides = {}

        def model(path, *, context_size=4096, load_cancelled=None):
            family = self.factory_overrides.get(path, 'gemma4' if path == self.l1 else 'qwen35')
            if isinstance(family, Exception):
                raise family
            instance = Model(path, context_size, family, self.calls)
            self.models.append(instance)
            return instance

        def scheduler(**kwargs):
            instance = Scheduler(**kwargs)
            self.schedulers.append(instance)
            return instance

        for patcher in (patch.object(config, '_local_secrets', None), patch.object(session_runtime, 'NativeModel', model),
                        patch.object(session_runtime, 'guarded_l2_load',
                                     lambda factory, *_args, **_kwargs: factory(lambda: False)),
                        patch.object(session_runtime, 'InferenceScheduler', scheduler)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def companion(self, **env):
        settings = {'AKANE_NEXT_RUNTIME': 'independent', 'AKANE_NEXT_L1_MODEL_PATH': str(self.l1),
                    'AKANE_NEXT_L2_MODEL_PATH': str(self.l2), 'AKANE_MODEL_PATH': str(self.l2),
                    'AKANE_NEXT_ASYNC_DELEGATION': 'false', 'AKANE_NEXT_L2_LAZY_LOAD': 'false',
                    'AKANE_NEXT_DATA_DIR': str(self.root / 'state'), **env}
        with patch.dict(os.environ, settings, clear=True), patch.object(session_runtime, 'SETTINGS', config.load_settings()):
            companion = session_runtime.Application(policy=AutomaticContextPolicy(
                segment_exchanges=2, periodic_interval_seconds=None))
        self.addCleanup(companion.close)
        return companion

    @staticmethod
    def turn(companion, text, key='turn'):
        active = companion.reserve('popup', key, include_messages=True)
        return companion.run_turn(active, text, skip_memory=False, on_delta=lambda _: None)

    def test_shared_loads_and_closes_each_owner_once(self):
        companion = self.companion(AKANE_NEXT_RUNTIME='shared')
        companion.start()
        companion.start()
        self.assertEqual(len(self.models), 1)
        self.assertEqual(len(self.schedulers), 1)
        self.assertEqual(companion.runtime_status()['l1'], companion.runtime_status()['l2'])
        self.assertEqual(companion.runtime_status()['maintenance_owner'], 'shared')
        companion.close()
        companion.close()
        self.assertEqual(self.models[0].closed, 1)
        self.assertEqual(self.schedulers[0].stops, 1)

    def test_shared_accepts_an_explicit_gemma_model(self):
        companion = self.companion(AKANE_NEXT_RUNTIME='shared', AKANE_MODEL_PATH=str(self.l1))
        companion.start()
        self.assertEqual([model.architecture for model in self.models], ['gemma4'])
        self.assertEqual(companion.runtime_status()['l1'], companion.runtime_status()['l2'])

    def test_compatible_role_variants_keep_local_l2_lazy(self):
        for gemma_name, qwen_name, qwen_file_type, version in (
            ('gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf', 'Qwen3.5-9B-Q4_K_M.gguf', 15, 3),
            ('gemma-4-E4B_q4_0-it.gguf', 'Qwen3.5-4B-Q8_0.gguf', 7, 2),
        ):
            with self.subTest(gemma=gemma_name, qwen=qwen_name):
                gemma, qwen = self.root / gemma_name, self.root / qwen_name
                gemma.write_bytes(metadata_only_gguf('gemma4', file_type=2))
                qwen.write_bytes(metadata_only_gguf('qwen35', file_type=qwen_file_type, version=version))
                self.factory_overrides[gemma] = 'gemma4'
                companion = self.companion(AKANE_NEXT_L1_MODEL_PATH=str(gemma), AKANE_NEXT_L2_MODEL_PATH=str(qwen),
                                           AKANE_NEXT_L2_LAZY_LOAD='true', AKANE_NEXT_ASYNC_DELEGATION='true')
                with patch.object(session_runtime, 'NativeModel', wraps=session_runtime.NativeModel) as constructor:
                    companion.start()
                    constructor.assert_called_once_with(gemma, context_size=4096)
                self.assertEqual(companion.runtime_status()['l2']['lifecycle_state'], 'unloaded')
                self.assertEqual(companion.settings.runtime_configuration()['l2_model_path'], str(qwen))
                companion.close()

    def test_repeated_independent_shutdown_releases_owners_and_store_lease(self):
        for _ in range(3):
            companion = self.companion(AKANE_NEXT_L1_CONTEXT_SIZE='4096', AKANE_NEXT_L2_CONTEXT_SIZE='2048')
            companion.start()
            self.assertEqual([model.context_size for model in self.models], [4096, 2048])
            self.assertEqual(len(self.schedulers), 2)
            owners = [ref(model) for model in self.models]

            companion.close()

            self.assertEqual([model.closed for model in self.models], [1, 1])
            self.assertEqual([scheduler.stops for scheduler in self.schedulers], [1, 1])
            self.models.clear()
            self.schedulers.clear()
            self.assertTrue(all(owner() is None for owner in owners))
            self.assertFalse(companion.ready)

    def test_independent_routes_the_synchronous_handoff_and_preserves_exact_source(self):
        companion = self.companion(AKANE_NEXT_L1_CONTEXT_SIZE='3072', AKANE_NEXT_L2_CONTEXT_SIZE='4096')
        companion.start()
        gemma, qwen = self.models
        foreground, background = self.schedulers
        self.assertEqual([(m.model_path, m.context_size) for m in self.models], [(self.l1, 3072), (self.l2, 4096)])
        state = companion.runtime_status()
        self.assertEqual((state['mode'], state['l1']['owner'], state['l2']['owner'], state['maintenance_owner']),
                         ('independent', 'l1', 'l2', 'l2'))
        self.assertTrue(all(state[role]['ready'] for role in ('l1', 'l2')))
        self.assertEqual((state['l1']['architecture'], state['l2']['architecture']), ('gemma4', 'qwen35'))
        gemma.responses = {INTENT_ONLY_SCHEMA: '{"mode":"delegate","context_refs":["u0"]}',
                           MODE_FIRST_FINAL_SCHEMA: '{"mode":"reply","text":"B fits."}'}
        qwen.responses[AUTOMATIC_FINDING_SCHEMA] = '{"text":"B seats three at $18."}'
        host = companion._host
        result = self.turn(companion, SOURCE)
        self.assertEqual((result['outcome'], result['reply']), ('completed', 'B fits.'), host.delegation_status())
        self.assertEqual([(family, p.json_schema) for family, p in self.calls],
                         [('gemma4', INTENT_ONLY_SCHEMA), ('qwen35', AUTOMATIC_FINDING_SCHEMA),
                          ('gemma4', MODE_FIRST_FINAL_SCHEMA)])
        task = host.delegation_status()['authorized'].request
        supplied = json.loads(self.calls[1][1].messages[-1].content)
        self.assertEqual(supplied, {'task': SOURCE})
        self.assertEqual(task.source_context[0].sources[0].source_id, f'{task.turn_id}:user')
        self.assertEqual((task.snapshot.revision, task.snapshot.recent, task.snapshot.memories), (0, (), ()))
        self.assertIn('B seats three at $18.', self.calls[2][1].text)
        self.assertEqual(result['messages'][0]['content'], SOURCE)
        self.assertEqual(background.get_job(task.snapshot.profile_id, task.request_id).delivered_turn_id, task.turn_id)
        with self.assertRaises(JobNotFound):
            foreground.get_job(task.snapshot.profile_id, task.request_id)

    def test_explicit_disable_keeps_manual_work_and_l3_maintenance_on_l2(self):
        companion = self.companion(AKANE_NEXT_AUTO_DELEGATION='false')
        companion.start()
        _, qwen = self.models
        _, background = self.schedulers
        qwen.responses[SEGMENT_SCHEMA] = '{"text":"The user described a fictional archive."}'
        self.assertEqual(self.turn(companion, SOURCE)['outcome'], 'completed')
        self.assertIsNone(self.calls[0][1].json_schema)
        job = companion.submit_job('popup', 'Read the fixture.', UUID(companion.messages('popup')[0]['id']))
        identifier = UUID(job['job_id'])
        self.assertEqual(background.wait_result(session_runtime._PROFILE_ID, identifier, timeout=3).status, TaskState.COMPLETED)
        self.assertEqual(companion.job('popup', identifier)['findings'][0].sources[-1].owner, 'user')

        store, manager = companion._store, companion._host.automatic
        session = companion.select_session('popup')
        for index in range(4):
            turn = uuid4()
            store.append_turn(session.conversation_id, HistoryEntry(turn, 'user', f'Archive note {index}. ' * 12),
                              HistoryEntry(turn, 'assistant', 'This was an explicitly fictional archive. ' * 8))
        info = AutomaticPromptInfo(3000, 3000, 256, 0, (), (), False, False, (), 0.0)
        manager.observe(session.conversation_id, info, context_size=self.models[0].context_size)
        manager.wait_idle(timeout=3)
        self.assertEqual(manager.status(session.conversation_id).state, 'completed')
        self.assertEqual([family for family, _ in self.calls], ['gemma4', 'qwen35', 'qwen35'])
        self.assertEqual(self.calls[-1][1].json_schema, SEGMENT_SCHEMA)
        self.assertEqual(self.turn(companion, 'What was our fictional topic?', 'recall')['outcome'], 'completed')
        last_foreground = next(prompt for family, prompt in reversed(self.calls) if family == 'gemma4')
        self.assertIn('The user described a fictional archive.', last_foreground.text)

    def test_partial_start_failure_releases_the_model_scheduler_and_store_before_retry(self):
        companion = self.companion()
        self.factory_overrides[self.l2] = RuntimeError('synthetic native allocation failure')
        with self.assertRaisesRegex(RuntimeError, 'L2 initialization failed.*synthetic native allocation failure'):
            companion.start()
        self.assertFalse(companion.ready)
        self.assertIsNone(companion._store)
        self.assertEqual((self.models[0].closed, self.schedulers[0].stops), (1, 1))
        del self.factory_overrides[self.l2]
        companion.start()
        self.assertTrue(companion.ready)
        self.assertEqual(companion._store.get_session(companion._session_uuid('popup')).revision, 0)

    def test_role_metadata_mismatch_and_missing_file_fail_without_fallback(self):
        missing = self.root / 'missing.gguf'
        companion = self.companion(AKANE_NEXT_L2_MODEL_PATH=str(missing))
        with self.assertRaisesRegex(FileNotFoundError, 'L2 model file'):
            companion.start()
        self.assertEqual(self.models, [])
        companion = self.companion()
        self.factory_overrides[self.l2] = 'gemma4'
        with self.assertRaisesRegex(RuntimeError, 'L2.*Expected qwen35 metadata'):
            companion.start()
        self.assertEqual([model.closed for model in self.models], [1, 1])
        self.assertFalse(companion.ready)

    def test_invalid_model_metadata_cannot_reach_native_construction(self):
        valid = metadata_only_gguf('gemma4')
        wrong_type = valid.replace(pack('<IQ', 8, 6), pack('<IQ', 4, 6), 1)
        cases = (
            ('L1', None, FileNotFoundError, 'does not exist'),
            ('L2', None, FileNotFoundError, 'does not exist'),
            ('L1', b'not GGUF', ValueError, 'invalid GGUF header'),
            ('L2', metadata_only_gguf('qwen35', version=4), ValueError, 'unsupported GGUF version 4'),
            ('L1', pack('<4sIQQ', b'GGUF', 3, 0, 0), ValueError, 'missing general.architecture'),
            ('L1', wrong_type, ValueError, 'malformed general.architecture'),
            ('L1', valid[:-1], ValueError, 'truncated GGUF metadata'),
            ('L1', metadata_only_gguf('llama'), ValueError, "unsupported architecture 'llama'"),
            ('L1', metadata_only_gguf('qwen35'), ValueError, "wrong-role architecture 'qwen35'"),
            ('L2', valid, ValueError, "wrong-role architecture 'gemma4'"),
        )
        for index, (role, content, failure, reason) in enumerate(cases):
            with self.subTest(role=role, reason=reason), patch.object(session_runtime, 'NativeModel') as native:
                path = self.root / f'invalid-{index}.gguf'
                if content is not None:
                    path.write_bytes(content)
                variable = f'AKANE_NEXT_{role}_MODEL_PATH'
                companion = self.companion(AKANE_NEXT_L2_LAZY_LOAD='true', AKANE_NEXT_ASYNC_DELEGATION='true',
                                           **{variable: str(path)})
                with self.assertRaises(failure) as error:
                    companion.start()
                expected = 'gemma4' if role == 'L1' else 'qwen35'
                for fragment in (f'{role} model file', str(path), f'expected {expected}', reason, variable):
                    self.assertIn(fragment, str(error.exception))
                native.assert_not_called()
                self.assertIsNone(companion._store)

    def test_same_model_and_file_aliases_are_rejected_before_native_construction(self):
        symlink, hardlink = self.root / 'symlink.gguf', self.root / 'hardlink.gguf'
        symlink.symlink_to(self.l1)
        os.link(self.l1, hardlink)
        for alias in (self.l1, symlink, hardlink):
            with self.subTest(path=alias), patch.object(session_runtime, 'NativeModel') as native:
                companion = self.companion(AKANE_NEXT_L2_MODEL_PATH=str(alias))
                with self.assertRaisesRegex(ValueError, 'L1 and L2 require distinct GGUF files') as error:
                    companion.start()
                for fragment in (str(self.l1), str(alias), 'expected gemma4', 'expected qwen35', 'AKANE_NEXT_L2_MODEL_PATH'):
                    self.assertIn(fragment, str(error.exception))
                native.assert_not_called()

    def test_cancelled_l1_while_l2_owns_metal_leaves_manual_work_intact(self):
        companion = self.companion()
        companion.start()
        entered, release = Event(), Event()

        def held(token):
            entered.set()
            if not release.wait(3):
                raise TimeoutError('Fixture did not release the worker.')
            token.raise_if_cancelled()
            return 'Worker kept its lease.'

        self.models[1].responses[None] = held
        job = UUID(companion.submit_job('popup', 'A running manual task.')['job_id'])
        self.assertTrue(entered.wait(2))
        seen = []
        thread = Thread(target=lambda: seen.append(self.turn(companion, 'Hello.')))
        self.addCleanup(thread.join, 3)
        self.addCleanup(release.set)
        thread.start()
        background = self.schedulers[1]
        self.assertTrue(background.waiting_for_background.wait(2))
        self.assertTrue(companion.cancel('popup'))
        thread.join(2)
        self.assertEqual(seen[0]['outcome'], 'cancelled')
        self.assertEqual(background.get_job(session_runtime._PROFILE_ID, job).status, TaskState.RUNNING)
        self.assertEqual([family for family, _ in self.calls], ['qwen35'])
        release.set()
        self.assertEqual(background.wait_result(session_runtime._PROFILE_ID, job, timeout=3).status, TaskState.COMPLETED)
        self.assertEqual(self.turn(companion, 'Hello again.', 'recovery')['outcome'], 'completed')

    def test_shutdown_cancels_active_and_pending_jobs_before_closing_models(self):
        companion = self.companion()
        companion.start()
        entered, cancelled = Event(), Event()

        def held(token):
            entered.set()
            if not token._parent._signal.wait(3):
                raise TimeoutError('Fixture never received shutdown cancellation.')
            cancelled.set()
            token.raise_if_cancelled()

        self.models[1].responses[None] = held
        first = UUID(companion.submit_job('popup', 'A running task.')['job_id'])
        self.assertTrue(entered.wait(2))
        second = UUID(companion.submit_job('popup', 'A queued task.')['job_id'])
        companion.begin_shutdown()
        with self.assertRaises(session_runtime.ApplicationBusy):
            companion.submit_job('popup', 'Rejected during shutdown.')
        companion.close()
        self.assertTrue(cancelled.is_set())
        background = self.schedulers[1]
        for job in (first, second):
            self.assertEqual(background.get_result(session_runtime._PROFILE_ID, job).status, TaskState.CANCELLED)
        self.assertEqual([model.closed for model in self.models], [1, 1])
        self.assertEqual([scheduler.stops for scheduler in self.schedulers], [1, 1])
