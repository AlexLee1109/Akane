"""Phase 7B3 state and transport checks with controlled independent runtimes."""

import asyncio
from contextlib import aclosing
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from uuid import UUID, uuid4
from weakref import ref

import pytest

from companion_http import assert_voiced_reply, voiced_transport

from app.ai.memory.context import AutomaticContextPolicy
from app.ai.reasoning.tasks import TaskState
from app.ai.reasoning.findings import AUTOMATIC_FINDING_SCHEMA
from app.ai.reasoning.scheduler import InferenceScheduler, JobConflict, JobNotFound
from app.ai.inference.cancellation import GenerationCancelled, TurnCancellationOwner
from app.ai.conversation.routing import MODE_FIRST_FINAL_SCHEMA, INTENT_ONLY_SCHEMA
from app.ai.inference.model import ChatMessage, GenerationMetrics
from app.ai.host import CommitPending
from app import server, session as session_runtime
from app import config
from scripts.gguf_fixture import metadata_only_gguf
from test_independent_runtime import Model, SOURCE


INTENT = '{"mode":"delegate","context_refs":["u0"]}'
ACK = 'I’ll check the supplied options.'
VISIBLE_ACK = json.dumps({'mode': 'reply', 'text': ACK})
FINDING = '{"text":"B has three seats at $18."}'


class ControlledModel(Model):
    supports_independent_overlap = True

    def stream(self, prompt, *, cancellation):
        self.last_metrics = GenerationMetrics(len(prompt.tokens), prompt.max_tokens, finish_reason='stop',
                                               started_monotonic=monotonic())
        yield from super().stream(prompt, cancellation=cancellation)


class AsyncTests(unittest.TestCase):
    def create(self, *, runtime='independent', enabled=True, asynchronous=True, **l2_limits):
        self.enterContext(patch.object(session_runtime.Application, '_deliver_ready', lambda companion: None))
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        l1, l2 = root / 'gemma.gguf', root / 'qwen.gguf'
        l1.write_bytes(metadata_only_gguf('gemma4'))
        l2.write_bytes(metadata_only_gguf('qwen35'))
        self.calls, self.models = [], []
        env = {'AKANE_NEXT_DATA_DIR': str(root / 'state'), 'AKANE_MODEL_PATH': str(l2),
               'AKANE_NEXT_RUNTIME': runtime, 'AKANE_NEXT_L1_MODEL_PATH': str(l1), 'AKANE_NEXT_L2_MODEL_PATH': str(l2),
               'AKANE_NEXT_L2_LAZY_LOAD': 'false',
               'AKANE_NEXT_AUTO_DELEGATION': str(enabled), 'AKANE_NEXT_ASYNC_DELEGATION': str(asynchronous)}

        def model(path, *, context_size=4096, load_cancelled=None):
            instance = ControlledModel(path, context_size, 'gemma4' if path == l1 else 'qwen35', self.calls)
            self.models.append(instance)
            return instance

        def scheduler(**kwargs):
            return InferenceScheduler(**kwargs, **(l2_limits if kwargs.get('prioritize_tasks') else {}))

        with (patch.dict(os.environ, env, clear=True), patch.object(config, '_local_secrets', None),
              patch.object(session_runtime, 'SETTINGS', config.load_settings()), patch.object(session_runtime, 'NativeModel', model),
              patch.object(session_runtime, 'guarded_l2_load',
                           lambda factory, *_args, **_kwargs: factory(lambda: False)),
              patch.object(session_runtime, 'InferenceScheduler', scheduler)):
            self.companion = session_runtime.Application(policy=AutomaticContextPolicy(periodic_interval_seconds=None))
            self.addCleanup(self.companion.close)
            self.companion.start()
        self.host = self.companion._host
        self.background = self.host.background_scheduler
        self.session = self.host.session.conversation_id
        self.gemma, self.qwen = self.models[0], self.models[-1]
        self.gemma.responses.update({INTENT_ONLY_SCHEMA: INTENT, MODE_FIRST_FINAL_SCHEMA: VISIBLE_ACK,
                                     None: 'A normal second reply.'})
        self.qwen.responses[AUTOMATIC_FINDING_SCHEMA] = FINDING

    def turn(self, text=SOURCE, request_id='first', on_delta=lambda _: None):
        active = self.companion.reserve('popup', request_id, include_messages=True, text=text)
        return self.companion.run_turn(active, text, skip_memory=False, on_delta=on_delta)

    def memory_operation(self):
        data = [json.loads(message.content) for message in self.calls[-1][1].messages if message.role == 'tool']
        return next((value['memory_operation'] for value in data if 'memory_operation' in value), None)

    def test_memory_editor_reports_rejected_and_unconfirmed_writes_without_committing(self):
        self.create(enabled=False)
        text = 'I call my folding bicycle Bluefin.'
        first = self.turn(text)
        source = {'source_turn_id': first['messages'][0]['id'], 'text': text}
        self.turn('Please save that for later.', 'chat_request')
        self.assertIsNone(self.memory_operation())
        self.assertEqual(self.companion.memories(), [])
        with self.assertRaises(PermissionError):
            self.companion.edit_memory(proposal={**source, 'confirmed': False})
        self.turn('Did the editor save anything?', 'after_reject')
        self.assertEqual(self.memory_operation(), {'action': 'save', 'outcome': 'rejected without explicit approval'})
        with (patch('app.ai.memory.memory._save', side_effect=OSError('Fixture write failed.')),
              self.assertRaises(OSError)):
            self.companion.edit_memory(proposal={**source, 'confirmed': True})
        self.turn('Did the new attempt work?', 'after_failure')
        self.assertEqual(self.memory_operation(), {'action': 'save', 'outcome': 'write failed, commit unconfirmed'})
        self.assertEqual(self.companion.memories(), [])

    def test_memory_editor_receipt_is_scoped_to_the_next_completed_turn_of_its_session(self):
        self.create(enabled=False)
        text = 'I call my folding bicycle Bluefin.'
        first = self.turn(text)
        saved, = self.companion.edit_memory(proposal={
            'source_turn_id': first['messages'][0]['id'], 'text': text, 'confirmed': True})

        def reply(session, request_id, *, skip_memory=False):
            message = 'What just happened in the editor?'
            turn = self.companion.reserve(session, request_id, include_messages=False, text=message)
            return self.companion.run_turn(turn, message, skip_memory=skip_memory, on_delta=lambda _: None)

        reply('separate', 'different_session')
        self.assertIsNone(self.memory_operation())
        reply('popup', 'skip_memory', skip_memory=True)
        self.assertIsNone(self.memory_operation())
        reply('popup', 'first_with_receipt')
        self.assertEqual(self.memory_operation(), {'action': 'save', 'outcome': 'committed'})
        reply('popup', 'after_receipt')
        self.assertIsNone(self.memory_operation())
        correction = 'I have renamed it Nightfin.'
        source = self.turn(correction, 'correction')['messages'][-2]
        revised, = self.companion.edit_memory(memory_id=saved['id'], proposal={
            'source_turn_id': source['id'], 'text': correction, 'confirmed': True})
        self.assertEqual(revised['text'], correction)
        reply('popup', 'after_correction')
        self.assertEqual(self.memory_operation(), {'action': 'correct', 'outcome': 'committed'})

    def test_completed_turn_does_not_discard_a_newer_editor_observation(self):
        self.create(enabled=False)
        text = 'I call my folding bicycle Bluefin.'
        source = self.turn(text)['messages'][0]
        proposal = {'source_turn_id': source['id'], 'text': text, 'confirmed': True}
        self.companion.edit_memory(proposal=proposal)

        def during_reply(_):
            with self.assertRaises(PermissionError):
                self.companion.edit_memory(proposal={**proposal, 'confirmed': False})

        self.turn('Did the first editor attempt work?', 'during_edit', on_delta=during_reply)
        self.assertEqual(self.memory_operation(), {'action': 'save', 'outcome': 'committed'})
        self.turn('What about the second attempt?', 'newer_edit')
        self.assertEqual(self.memory_operation(), {'action': 'save', 'outcome': 'rejected without explicit approval'})
        self.assertEqual([record['text'] for record in self.companion.memories()], [text])

    def block_worker(self):
        entered, release = Event(), Event()
        self.addCleanup(release.set)

        def blocked(token):
            entered.set()
            if not release.wait(4):
                raise TimeoutError('Fixture never released L2.')
            token.raise_if_cancelled()
            return FINDING

        self.qwen.responses[AUTOMATIC_FINDING_SCHEMA] = blocked
        return entered, release

    def result(self, task):
        return self.background.wait_result(session_runtime._PROFILE_ID, task, timeout=2)

    def test_delegation_reuses_exact_source_token_count_and_projects_once(self):
        self.create()
        with (patch.object(self.gemma, 'prepare', wraps=self.gemma.prepare) as prepare,
              patch.object(self.companion._store, 'snapshot', wraps=self.companion._store.snapshot) as snapshot):
            receipt = self.turn()['task']
        source_probes = [call for call in prepare.call_args_list
                         if len(call.args[0]) == 1 and call.args[0][0].content == SOURCE]
        self.assertEqual(len(source_probes), 1)
        self.assertEqual(snapshot.call_count, 0)
        self.assertEqual(self.result(UUID(receipt['task_id'])).status, TaskState.COMPLETED)

    def test_conversation_receives_current_session_task_state(self):
        self.create()
        entered, release = self.block_worker()
        token = TurnCancellationOwner().begin(uuid4())

        def states():
            return [receipt['state'] for message in self.calls[-1][1].messages
                    if message.role in ('tool', 'reference', 'state')
                    for receipt in json.loads(message.content).get('task_status', {}).get('items', ())]

        with self.background.pause_background(cancellation=token):
            self.turn()
            self.turn('How is it going?', 'queued')
            self.assertEqual(states(), ['queued'])
        self.assertTrue(entered.wait(2))
        self.turn('How is it going?', 'running')
        self.assertEqual(states(), ['running'])
        active = self.companion.reserve('other', 'unrelated', include_messages=False, text='Hello.')
        self.companion.run_turn(active, 'Hello.', skip_memory=False, on_delta=lambda _: None)
        self.assertEqual(states(), [])
        release.set()

    def test_cancelled_task_context_records_whether_dispatch_ever_started(self):
        self.create()
        entered, release = self.block_worker()
        token = TurnCancellationOwner().begin(uuid4())
        with self.background.pause_background(cancellation=token):
            receipt = self.turn(request_id='queued')['task']
            queued = UUID(receipt['task_id'])
            self.companion.task('popup', queued, cancel=True)
        self.assertEqual(self.result(queued).status, TaskState.CANCELLED)
        receipt = self.turn(request_id='running')['task']
        running = UUID(receipt['task_id'])
        self.assertTrue(entered.wait(2))
        self.companion.task('popup', running, cancel=True)
        release.set()
        self.assertEqual(self.result(running).status, TaskState.CANCELLED)
        self.turn('How is it going?', 'cancelled')
        items = next(json.loads(message.content)['task_status']['items'] for message in self.calls[-1][1].messages
                     if message.role == 'state' and 'task_status' in json.loads(message.content))
        self.assertEqual([(item['state'], item['cancellation_stage']) for item in items],
                         [('cancelled', 'while queued'), ('cancelled', 'after worker dispatch began')])
        self.assertNotIn(ChatMessage('user', SOURCE), self.calls[-1][1].messages)
        self.assertEqual([entry.text for entry in self.companion._store.transcript(self.session)
                          if entry.turn_id in {queued, running} and entry.role == 'user'], [SOURCE, SOURCE])

    def test_failed_task_status_does_not_replay_the_original_analysis_request(self):
        self.create()
        self.qwen.responses[AUTOMATIC_FINDING_SCHEMA] = '{"unexpected":"invalid finding"}'
        task = UUID(self.turn()['task']['task_id'])
        self.assertEqual(self.result(task).status, TaskState.FAILED)
        self.turn('How is it going?', 'failed')
        prompt = self.calls[-1][1]
        self.assertNotIn(ChatMessage('user', SOURCE), prompt.messages)
        state = next(json.loads(message.content)['task_status'] for message in prompt.messages
                     if message.role == 'state' and 'task_status' in json.loads(message.content))
        self.assertEqual(state['items'][0]['state'], 'failed')
        self.assertEqual(state['items'][0]['cause'], 'unknown')
        self.assertNotIn('invalid finding', prompt.text)

    def test_held_worker_survives_a_second_completed_exchange_and_receipt_replay(self):
        self.create()
        entered, release = self.block_worker()
        first = self.turn()
        self.assertEqual((first['outcome'], first['reply'], first['revision']), ('completed', ACK, 1))
        self.assertTrue(entered.wait(2))
        task = UUID(first['task']['task_id'])
        self.assertEqual(first['task']['originating_turn_id'], str(task))
        self.assertEqual([m['content'] for m in self.companion.messages()], [SOURCE, ACK])
        self.assertEqual(self.host.status(task).status, TaskState.RUNNING)
        self.assertFalse(self.companion.cancel('popup', request_id='first'))

        second = self.turn('Hello again.', 'second')
        self.assertEqual((second['reply'], second['revision']), ('A normal second reply.', 2))
        self.assertFalse(release.is_set())
        self.assertEqual(self.host.status(task).status, TaskState.RUNNING)
        replay = self.turn()
        self.assertEqual((replay['task']['task_id'], replay['reply'], replay['task']['status']), (str(task), ACK, 'running'))
        self.assertEqual(len(self.calls), 4)
        with self.assertRaisesRegex(JobConflict, 'different text'):
            self.turn('Different request.')
        with self.assertRaises(JobNotFound):
            self.companion.job('popup', task)

        request = self.host.status(task).request
        self.assertIsNone(request.delivery_turn_id)
        self.assertEqual(request.source_turn_id, task)
        self.assertEqual(request.session_created_at, self.host.session.created_at)
        self.assertEqual((request.snapshot.revision, request.snapshot.recent, request.snapshot.memories), (0, (), ()))
        self.assertEqual(request.detached.source_sha256, sha256(SOURCE.encode()).hexdigest())
        with self.assertRaisesRegex(ValueError, 'exact authorized user source'):
            replace(request, source_context=())
        supplied = json.loads(next(p for family, p in self.calls if family == 'qwen35').messages[-1].content)
        self.assertEqual(supplied, {'task': SOURCE})
        self.assertEqual(request.source_context[0].text, SOURCE)
        decision_prompt, acknowledgment_prompt = (call[1] for call in self.calls[:2])
        current_user, = (message for message in decision_prompt.messages if message.role == 'user')
        self.assertEqual(current_user.content, SOURCE)
        self.assertEqual([m.role for m in acknowledgment_prompt.messages], ['system', 'user'])
        self.assertIn('## Identity', acknowledgment_prompt.messages[0].content)
        self.assertNotIn('## Conversation', acknowledgment_prompt.messages[0].content)
        self.assertIn('## Conversation', decision_prompt.messages[0].content)
        self.assertIn('enters the queue after this reply is saved', acknowledgment_prompt.messages[-1].content)
        self.assertNotIn(SOURCE.strip(), acknowledgment_prompt.text)
        self.assertEqual(acknowledgment_prompt.json_schema, MODE_FIRST_FINAL_SCHEMA)
        self.assertEqual(acknowledgment_prompt.max_tokens, 64)
        release.set()
        self.assertEqual(self.result(task).status, TaskState.COMPLETED)
        archive = (self.companion.root / 'profiles' / str(session_runtime._PROFILE_ID) / 'findings'
                   / f'{self.session}.json')
        record = json.loads(archive.read_text())['findings'][str(task)]
        self.assertEqual(record['source_sha256'], request.detached.source_sha256)
        self.assertEqual(record['finding']['text'], json.loads(FINDING)['text'])
        self.assertEqual(self.host.detached_exchange(self.session, task)[0].status, 'completed')
        self.assertEqual(len(self.companion.messages()), 4)
        self.background.publish_reserved(session_runtime._PROFILE_ID, task, queue_seconds=24)
        self.assertEqual(len(self.calls), 4)
        self.companion.reset('popup')
        self.assertFalse(archive.exists())

    def test_worker_finishes_during_a_held_l1_generation_and_l1_stays_serial(self):
        self.create()
        worker_entered, release_worker = self.block_worker()
        first = self.turn()
        self.assertTrue(worker_entered.wait(2))
        l1_entered, release_l1 = Event(), Event()
        results = []

        def held(_):
            l1_entered.set()
            if not release_l1.wait(4):
                raise TimeoutError('Fixture never released L1.')
            return 'Second generation completed.'

        self.gemma.responses[None] = held
        thread = Thread(target=lambda: results.append(self.turn('Hi.', 'second')))
        self.addCleanup(thread.join, 4)
        self.addCleanup(release_l1.set)
        thread.start()
        self.assertTrue(l1_entered.wait(2))
        with self.assertRaises(session_runtime.ApplicationBusy):
            self.turn('A third turn.', 'third')
        release_worker.set()
        self.assertEqual(self.result(UUID(first['task']['task_id'])).status, TaskState.COMPLETED)
        self.assertEqual(self.companion.snapshot()['revision'], 1)
        release_l1.set()
        thread.join(2)
        self.assertEqual(results[0]['revision'], 2)

    def test_cancelling_overlapping_foreground_preserves_worker_authority(self):
        self.create()
        self.companion.select_session('other')
        entered, release_worker = self.block_worker()
        accepted = self.turn()
        task = UUID(accepted['task']['task_id'])
        self.assertTrue(entered.wait(2))
        foreground_started, release_foreground = Event(), Event()
        results = []

        def hold_foreground(token):
            foreground_started.set()
            assert release_foreground.wait(3)
            token.raise_if_cancelled()
            return 'Synthetic foreground output.'

        self.gemma.responses[None] = hold_foreground
        thread = Thread(target=lambda: results.append(self.turn('Hi.', 'overlapping')))
        thread.start()
        try:
            self.assertTrue(foreground_started.wait(2))
            self.assertTrue(self.gemma.active and self.qwen.active)
            with self.assertRaises(JobNotFound):
                self.companion.task('other', task)
            self.assertTrue(self.companion.cancel('popup', request_id='overlapping'))
            self.assertEqual(self.host.status(task).status, TaskState.RUNNING)
        finally:
            release_foreground.set()
            thread.join(3)
            release_worker.set()
        self.assertEqual(results[0]['outcome'], 'cancelled')
        self.assertEqual(self.result(task).status, TaskState.COMPLETED)
        self.assertEqual(self.companion.messages()[1]['content'], ACK)

    def test_overlap_shutdown_cancels_both_leases_before_closing_either_model(self):
        self.create()
        qwen_started, gemma_started, release = Event(), Event(), Event()
        tokens = {}
        results = []

        def hold(role, started):
            def response(token):
                tokens[role] = token
                started.set()
                assert release.wait(3)
                token.raise_if_cancelled()
                raise AssertionError('Shutdown did not cancel this generation.')
            return response

        self.qwen.responses[AUTOMATIC_FINDING_SCHEMA] = hold('qwen', qwen_started)
        self.gemma.responses[None] = hold('gemma', gemma_started)
        task = UUID(self.turn()['task']['task_id'])
        self.assertTrue(qwen_started.wait(2))
        turn = Thread(target=lambda: results.append(self.turn('Hi.', 'foreground-shutdown')))
        turn.start()
        try:
            self.assertTrue(gemma_started.wait(2))
            self.companion.begin_shutdown()
            self.assertTrue(tokens['gemma'].cancelled and tokens['qwen'].cancelled)
            self.assertEqual((self.gemma.closed, self.qwen.closed), (0, 0))
        finally:
            release.set()
            turn.join(3)
        self.companion.close()
        self.assertFalse(turn.is_alive())
        self.assertEqual((self.gemma.closed, self.qwen.closed), (1, 1))
        self.assertEqual(results[0]['outcome'], 'cancelled')
        self.assertEqual(self.result(task).status, TaskState.CANCELLED)

    def test_cancelled_structured_decision_has_no_inference_completion_or_task(self):
        self.create()
        entered, release = Event(), Event()
        answers = []

        def held(token):
            entered.set()
            if not release.wait(3):
                raise TimeoutError('Fixture did not release the routing decision.')
            token.raise_if_cancelled()
            return INTENT

        self.gemma.responses[INTENT_ONLY_SCHEMA] = held
        turn = Thread(target=lambda: answers.append(self.turn(request_id='held-route')))
        self.addCleanup(turn.join, 4)
        self.addCleanup(release.set)
        turn.start()
        self.assertTrue(entered.wait(2))
        self.assertTrue(self.companion.cancel('popup', request_id='held-route'))
        release.set()
        turn.join(3)
        cancelled, = answers
        self.assertEqual(cancelled['outcome'], 'cancelled')
        self.assertNotIn('inference', cancelled)
        self.assertEqual(self.companion.list_tasks('popup')['tasks'], [])

    def test_invalid_acknowledgments_and_routing_leave_no_reservation(self):
        self.create()
        for index, wire in enumerate(('{"mode":"reply","text":"partial', '{"mode":"reply","text":" "}', None)):
            with self.subTest(wire=wire):
                def truncated(_):
                    self.gemma.last_metrics.finish_reason = 'length'
                    return VISIBLE_ACK

                self.gemma.responses[MODE_FIRST_FINAL_SCHEMA] = truncated if wire is None else wire
                result = self.turn(request_id=str(index))
                self.assertEqual((result['outcome'], result['reply']), ('failed', ''))
                self.assertNotIn('task', result)
                self.assertNotIn('inference', result)
        self.gemma.responses[INTENT_ONLY_SCHEMA] = '{"mode":"delegate","context_refs":["m1"]}'
        self.assertEqual(self.turn(request_id='invalid-route')['outcome'], 'failed')
        self.assertEqual(self.background.pending_background_count(), 0)
        self.assertFalse(any(family == 'qwen35' for family, _ in self.calls))
        self.assertEqual(len(self.companion.messages()), 8)

    def test_full_pending_queue_or_failed_reservation_cannot_promise_work(self):
        self.create(max_pending_background=1)
        token = TurnCancellationOwner().begin(uuid4())
        with self.background.pause_background(cancellation=token):
            manual = self.companion.submit_job('popup', 'An existing queued manual task.')
            result = self.turn()
            self.assertEqual((result['outcome'], result['reply']), ('failed', ''))
            self.assertEqual(len(self.calls), 1)
        self.result(UUID(manual['job_id']))
        with patch.object(self.background, 'submit_background', side_effect=OSError('fixture reservation failure')):
            self.assertEqual(self.turn(request_id='reservation-error')['outcome'], 'failed')
        self.assertEqual(self.background.pending_background_count(), 0)

    def test_full_retained_registry_refuses_second_acknowledgment(self):
        self.create(max_retained_terminal_jobs=1)
        entered, release = self.block_worker()
        accepted = self.turn()
        self.assertTrue(entered.wait(2))
        # Keep the second task above the intent-only fixture's token floor.
        rejected = self.turn(SOURCE.replace('Need three seats', 'Need four seats'), request_id='second')
        self.assertEqual(self.calls[-1][1].json_schema, INTENT_ONLY_SCHEMA)
        self.assertEqual((rejected['outcome'], rejected['reply']), ('failed', ''))
        self.assertEqual(self.host.status(UUID(accepted['task']['task_id'])).status, TaskState.RUNNING)
        release.set()

    def test_definite_commit_failure_discards_acknowledgment_and_allows_next_turn(self):
        self.create()
        with patch.object(self.companion._store, 'append_turn', side_effect=OSError('fixture commit failure')):
            failed = self.turn()
        self.assertEqual((failed['outcome'], failed['reply']), ('failed', ''))
        self.assertEqual(self.companion.snapshot()['revision'], 0)
        self.assertEqual(self.background.pending_background_count(), 0)
        self.assertEqual(self.turn('Hi.', 'recovery')['outcome'], 'completed')

    def test_ambiguous_append_confirms_exact_pair_without_regeneration(self):
        self.create()
        store = self.companion._store
        append = store.append_turn

        def lose_confirmation(*args, **kwargs):
            append(*args, **kwargs)
            raise OSError('Fixture lost append confirmation.')

        with patch.object(store, 'append_turn', side_effect=lose_confirmation):
            accepted = self.turn()
        self.assertEqual(accepted['revision'], 1)
        self.assertEqual(self.result(UUID(accepted['task']['task_id'])).status, TaskState.COMPLETED)
        self.assertEqual(len(self.calls), 3)

    def test_cancellation_at_durable_write_boundary_keeps_accepted_work(self):
        self.create()
        store = self.companion._store
        append = store.append_turn

        def cancel_at_commit(*args, **kwargs):
            append(*args, **kwargs)
            self.assertTrue(self.companion.cancel('popup', request_id='first'))
            raise GenerationCancelled('Fixture cancelled after durable publication.')

        with patch.object(store, 'append_turn', side_effect=cancel_at_commit):
            accepted = self.turn()
        self.assertEqual((accepted['outcome'], accepted['reply'], accepted['revision']), ('completed', ACK, 1))
        task = UUID(accepted['task']['task_id'])
        self.assertEqual(self.result(task).status, TaskState.COMPLETED)

    def test_committed_queue_wait_expiry_never_executes(self):
        now = [100.0]
        self.create(clock=lambda: now[0])
        token = TurnCancellationOwner().begin(uuid4())
        with self.background.pause_background(cancellation=token):
            accepted = self.turn()
            task = UUID(accepted['task']['task_id'])
            self.assertEqual(accepted['task']['status'], 'queued')
            now[0] += 24.0
            expired = self.result(task)
            self.assertEqual(expired.status, TaskState.FAILED)
            self.assertIn('expired', expired.error)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.companion.messages()[-1]['content'], ACK)

    def test_uncertain_read_holds_unpublished_reservation_until_existing_retry(self):
        self.create()
        store = self.companion._store
        append = store.append_turn

        def lose_confirmation(*args, **kwargs):
            append(*args, **kwargs)
            raise OSError('Fixture lost append confirmation.')

        with (patch.object(store, 'append_turn', side_effect=lose_confirmation),
              patch.object(store, 'confirm_turn', side_effect=OSError('Fixture lost read access.')),
              self.assertRaises(CommitPending)):
            self.turn()
        self.assertEqual(self.background.pending_background_count(), 1)
        self.assertEqual(len(self.calls), 2)
        with self.assertRaises(CommitPending):
            self.turn('Hi.', 'blocked')
        self.assertEqual(self.companion.retry_commit('popup')['revision'], 1)
        replay = self.turn()
        self.assertEqual(replay['reply'], ACK)
        self.assertEqual(self.result(UUID(replay['task']['task_id'])).status, TaskState.COMPLETED)
        self.assertEqual(len(self.calls), 3)

    def test_transport_disconnect_before_and_after_acceptance_and_lost_receipt(self):
        self.create()
        self.enterContext(voiced_transport())
        ack_started, release_ack = Event(), Event()
        entered, release_worker = self.block_worker()

        def held(_):
            ack_started.set()
            if not release_ack.wait(4):
                raise TimeoutError('Fixture never released acknowledgment.')
            return VISIBLE_ACK

        self.gemma.responses[MODE_FIRST_FINAL_SCHEMA] = held

        async def open_stream(key):
            stream = server.stream_events(self.companion, {'message': SOURCE, 'request_id': key})
            self.assertEqual(json.loads(await anext(stream))['type'], 'start')
            return stream

        def idle():
            with self.companion._lock:
                return self.companion._lock.wait_for(lambda: self.companion._active is None, timeout=2)

        async def scenario():
            stream = await open_stream('before')
            try:
                self.assertTrue(await asyncio.to_thread(ack_started.wait, 2))
            finally:
                await stream.aclose()
                release_ack.set()
            self.assertTrue(await asyncio.to_thread(idle))
            self.assertFalse(entered.is_set())
            self.assertEqual(self.companion.messages()[-1]['outcome'], 'cancelled')

            stream = await open_stream('after')
            try:
                self.assertEqual(json.loads(await anext(stream))['type'], 'audio')
                self.assertEqual(json.loads(await anext(stream))['type'], 'delta')
            finally:
                await stream.aclose()
            self.assertTrue(await asyncio.to_thread(idle))
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            stream = server.stream_events(self.companion, {'message': SOURCE, 'request_id': 'after'})
            replay = [json.loads(event) async for event in stream]
            assert_voiced_reply(replay, ACK)
            self.assertEqual(replay[-1]['reply'], ACK)
            self.assertEqual(replay[-1]['revision'], 2)
            self.assertEqual(replay[-1]['task']['status'], 'running')
            release_worker.set()
            self.assertEqual(self.result(UUID(replay[-1]['task']['task_id'])).status, TaskState.COMPLETED)

        asyncio.run(scenario())

    def test_detached_failure_truncation_and_cancellation_leave_accepted_transcript_unchanged(self):
        self.create()

        def truncate(_):
            self.qwen.last_metrics.finish_reason = 'length'
            return FINDING

        def broken(_):
            raise RuntimeError('Fixture worker failure.')

        for index, output in enumerate(('not JSON', truncate, broken)):
            self.qwen.responses[AUTOMATIC_FINDING_SCHEMA] = output
            accepted = self.turn(request_id=str(index))
            result = self.result(UUID(accepted['task']['task_id']))
            self.assertEqual(result.status, TaskState.FAILED)
            self.assertIsNone(result.payload)
            observed = self.companion.task('popup', UUID(accepted['task']['task_id']))
            self.assertEqual(observed['failure'], 'execution')
            self.assertTrue(observed['execution']['dispatched'])
            self.assertEqual(self.companion.messages()[-1]['content'], ACK)
            self.assertEqual(self.companion.messages()[-1]['outcome'], 'completed')
        entered, release = self.block_worker()
        accepted = self.turn(request_id='cancel-task')
        self.assertTrue(entered.wait(2))
        task = UUID(accepted['task']['task_id'])
        self.assertTrue(self.background.cancel_background(session_runtime._PROFILE_ID, task))
        release.set()
        self.assertEqual(self.result(task).status, TaskState.CANCELLED)
        archive = (self.companion.root / 'profiles' / str(session_runtime._PROFILE_ID) / 'findings'
                   / f'{self.session}.json')
        self.assertFalse(archive.exists())
        self.assertEqual(self.turn('Hi.', 'next')['revision'], 5)

    def test_finding_archive_failure_prevents_ready_status(self):
        self.create()
        with patch('app.ai.reasoning.reasoning.archive_finding', side_effect=OSError('fixture disk failure')):
            accepted = self.turn()
            task = UUID(accepted['task']['task_id'])
            result = self.result(task)
        self.assertEqual(result.status, TaskState.FAILED)
        self.assertIsNone(result.payload)
        self.assertIn('fixture disk failure', result.error)
        self.assertEqual(self.companion.messages()[-1]['content'], ACK)

    def test_session_recreation_rejects_stale_findings(self):
        self.create()
        entered, release = self.block_worker()
        accepted = self.turn()
        self.assertTrue(entered.wait(2))
        task = UUID(accepted['task']['task_id'])
        self.companion.reset('popup')
        release.set()
        self.assertEqual(self.result(task).status, TaskState.FAILED)
        with self.assertRaises(JobNotFound):
            self.host.detached_exchange(self.session, task)
        self.assertEqual(self.turn('Hi.', 'next')['revision'], 1)

    def test_terminal_expiry_and_runtime_restart(self):
        now = [100.0]
        self.create(clock=lambda: now[0], detached_retention_seconds=1.0)
        accepted = self.turn()
        task = UUID(accepted['task']['task_id'])
        epoch = UUID(accepted['task']['runtime_epoch'])
        self.assertEqual(self.result(task).status, TaskState.COMPLETED)
        now[0] += 1
        self.assertEqual(self.host.detached_exchange(self.session, task, runtime_epoch=epoch)[0].status, 'expired')
        self.assertEqual(self.companion.snapshot()['revision'], 1)
        previous = self.companion
        with patch.object(session_runtime, 'SETTINGS', self.companion.settings):
            restarted = session_runtime.Application(policy=AutomaticContextPolicy(periodic_interval_seconds=None))
        restarted.root = previous.root
        previous.close()
        self.addCleanup(restarted.close)
        with patch.object(session_runtime, 'NativeModel', side_effect=[
            ControlledModel(self.gemma.model_path, 4096, 'gemma4', []),
            ControlledModel(self.qwen.model_path, 4096, 'qwen35', []),
        ]):
            restarted.start()
        self.assertNotEqual(restarted._host.runtime_epoch, epoch)
        receipt, pair = restarted._host.detached_exchange(self.session, task, runtime_epoch=epoch)
        self.assertEqual((receipt.status, pair), ('expired', ()))
        self.assertEqual(restarted.messages()[-1]['content'], ACK)

    def test_expired_finding_is_released_while_scheduler_is_idle(self):
        class TrackedText(str):
            pass

        now = [100.0]
        self.create(clock=lambda: now[0], detached_retention_seconds=1.0)
        executor = self.host.executor
        execute = executor.execute
        tracked = []

        def observe(*args, **kwargs):
            finding = execute(*args, **kwargs)
            text = TrackedText(finding.findings[0].text)
            tracked.append(ref(text))
            return replace(finding, findings=(replace(finding.findings[0], text=text),))

        with patch.object(executor, 'execute', observe):
            task = UUID(self.turn()['task']['task_id'])
            self.assertEqual(self.result(task).status, TaskState.COMPLETED)
            self.assertIsNotNone(tracked[0]())
            with self.background._condition:
                now[0] += 1
                with self.assertRaises(JobNotFound):
                    self.background.get_result(session_runtime._PROFILE_ID, task)
                self.assertIsNone(tracked[0]())

    @patch.object(server.tts, "enabled", return_value=False)
    def test_disconnect_releases_unsent_deltas_before_worker_returns(self, _enabled):
        # Only direct text queues the original string objects by reference.
        class TrackedText(str):
            pass

        queued, release = Event(), Event()
        live = []

        class TransportDouble:
            def reserve(self, *_args, **_kwargs):
                return session_runtime.ActiveTurn('popup', 'test', TurnCancellationOwner().begin(uuid4()), None)

            def run_turn(self, _active, _text, *, skip_memory, on_delta):
                for _ in range(32):
                    text = TrackedText('x' * 1024)
                    live.append(ref(text))
                    on_delta(text)
                del text
                queued.set()
                release.wait(2)
                return {'outcome': 'cancelled'}

            def cancel(self, *_args, **_kwargs):
                pass

        async def scenario():
            stream = server.stream_events(TransportDouble(), {'message': 'Fixture', 'include_messages': False})
            try:
                self.assertEqual(json.loads(await anext(stream))['type'], 'start')
                self.assertTrue(await asyncio.to_thread(queued.wait, 2))
                self.assertTrue(all(item() is not None for item in live))
                await stream.aclose()
                await asyncio.sleep(0)  # Drain any callbacks already sent by the producer.
                self.assertTrue(all(item() is None for item in live))
            finally:
                release.set()
                await stream.aclose()

        asyncio.run(scenario())

    def test_delayed_disconnect_only_addresses_the_old_generation(self):
        self.create(enabled=False)
        entered, release = Event(), Event()

        def wait_for_release(token):
            entered.set()
            if not release.wait(3):
                raise TimeoutError('Fixture did not release the new generation.')
            token.raise_if_cancelled()
            return 'New reply.'

        async def scenario():
            async with aclosing(server.stream_events(self.companion, {'message': 'Old', 'request_id': 'old'})) as old:
                while json.loads(await anext(old))['type'] != 'done':
                    pass
                self.gemma.responses[None] = wait_for_release
                async with aclosing(server.stream_events(self.companion, {'message': 'New', 'request_id': 'new'})) as new:
                    self.assertEqual(json.loads(await anext(new))['type'], 'start')
                    try:
                        self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                        await old.aclose()
                    finally:
                        release.set()
                    events = [json.loads(row) async for row in new]
                self.assertEqual(events[-1]['type'], 'done')
                self.assertEqual(events[-1]['reply'], 'New reply.')

        asyncio.run(scenario())

    def test_shutdown_cancels_detached_worker_and_keeps_acknowledgment(self):
        self.create()
        entered, release = self.block_worker()
        accepted = self.turn()
        self.assertTrue(entered.wait(2))
        task = UUID(accepted['task']['task_id'])
        self.companion.begin_shutdown()
        release.set()
        self.companion.close()
        self.assertEqual(self.result(task).status, TaskState.CANCELLED)
        file = next(self.companion.root.glob('profiles/*/sessions/*.json'))
        saved = json.loads(file.read_text())
        self.assertEqual((saved['revision'], saved['turns'][-1]['content']), (1, ACK))

    def test_shutdown_during_publication_retains_a_cancelled_receipt(self):
        self.create()
        store = self.companion._store
        append = store.append_turn

        def stop_after_commit(*args, **kwargs):
            revision = append(*args, **kwargs)
            self.companion.begin_shutdown()
            return revision

        with patch.object(store, 'append_turn', side_effect=stop_after_commit):
            accepted = self.turn()
        self.assertEqual((accepted['outcome'], accepted['reply'], accepted['task']['status']),
                         ('completed', ACK, 'cancelled'))
        self.assertEqual(self.result(UUID(accepted['task']['task_id'])).status, TaskState.CANCELLED)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(store.transcript(self.session)[-1].text, ACK)

    def test_abandoned_visible_acknowledgment_remains_accepted_for_replay(self):
        self.create()

        def client_gone(_):
            raise ConnectionError('Fixture lost the client during acknowledgment delivery.')

        with self.assertRaises(ConnectionError):
            self.turn(on_delta=client_gone)
        self.assertEqual(self.host.delegation_status()['state'], 'accepted')
        replayed = self.turn()
        self.assertEqual((replayed['outcome'], replayed['reply'], replayed['revision']), ('completed', ACK, 1))
        self.assertEqual(self.result(UUID(replayed['task']['task_id'])).status, TaskState.COMPLETED)
        self.assertEqual(len(self.calls), 3)

    def test_feature_flag_is_independent_and_respects_explicit_disable(self):
        self.create(runtime='shared')
        self.assertFalse(self.host._async)
        shared = self.turn()
        self.assertEqual(shared['outcome'], 'completed')
        self.assertNotIn('task', shared)
        self.assertEqual(len(self.calls), 3)
        self.create(enabled=False)
        self.assertFalse(self.host._async)
        self.assertNotIn('task', self.turn())
        self.assertEqual([prompt.json_schema for _, prompt in self.calls], [None])


def test_actual_loopback_releases_first_http_turn_and_completes_second_during_l2(monkeypatch):
    from companion_http import http, listener, read

    monkeypatch.setattr(server, 'SETTINGS', replace(server.SETTINGS, server_api_token='isolated-test-credential'))
    case = AsyncTests()
    case.create()
    entered, release = case.block_worker()
    data = {'message': SOURCE, 'request_id': 'http-first'}
    try:
        with voiced_transport(), listener(case.companion) as url:
            try:
                with http(url, '/api/chat/stream', data) as response:
                    events = [json.loads(line) for line in response]
                assert_voiced_reply(events, ACK)
                first = events[-1]
                assert first['reply'] == ACK and first['revision'] == 1
                assert entered.wait(2) and not release.is_set()
                task = UUID(first['task']['task_id'])
                assert case.host.status(task).status == TaskState.RUNNING
                second = read(url, '/api/chat', {'message': 'Hello again.', 'request_id': 'http-second'})
                assert second['revision'] == 2 and second['reply'] == 'A normal second reply.'
                assert not release.is_set() and case.host.status(task).status == TaskState.RUNNING
                replay = read(url, '/api/chat', data)
                assert replay['task']['task_id'] == str(task) and replay['reply'] == ACK
                release.set()
                assert case.result(task).status == TaskState.COMPLETED
                assert len(case.companion.messages()) == 4
            finally:
                release.set()
    finally:
        case.doCleanups()


@pytest.mark.parametrize(('committed', 'streaming'), [(True, True), (False, True), (True, False)])
def test_loopback_recovers_the_original_acknowledgment(monkeypatch, committed, streaming):
    from types import SimpleNamespace

    from companion_http import http, listener, read
    from app.ui import popup

    for module in (server, popup):
        monkeypatch.setattr(module, 'SETTINGS', replace(module.SETTINGS, server_api_token='isolated-test-credential'))
    case = AsyncTests()
    case.create()
    store = case.companion._store
    append = store.append_turn
    request = {'message': SOURCE, 'request_id': 'recover-original'}

    def fail_append(*args, **kwargs):
        if committed:
            append(*args, **kwargs)
        raise OSError('Synthetic lost write response.')

    def conflict(url, endpoint, body):
        with pytest.raises(HTTPError) as raised:
            read(url, endpoint, body)
        with raised.value as response:
            assert response.code == 409
            return json.load(response)

    try:
        with listener(case.companion) as url:
            retry = '/api/chat/retry-commit'
            with (patch.object(store, 'append_turn', side_effect=fail_append) as writes,
                  patch.object(store, 'confirm_turn', side_effect=OSError('Synthetic read failure.'))):
                if streaming:
                    with http(url, '/api/chat/stream', request) as response:
                        start, failed = list(map(json.loads, response))
                    assert (start['type'], failed['type']) == ('start', 'error')
                    assert failed['generation_id'] == start['generation_id']
                    assert failed['request_id'] == request['request_id']
                else:
                    failed = conflict(url, '/api/chat', request)
                assert failed['retry_commit'] is True
                generation = failed['generation_id']
                key = {'session_id': 'popup', 'generation_id': generation}

                replacement = popup.WindowApi(SimpleNamespace(backend_url=url))
                assert replacement.chat_state('popup', False)['pending_commit'] == generation
                assert 'pending_commit' not in replacement.chat_state('other')
                assert 'retry_commit' not in conflict(url, retry, {**key, 'session_id': 'other'})
                assert 'retry_commit' not in conflict(url, retry, {**key, 'generation_id': str(uuid4())})
                unresolved = conflict(url, retry, key)
                assert (unresolved['retry_commit'], unresolved['generation_id']) == (True, generation)
                assert 'retry_commit' not in conflict(url, '/api/chat', {'message': 'Hi.', 'request_id': 'blocked'})
                writes.assert_called_once()
                job = case.host.status(UUID(generation))
                assert job.status == TaskState.RESERVED
                assert job.request.source_context[0].text == SOURCE
                assert [family for family, _ in case.calls] == ['gemma4', 'gemma4']

            saved = read(url, retry, key)
            assert 'pending_commit' not in saved and 'pending_commit' not in replacement.chat_state('popup')
            assert 'retry_commit' not in conflict(url, retry, key)
            if committed:
                assert saved['revision'] == 1
                assert [(row['id'], row['content']) for row in saved['turns']] == [(generation, SOURCE), (generation, ACK)]
                assert case.result(UUID(generation)).status == TaskState.COMPLETED
                replay = read(url, '/api/chat', request)
                assert replay['task']['task_id'] == generation and replay['reply'] == ACK
                assert [family for family, _ in case.calls] == ['gemma4', 'gemma4', 'qwen35']
            else:
                assert (saved['revision'], saved['turns']) == (0, [])
                assert case.background.pending_background_count() == 0
                assert len(case.calls) == 2
    finally:
        case.doCleanups()
