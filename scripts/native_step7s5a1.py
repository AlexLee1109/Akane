"""An unforced, sequential native journey with approved evidence and a durable delivery check."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from unittest.mock import patch
from uuid import UUID, uuid4

from app.ai.reasoning.tasks import QUALIFIED_FINDING_TOKENS
from app.ai.reasoning.findings import QUALIFIED_REASONING_TOKENS
from app.ai.background.l2_memory import check_model_holders
from app.ai.continuity.json_store import JSONContinuityStore
from app.ai.continuity.task_findings import recover_findings
from app.ai.conversation.cancellation import CancellationToken
from app.ai.conversation.native import NativeModel
from scripts.evaluate_step7s5a1 import SEED, append_exchange


def run(root, case='fee'):
    fixture = json.loads(Path(__file__).with_name('step7s5c_cases.json').read_text())['dev'][case]
    task = fixture['task']
    setup = 'earlier' in fixture
    os.environ.update(AKANE_NEXT_DATA_DIR=str(root / 'memory'), AKANE_DATA_DIR=str(root / 'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    from app.companion.next_adapter import NextCompanion
    from app.core.config import SETTINGS

    assert SETTINGS.next_runtime == 'independent' and SETTINGS.next_auto_delegation
    assert SETTINGS.next_async_delegation and SETTINGS.next_l2_lazy_load and SETTINGS.deliberate_l2
    assert not SETTINGS.next_l2_concurrent and not SETTINGS.next_l2_remote_url
    for role, path in SETTINGS.model_files():
        check_model_holders(path, name=role)
    stream, close = NativeModel._stream, NativeModel.close
    events = []

    def observe(model, prompt, **options):
        events.append(model.architecture)
        print(model.architecture, len(prompt.tokens), 'input tokens', model.load_seconds, 'load seconds')
        if model.architecture == 'qwen35':
            data = json.loads(prompt.messages[-1].content)
            assert data['task'] == task
            if 'memory' in fixture:
                assert [quote['text'] for quote in data['approved_memories']] == [fixture['memory']]
            if setup:
                assert fixture['earlier'] in [r['text'] for r in data['recent_dialogue'] if r['speaker'] == 'user']
            assert prompt.reasoning_tokens == QUALIFIED_REASONING_TOKENS
            assert prompt.max_tokens == QUALIFIED_FINDING_TOKENS
            model.seed = 84121
        else:
            model.seed = SEED
        generate = model._llm.generate

        def timed(*args, **kwargs):
            if prompt.reasoning_tokens:
                print('final' if 'grammar' in kwargs else 'private', monotonic())
            return generate(*args, **kwargs)

        try:
            with patch.object(model._llm, 'generate', timed):
                yield from stream(model, prompt, **options)
        finally:
            print(model.architecture, 'reserve', prompt.max_tokens, model.last_metrics)

    def release(model):
        close(model)
        events.append('closed ' + model.architecture)

    with (patch.object(NativeModel, '_stream', observe), patch.object(NativeModel, 'close', release),
          closing(NextCompanion()) as app):
        assert app.root.resolve() == root / 'memory'
        app.start()
        revision = 1
        if 'memory' in fixture:
            quote = fixture['memory']
            turn, _ = append_exchange(app, 'workshop', quote, 'Got it.')
            app.edit_memory(proposal=dict(session_id='workshop', source_turn_id=str(turn), text=quote, confirmed=True))
            revision += 1
        if setup:
            append_exchange(app, 'workshop', fixture['earlier'], 'Ash has two more seats than Elm.')
            append_exchange(app, 'workshop', 'How many seats does the cheaper room have?', 'Elm has 8 seats.')
            revision += 2
        active = app.reserve('workshop', str(uuid4()), include_messages=False, text=task)
        deltas = []
        reply = app.run_turn(active, task, skip_memory=False, on_delta=deltas.append)
        print(task, reply['outcome'], reply['reply'])
        assert ''.join(deltas) == reply['reply'] and reply.get('task'), 'No native admission'
        job = UUID(reply['task']['task_id'])
        profile, session = app._host.session.profile_id, app._host.session.conversation_id
        result = app._scheduler.wait_result(profile, job, timeout=SETTINGS.l2_execution_seconds + 45)
        assert result.payload, (result.status, result.error)
        print('Finding', result.payload.findings[0].text)
        with app._lock:
            assert app._lock.wait_for(lambda: app.task('workshop', job)['status'] == 'consumed'
                                      or app.task('workshop', job).get('delivery_error'), timeout=60)
            assert app.task('workshop', job)['status'] == 'consumed'
            snapshot = app.snapshot('workshop')
            assert (snapshot['revision'], snapshot['version']) == (revision, revision + 1)
            assert [t['role'] for t in snapshot['turns'][-3:]] == ['user', 'assistant', 'assistant']
            delivered = snapshot['turns'][-1]['content']
            print('Delivered', delivered)
    print(events)
    assert events == ['gemma4', 'gemma4', 'closed gemma4', 'qwen35', 'closed qwen35', 'gemma4', 'closed gemma4']
    for role, path in SETTINGS.model_files():
        check_model_holders(path, name=role)
    with JSONContinuityStore(root / 'memory', profile) as store:
        saved = store.snapshot(session, max_recent_turns=4, cancellation=CancellationToken(uuid4(), Event()))
        assert [entry.text for entry in saved.recent[-3:]] == [task, reply['reply'], delivered]
        assert not recover_findings(store, store.get_session(session), uuid4())
        print('Reopened original session. One continuation, no pending redelivery.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', nargs='?', default='fee', choices=['fee', 'train', 'movie', 'inventory'])
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        run(Path(directory).resolve(), args.case)
