"""One unforced, sequential native journey with approved evidence and a durable delivery check."""

from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
from uuid import UUID, uuid4

from app.ai.background.l2_memory import check_model_holders
from app.ai.continuity.json_store import JSONContinuityStore
from app.ai.continuity.task_findings import recover_findings
from app.ai.conversation.cancellation import CancellationToken
from app.ai.conversation.native import NativeModel
from scripts.evaluate_step7s5a1 import SEED, append_exchange

LIMIT = 'The Juniper workshop budget is $65 and we need at least 9 seats.'
OPTIONS = 'Juniper workshop rooms: Elm has 8 seats for $40, Ash has 10 seats for $60.'
TASK = ('Please delegate this Juniper workshop cost comparison in the background. '
        'Use the approved Juniper workshop budget and seat requirement. '
        'Compare Elm and Ash against both limits with no fee and with a mandatory $7 fee per room. '
        'For each scenario give the qualifying rooms and the amount left or over budget. Keep it brief.')


def run(root):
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
        print(model.architecture, len(prompt.tokens), 'input tokens')
        if model.architecture == 'qwen35':
            data = json.loads(prompt.messages[-1].content)
            assert data['task'] == TASK
            assert [quote['text'] for quote in data['approved_memories']] == [LIMIT]
            assert OPTIONS in [record['text'] for record in data['recent_dialogue'] if record['speaker'] == 'user']
            assert (prompt.reasoning_tokens, prompt.max_tokens) == (1024, 256)
            print('Worker task and approved quote match.')
        yield from stream(model, prompt, **options)

    def release(model):
        close(model)
        events.append('closed ' + model.architecture)

    with (patch.object(NativeModel, '_stream', observe), patch.object(NativeModel, 'close', release),
          closing(NextCompanion()) as app):
        assert app.root.resolve() == root / 'memory'
        app.start()
        turn, _ = append_exchange(app, 'workshop', LIMIT, 'Got it.')
        app.edit_memory(proposal=dict(session_id='workshop', source_turn_id=str(turn), text=LIMIT, confirmed=True))
        append_exchange(app, 'workshop', OPTIONS, 'Ash has two more seats than Elm.')
        append_exchange(app, 'workshop', 'How many seats does the cheaper room have?', 'Elm has 8 seats.')
        app._native_model.seed = SEED
        active = app.reserve('workshop', str(uuid4()), include_messages=False, text=TASK)
        deltas = []
        reply = app.run_turn(active, TASK, skip_memory=False, on_delta=deltas.append)
        print(TASK, reply['outcome'], reply['reply'])
        assert ''.join(deltas) == reply['reply'] and reply.get('task'), 'No native admission'
        job = UUID(reply['task']['task_id'])
        profile, session = app._host.session.profile_id, app._host.session.conversation_id
        result = app._scheduler.wait_result(profile, job, timeout=165)
        assert result.payload, (result.status, result.error)
        print('Finding', result.payload.findings[0].text)
        with app._lock:
            assert app._lock.wait_for(lambda: app.task('workshop', job)['status'] == 'consumed'
                                      or app.task('workshop', job).get('delivery_error'), timeout=60)
            assert app.task('workshop', job)['status'] == 'consumed'
            snapshot = app.snapshot('workshop')
            assert (snapshot['revision'], snapshot['version']) == (4, 5)
            assert [t['role'] for t in snapshot['turns'][-3:]] == ['user', 'assistant', 'assistant']
            delivered = snapshot['turns'][-1]['content']
            print('Delivered', delivered)
    print(events)
    assert events == ['gemma4', 'gemma4', 'closed gemma4', 'qwen35', 'closed qwen35', 'gemma4', 'closed gemma4']
    for role, path in SETTINGS.model_files():
        check_model_holders(path, name=role)
    with JSONContinuityStore(root / 'memory', profile) as store:
        saved = store.snapshot(session, max_recent_turns=4, cancellation=CancellationToken(uuid4(), Event()))
        assert [entry.text for entry in saved.recent[-3:]] == [TASK, reply['reply'], delivered]
        assert not recover_findings(store, store.get_session(session), uuid4())
        print('Reopened original session. One continuation, no pending redelivery.')


if __name__ == '__main__':
    with TemporaryDirectory() as directory:
        run(Path(directory).resolve())
