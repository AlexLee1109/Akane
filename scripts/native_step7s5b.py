"""One protected sequential journey. Print public answers and counts only."""

from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID, uuid4

from app.ai.background.l2_memory import check_model_holders, mac_memory
from app.ai.conversation.decisions import DelegateDecision
from app.ai.conversation.native import NativeModel

DRINK = 'My favorite warm drink is jasmine tea.'
HIKING = 'The best hiking trail is Fern Ridge.'
LIMIT = 'The Juniper workshop budget is $65 and we need at least 9 seats.'
OPTIONS = 'Juniper workshop rooms: Elm has 8 seats for $40, Ash has 10 seats for $60.'
TASK = ('Please check the Juniper workshop rooms in the background against the workshop budget and '
        'seat requirement we discussed. Which room qualifies and how much money would be left? Keep it brief.')


def run(root):
    os.environ.update(AKANE_NEXT_DATA_DIR=str(root / 'memory'), AKANE_DATA_DIR=str(root / 'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    from app.companion.next_adapter import NextCompanion
    from app.core.config import SETTINGS

    assert SETTINGS.next_auto_delegation and SETTINGS.next_async_delegation and SETTINGS.deliberate_l2
    assert not SETTINGS.next_l2_concurrent and SETTINGS.next_l2_lazy_load and not SETTINGS.next_l2_remote_url
    assert (SETTINGS.next_l1_context_size, SETTINGS.next_l2_context_size) == (4096, 2048)
    for role, path in SETTINGS.model_files():
        check_model_holders(path, name=role)
    print(mac_memory(), flush=True)
    stream, close = NativeModel._stream, NativeModel.close

    def observe(model, prompt, **options):
        if model.architecture == 'qwen35':
            data = json.loads(prompt.messages[-1].content)
            assert data['task'] == TASK
            assert [r['text'] for r in data['recent_dialogue'] if r['speaker'] == 'user'] == [LIMIT, OPTIONS]
            assert (prompt.reasoning_tokens, prompt.max_tokens) == (1024, 256)
            print('Exact task and both constraints verified', flush=True)
        try:
            yield from stream(model, prompt, **options)
        finally:
            metrics = model.last_metrics
            print(model.architecture, len(prompt.tokens), 'reused', metrics.reused_prompt_tokens,
                  'sampled', metrics.sampled_tokens, metrics.finish_reason,
                  'drink', DRINK in prompt.text, 'hiking', HIKING in prompt.text, flush=True)

    def release(model):
        close(model)
        print('released', model.architecture, flush=True)

    def send(session, text):
        app._native_model.seed = 320
        active = app.reserve(session, str(uuid4()), include_messages=False, text=text)
        result = app.run_turn(active, text, skip_memory=False, on_delta=lambda _: None)
        print(text, result['outcome'], result['reply'], flush=True)
        assert result['outcome'] == 'completed'
        if text != TASK:
            assert not result.get('task')
        return active.turn_id, result.get('task')

    with closing(NextCompanion()) as app, patch.object(NativeModel, '_stream', observe), patch.object(NativeModel, 'close', release):
        assert app.root.resolve() == root / 'memory'
        app.start()
        for quote in (DRINK, HIKING):
            turn, _ = send('notes', quote)
            app.edit_memory(proposal=dict(session_id='notes', source_turn_id=str(turn), text=quote, confirmed=True))
        send('recall', 'Which hot beverage do I like best?')
        send('recall', 'What color is a ripe lemon?')
        send('popup', LIMIT)
        send('popup', OPTIONS)
        send('popup', 'How many seats does the cheaper room have?')
        def delegate(model, prompt, metrics, stop, token):
            assert TASK in prompt.text
            token.raise_if_cancelled()
            metrics.finish_reason = 'stop'
            yield DelegateDecision(None, ('u0',))

        # Only the route signal is controlled. Authorization, acknowledgment,
        # reasoning, validation, scheduling and automatic delivery stay live.
        with patch.object(NativeModel, '_sample_spoken', delegate):
            _, receipt = send('popup', TASK)
        assert receipt
        job = UUID(receipt['task_id'])
        result = app._scheduler.wait_result(app._host.session.profile_id, job, timeout=165)
        assert result.payload, (result.status, result.error)
        print('Finding', result.payload.findings[0].text, flush=True)
        with app._lock:
            assert app._lock.wait_for(lambda: app.task('popup', job)['status'] == 'consumed'
                                      or app.task('popup', job).get('delivery_error'), timeout=60)
            assert app.task('popup', job)['status'] == 'consumed'
            snapshot = app.snapshot('popup')
            assert (snapshot['revision'], snapshot['version']) == (4, 5)
            assert [t['role'] for t in snapshot['turns'][-3:]] == ['user', 'assistant', 'assistant']
            print('Delivered', snapshot['turns'][-1]['content'], flush=True)
    for role, path in SETTINGS.model_files():
        check_model_holders(path, name=role)


if __name__ == '__main__':
    with TemporaryDirectory() as directory:
        run(Path(directory).resolve())
