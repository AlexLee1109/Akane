"""Reopen a real sequential 7S5A.1 delivery. Only public answers, evidence checks and counts."""
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID, uuid4

from app.ai.contracts import GenerationInfo
from app.ai.continuity.compaction import JSONSummaryStore
from app.ai.continuity.compaction_contracts import CompactionLimits
from app.ai.continuity.segment_contracts import SegmentCandidate
from app.ai.continuity.task_findings import _receipts, recover_findings
from app.ai.conversation.cancellation import TurnCancellationOwner
from app.ai.conversation.decisions import DelegateDecision
from scripts.native_step7s5a1 import NativeModel, SEED, append_exchange, check_model_holders, run

RECALL = 'Which room did we settle on for the Juniper workshop, and how much was left?'
CHANGE = ('Please delegate a new comparison of the Juniper workshop rooms in the background. '
          'There is now a mandatory $7 fee per room. Using the approved budget and seat requirement, '
          'which room qualifies now? Give the totals and margins briefly.')


def delegate(model, prompt, metrics, stop, token):
    token.raise_if_cancelled()
    metrics.finish_reason = 'stop'
    yield DelegateDecision(None, ('u0',))


def journey(root):
    # Reuse the qualified journey with only the initial decision controlled.
    with patch.object(NativeModel, '_sample_spoken', delegate):
        run(root, 'juniper')
    follow_up()


def follow_up():
    from app.companion.next_adapter import NextCompanion, SETTINGS

    def send(text):
        active = app.reserve('workshop', str(uuid4()), include_messages=False, text=text)
        response = app.run_turn(active, text, skip_memory=False, on_delta=lambda _: None)
        print(text, response['outcome'], response['reply'])
        assert response['outcome'] == 'completed'
        return response.get('task')

    stream = NativeModel._stream
    events = []

    def observe(model, prompt, **options):
        events.append(model.architecture)
        model.seed = SEED if model.architecture == 'gemma4' else 84121
        print(model.architecture, 'input', len(prompt.tokens), 'reserve', prompt.max_tokens,
              'historical', 'historical_analysis' in prompt.text)
        if model.architecture == 'qwen35':
            fields = json.loads(prompt.messages[-1].content)
            assert fields['task'] == CHANGE
            assert fields['historical_analysis']['conclusion'] == prior
            assert fixture['memory'] in [m['text'] for m in fields['approved_memories']]
            assert fixture['earlier'] in [m['text'] for m in fields['recent_dialogue']]
            assert (prompt.reasoning_tokens, prompt.max_tokens) == (1024, 256)
            print('Exact new task, approved limits, offers and prior conclusion confirmed.')
        elif options['exact_spoken']:
            assert 'historical_analysis' in prompt.text and prior in prompt.text
        yield from stream(model, prompt, **options)

    fixture = json.loads(Path(__file__).with_name('step7s5c_cases.json').read_text())['dev']['juniper']
    with closing(NextCompanion()) as app, patch.object(NativeModel, '_stream', observe):
        app.start()
        session = app._session('workshop')
        store, cid = app._store, session.conversation_id
        assert store.profile_id == session.profile_id and not recover_findings(store, session, uuid4())
        with store._locked():
            archive = _receipts(store, session)
        first, = archive['findings'].values()
        prior = first['finding']['text']
        for user, answer in (('What color is a lemon?', 'Yellow.'), ('What about a lime?', 'Green.')):
            append_exchange(app, 'workshop', user, answer)
        # Cover the original exchange without leaking its conclusion in the fixture summary.
        summaries, limits = JSONSummaryStore(store), CompactionLimits()
        token = TurnCancellationOwner().begin(uuid4())
        capture = summaries.capture_segment(cid, max_exchanges=4, limits=limits, cancellation=token)
        assert capture.end == 4
        candidate = SegmentCandidate('A workshop comparison was requested.', 4, datetime.now(timezone.utc),
                                     'fixture', None, 256, 64, GenerationInfo(300, 64, 64, 1, 2))
        summaries.commit_segment(capture, candidate, checkpoint_id=uuid4(), limits=limits, cancellation=token)
        print('Reopened and compacted. Unforced recall followed by unforced changed request.')
        with app._scheduler.pause_background(cancellation=token):
            extra = send(RECALL)
            if extra:
                print('Recall routed to worker. Cancelling unnecessary work.')
                app._scheduler.cancel_background(session.profile_id, UUID(extra['task_id']))
        assert 'qwen35' not in events
        receipt = send(CHANGE)
        if not receipt:
            print('Changed task stayed direct. Controlling only its route on retry.')
            with patch.object(NativeModel, '_sample_spoken', delegate):
                receipt = send(CHANGE)
        job = UUID(receipt['task_id'])
        result = app._scheduler.wait_result(session.profile_id, job, timeout=165)
        assert result.payload, (result.status, result.error)
        print('Finding', result.payload.findings[0].text)
        with app._lock:
            assert app._lock.wait_for(lambda: app.task('workshop', job)['status'] == 'consumed'
                                      or app.task('workshop', job).get('delivery_error'), timeout=60)
            assert app.task('workshop', job)['status'] == 'consumed'
            snapshot = app.snapshot('workshop')
            print('Delivered', snapshot['turns'][-1]['content'])
            assert snapshot['version'] == snapshot['revision'] + 2
            assert not recover_findings(store, store.get_session(cid), uuid4())
            print('Two assistant continuations, no pending delivery.', events)
    for role, path in SETTINGS.model_files():
        check_model_holders(path, name=role)


if __name__ == '__main__':
    with TemporaryDirectory() as directory:
        journey(Path(directory).resolve())
