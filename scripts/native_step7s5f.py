"""Protected sequential, synthetic profile only. Keep public answers and token counts."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

from scripts.native_step7s5d import (CHANGE, RECALL, NativeModel, SEED, TurnCancellationOwner, _receipts,
                                     check_model_holders, delegate, recover_findings, run)


def journey(root, phase):
    os.environ.update(AKANE_NEXT_DATA_DIR=str(root / 'memory'), AKANE_DATA_DIR=str(root / 'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    if phase == 'first':
        with patch.object(NativeModel, '_sample_spoken', delegate):
            run(root, 'juniper')
        return

    from app.companion.next_adapter import NextCompanion, SETTINGS
    from app.ai.continuity.json_store import JSONContinuityStore
    from scripts.evaluate_step7s5f import (CONFLICT, DEV, FEE, LIMIT, OFFERS, PARA, PROJECT, PUBLIC, append,
                                         juniper, prepare)

    assert not SETTINGS.next_l2_concurrent and not SETTINGS.next_l2_remote_url
    assert SETTINGS.next_auto_delegation and SETTINGS.next_async_delegation and SETTINGS.next_l2_lazy_load
    for role, path in SETTINGS.model_files():
        check_model_holders(path, name=role)
    stream = NativeModel._stream
    calls = []
    expected = ()

    def observe(model, prompt, **options):
        calls.append(model.architecture)
        model.seed = SEED if model.architecture == 'gemma4' else 84121
        print(model.architecture, len(prompt.tokens), 'input', prompt.max_tokens, 'reserve')
        if model.architecture == 'qwen35':
            fields = json.loads(prompt.messages[-1].content)
            assert fields['task'] == CHANGE and fields['historical_analysis']['conclusion'] == prior
            assert LIMIT in [m['text'] for m in fields['approved_memories']]
            assert OFFERS in [m['text'] for m in fields['earlier_conversations']['messages']]
            assert (prompt.reasoning_tokens, prompt.max_tokens, prompt.reasoning_seconds) == (1024, 256, 72)
            print('Verified exact task, limits, offers, prior finding and reserves.')
        elif options['exact_spoken']:
            assert all(s in prompt.text for s in expected), [s for s in expected if s not in prompt.text]
            print('Verified historical inputs before routing.')
        yield from stream(model, prompt, **options)

    def send(key, text, evidence):
        nonlocal expected
        expected = evidence
        active = app.reserve(key, str(uuid4()), include_messages=False, text=text)
        reply = app.run_turn(active, text, skip_memory=False, on_delta=lambda _: None)
        print(key, text, reply['outcome'], reply['reply'])
        return reply.get('task')

    token = TurnCancellationOwner().begin(uuid4())
    with patch.object(NativeModel, '_stream', observe), closing(NextCompanion()) as app:
        assert app.root.resolve() == root / 'memory'
        app.start()
        store = app._store
        a = app._session('workshop')
        if phase == 'judgment':
            assert a.revision == 0
            juniper(store, a, conflict=True)
            append(store, app._session('launch'), *PROJECT)
        with store._locked():
            before = store._load(a.conversation_id)[0], _receipts(store, a)
        first, = before[1]['findings'].values()
        prior = first['finding']['text']
        print('Original archived conclusion', prior)
        assert not recover_findings(store, a, uuid4())
        with app._scheduler.pause_background(cancellation=token):
            probes = [('followup', RECALL, (prior, LIMIT, OFFERS, 'unverified'))]
            if phase == 'judgment':
                probes = [('review', CONFLICT, (FEE, PUBLIC, LIMIT, OFFERS)),
                          ('project', PARA, PROJECT), ('change', DEV[8][1], PROJECT)]
            for key, query, evidence in probes:
                task = send(key, query, evidence)
                if task:
                    print('Unnecessary delegation cancelled before load.')
                    app._scheduler.cancel_background(a.profile_id, UUID(task['task_id']))
        assert 'qwen35' not in calls
        if phase == 'second':
            evidence = (prior, OFFERS, LIMIT)
            task = send('followup', CHANGE, evidence)
            if not task:
                print('Direct answer. Controlling changed route once.')
                with patch.object(NativeModel, '_sample_spoken', delegate):
                    task = send('followup', CHANGE, evidence)
            job = UUID(task['task_id'])
            result = app._scheduler.wait_result(a.profile_id, job, timeout=165)
            assert result.payload, (result.status, result.error)
            print('Worker', result.payload.findings[0].text)
            with app._lock:
                assert app._lock.wait_for(lambda: app.task('followup', job)['status'] == 'consumed'
                                          or app.task('followup', job).get('delivery_error'), timeout=60)
                assert app.task('followup', job)['status'] == 'consumed'
                snapshot = app.snapshot('followup')
                print('Delivered', snapshot['turns'][-1]['content'])
                assert snapshot['version'] == snapshot['revision'] + 1
                b = app._session('followup')
                assert result.payload.conversation_id == b.conversation_id != a.conversation_id
        print('Calls', calls)
    for role, path in SETTINGS.model_files():
        check_model_holders(path, name=role)
    with JSONContinuityStore(root / 'memory', a.profile_id) as store:
        with store._locked():
            assert before == (store._load(a.conversation_id)[0], _receipts(store, a))
        for session in store.list_sessions():
            assert not recover_findings(store, session, uuid4())
        if phase == 'second':
            with store._locked():
                assert set(store._load(b.conversation_id)[0]['continuations']) == {str(job)}
            c = store.create_session()
            analysis = prepare(store, c, CHANGE, token).context.l3_projection.analysis
            assert analysis.task_id == job and analysis.finding.text == result.payload.findings[0].text
        print('Restart verified, original unchanged, no pending work.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('first', 'second', 'judgment'))
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    journey(args.root.resolve(), args.phase)
