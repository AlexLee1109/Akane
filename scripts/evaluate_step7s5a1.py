"""Measure genuine first-pass routing through a disposable native companion."""

import argparse
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import patch
from uuid import UUID, uuid4

from app.ai.background.l2_memory import check_model_holders, local_native_memory, mac_memory
from app.ai.contracts import ContextRecord, ContextSnapshot, DelegationRequest, DetachedBinding, HistoryEntry
from app.ai.conversation.cancellation import CancellationToken
from app.ai.conversation.decisions import DelegateDecision, DirectDecision
from app.ai.prompt_diagnostics import capture_prompt_diagnostics

ROOT = Path(__file__).resolve().parents[1]
CASES = Path(__file__).with_name('step7s5a1_cases.json')
SEED = 320
MEMORY = 'I prefer amber for my workshop inventory labels.'


def append_exchange(app, key, user, reply):
    session, turn = app._session(key), uuid4()
    entries = HistoryEntry(turn, 'user', user), HistoryEntry(turn, 'assistant', reply)
    app._store.append_turn(session.conversation_id, *entries,
                           expected_revision=session.revision, expected_created_at=session.created_at)
    return turn, entries[0].source


class PausedWorker:
    def execute(self, request, *, cancellation):
        raise AssertionError('The routing benchmark unexpectedly dispatched a fixture task.')


def prepare_case(app, key, context, inventory):
    if context == 'chips':
        append_exchange(app, key, 'what chips do i like?', 'Salt and vinegar, if I recall correctly.')
    elif context == 'juniper':
        append_exchange(app, key, 'The Juniper workshop budget is $65 and we need at least 9 seats.',
                        'Got it.')
        append_exchange(app, key, 'Juniper workshop rooms: Elm has 8 seats for $40, Ash has 10 seats for $60.',
                        'Ash has two more seats than Elm.')
        append_exchange(app, key, 'How many seats does the cheaper room have?', 'Elm has 8 seats.')
    elif context in ('pending', 'failed'):
        if context == 'failed':
            inventory = ('Please check my connection in the background. Arrival at 4:50, walk eight minutes, '
                         'doors close at 5. How much time is left?')
        turn, source = append_exchange(app, key, inventory, "I'll check that.")
        session = app._session(key)
        task = DelegationRequest(
            turn, session.conversation_id, turn, inventory,
            ContextSnapshot(session.conversation_id, session.revision - 1, profile_id=session.profile_id),
            source_turn_id=turn, source_context=(ContextRecord(inventory, (source,)),),
            session_created_at=session.created_at,
            detached=DetachedBinding(app._host.runtime_epoch, sha256(inventory.encode()).hexdigest()),
        )
        app._scheduler.submit_background(session.profile_id, task, PausedWorker(), budget_seconds=5, reserve=True)
        app._scheduler.publish_reserved(session.profile_id, turn, queue_seconds=60 if context == 'pending' else 0.000001)
        if context == 'failed':
            assert app.task(key, turn)['status'] == 'failed'
            return None
        return turn
    return None


def run_turn(app, key, request, *, seed):
    app._native_model.seed = seed
    active = app.reserve(key, key, include_messages=False, text=request)
    session = app._host.session
    events = []
    # Observe only the first two candidate logits, before the binding samples.
    binding = app._native_model._llm
    reply, separator, delegate = app._native_model._spoken_ids
    sample = binding.sample
    scores, deltas, visible = {}, [], []

    def observe(**kwargs):
        if not scores:
            logits = binding._ctx.get_logits_ith(-1)
            scores.update(reply=logits[reply], delegate=logits[delegate])
        return sample(**kwargs)

    def show(delta):
        if not visible and delta.strip():
            visible.append(monotonic() - start)
        deltas.append(delta)

    start = monotonic()
    with patch.object(binding, 'sample', observe), capture_prompt_diagnostics(
            request_id=key, generation_id=active.turn_id, session_id=session.conversation_id,
            profile_id=session.profile_id, observer=events.append, include_exact=True):
        result = app.run_turn(active, request, skip_memory=False, on_delta=show)
    if result['outcome'] == 'completed':
        assert ''.join(deltas) == result['reply']
    audit = app._host.delegation_status()
    first = audit['passes'][0]
    decision = first['decision']
    native = [event for event in events if event['stage'] == 'native_input']
    assert native
    guarded_repeat = first['mode'] == 'plain'
    if guarded_repeat:
        assert native[0]['entrypoint'] == 'create_completion' and native[0]['prompt_mode'] == 'plain'
        assert any(status.repeats_request for status in app._host.last_request.context.task_statuses)
    else:
        assert native[0]['entrypoint'] == 'generate' and native[0]['prompt_mode'] == 'decision'
    assert first['metrics'] is not None and first['metrics'].sampled_tokens > 0
    if isinstance(decision, DelegateDecision) and first['metrics'].finish_reason == 'stop':
        route = 'delegate'
    elif isinstance(decision, DirectDecision) or first['first_visible_seconds'] is not None:
        # Public speech can start only after R and newline. It may still hit the output cap.
        route = 'reply'
    else:
        route = 'invalid'
    authorized = audit.get('authorized')
    if authorized:
        assert authorized.request.task == request
        assert authorized.request.source_context[0].text == request
        assert authorized.request.source_context[0].sources[0].source_id == f'{active.turn_id}:user'
    return {
        'case': key, 'user': request, 'first_visible': next(iter(visible), None),
        'stream': ''.join(deltas), 'ids': [reply, separator, delegate], 'raw_logits': {} if guarded_repeat else scores, 'route': route, 'result': result,
        'decision': asdict(decision) if decision is not None else None,
        'authorized': authorized is not None, 'guarded_repeat': guarded_repeat, 'native': asdict(first['metrics']),
        'passes': len(audit['passes']), 'trace': events,
    }


def routing(app, out, partition, seed, only):
    cases = json.loads(CASES.read_text())
    inventory = next(case[3] for case in cases if case[1] == 'repeat')
    if partition != 'heldout':
        turn, _ = append_exchange(app, 'memory-source', MEMORY, 'I like that choice.')
        app.edit_memory(None, proposal={'session_id': 'memory-source', 'source_turn_id': str(turn),
                                        'text': MEMORY, 'confirmed': True})
    for key, category, expected, user, *extra in cases:
        if only and key not in only or partition == 'matched' and key.startswith('H') or (
                partition == 'heldout' and not key.startswith('H')):
            continue
        with app._scheduler.pause_background(cancellation=CancellationToken(uuid4(), Event())):
            origin = prepare_case(app, key, extra[0] if extra else None, inventory)
            row = run_turn(app, key, user, seed=seed)
            created = row['result'].get('task')
            if origin:
                assert app.task(key, origin)['status'] == 'queued'
            if created:
                assert row['authorized'] and row['route'] == 'delegate'
                stopped = app.task(key, UUID(created['task_id']), cancel=True)
                assert stopped['status'] == 'cancelled' and not stopped['execution']['inference_started']
            if origin:
                stopped = app.task(key, origin, cancel=True)
                assert stopped['status'] == 'cancelled' and not stopped['execution']['inference_started']
            assert not app.runtime_status()['l2']['loaded']
        row.update(category=category, expected=expected, fixture=extra[0] if extra else None, seed=seed)
        with (out / 'routing.jsonl').open('a') as stream:
            stream.write(json.dumps(row, default=str) + '\n')
        print(key, expected, row['route'], row['result']['outcome'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--partition', choices=('all', 'matched', 'heldout'), default='all')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--only', nargs='+', default=())
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(mode=0o700, parents=True)
    os.environ.update(AKANE_NEXT_DATA_DIR=str(out / 'memory'), AKANE_DATA_DIR=str(out / 'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    from app.companion.next_adapter import NextCompanion
    from app.core.config import SETTINGS

    assert SETTINGS.next_runtime == 'independent' and SETTINGS.next_auto_delegation
    assert SETTINGS.next_async_delegation and SETTINGS.next_l2_lazy_load and not SETTINGS.next_l2_remote_url
    assert not SETTINGS.next_l2_concurrent and SETTINGS.deliberate_l2
    assert (SETTINGS.next_l1_context_size, SETTINGS.next_l2_context_size, SETTINGS.l2_execution_seconds) == (4096, 2048, 120)
    files = SETTINGS.model_files()
    for role, path in files:
        check_model_holders(path, name=role)
    policy = local_native_memory(SETTINGS.next_l1_model_path, SETTINGS.next_l2_model_path,
                                 SETTINGS.next_l1_context_size, SETTINGS.next_l2_context_size)
    reading = mac_memory()
    policy.check(reading, reading, entry=True, allocation_bytes=policy.gemma_allocation_bytes)
    scope = [CASES, Path(__file__), ROOT / 'app/ai/conversation/character.md', ROOT / 'app/ai/conversation/conversation.md',
             *sorted((ROOT / 'app/ai/conversation').glob('*.py')), ROOT / 'app/ai/host.py']
    (out / 'manifest.json').write_text(json.dumps({
        'startup': SETTINGS.runtime_configuration(), 'preflight': asdict(reading),
        'models': {role: {'path': str(path), 'bytes': path.stat().st_size, 'inode': path.stat().st_ino,
                           'mtime_ns': path.stat().st_mtime_ns} for role, path in files},
        'sources': {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in scope},
        'seed': args.seed,
    }, default=str, indent=2) + '\n')
    with closing(NextCompanion()) as app:
        assert app.root.resolve() == out / 'memory'
        app.start()
        assert app._native_model.supports_spoken_decisions
        routing(app, out, args.partition, args.seed, args.only)
    for role, path in files:
        check_model_holders(path, name=role)


if __name__ == '__main__':
    main()
