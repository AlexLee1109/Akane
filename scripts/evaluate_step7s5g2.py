"""Free Gemma routing through the companion, with synthetic, isolated source sessions."""
import argparse
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event
from time import perf_counter
from unittest.mock import patch
from uuid import UUID, uuid4

from scripts.evaluate_step7s5a1 import (CASES as A1, SEED, CancellationToken, append_exchange,
                                       check_model_holders, prepare_case, run_turn)

CASES = Path(__file__).with_name('step7s5g2_cases.json')


@contextmanager
def companion(out):
    out.mkdir(mode=0o700, parents=True)
    os.environ.update(AKANE_NEXT_DATA_DIR=str(out / 'memory'), AKANE_DATA_DIR=str(out / 'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    from app.companion.next_adapter import NextCompanion, SETTINGS as s
    from app.ai.background.l2_memory import local_native_memory, mac_memory

    assert s.next_runtime == 'independent' and s.next_auto_delegation and s.next_async_delegation
    assert s.next_l2_lazy_load and not s.next_l2_concurrent and not s.next_l2_remote_url and s.deliberate_l2
    assert (s.next_l1_context_size, s.next_l2_context_size, s.l2_execution_seconds) == (4096, 2048, 120)
    s.validate_model_files(headers=True)
    for role, path in s.model_files():
        check_model_holders(path, name=role)
    policy = local_native_memory(s.next_l1_model_path, s.next_l2_model_path, 4096, 2048)
    reading = mac_memory()
    policy.check(reading, reading, entry=True, allocation_bytes=policy.gemma_allocation_bytes)
    print('Preflight', reading, flush=True)
    with closing(NextCompanion()) as app:
        assert app.root.resolve() == out / 'memory'
        app.start()
        assert app._native_model.supports_spoken_decisions
        yield app
    for role, path in s.model_files():
        check_model_holders(path, name=role)


def seed(app, case, fixtures):
    from scripts.evaluate_step7s5d import publish

    key, family = case['id'], case['family']
    if key.startswith(('D', 'H')):
        controls = json.loads(A1.read_text())
        _, _, _, user, *extra = next(row for row in controls if row[0] == key)
        case['user'] = user
        inventory = next(row[3] for row in controls if row[0] == 'D06')
        return prepare_case(app, key, extra[0] if extra else None, inventory)
    if 'history' in case:
        append_exchange(app, key, *case['history'])
    if 'approval' in case:
        quote = case['approval']
        turn, _ = append_exchange(app, key + '-source', quote, 'Understood.')
        app.edit_memory(proposal=dict(session_id=key + '-source', source_turn_id=str(turn), text=quote, confirmed=True))
    if 'prior' in case:
        origin = app._session(key + '-source' if case.get('cross') else key)
        publish(app._store, origin, *fixtures['prior'][case['prior']])
    if family == 'ready':
        session = app._session(key)
        task = publish(app._store, session, case['job'], 'The first costs $5 less.', deliver=False)
        app._host.restore_task_findings(session)
        return task.turn_id
    if family == 'failed':
        from app.ai.contracts import ContextRecord, ContextSnapshot, DelegationRequest, DetachedBinding, HistoryEntry
        from app.ai.provenance import SourceAttribution
        from scripts.evaluate_step7s5a1 import PausedWorker

        turn, user, session = uuid4(), case['job'], app._session(key)
        source = SourceAttribution('user', f'{turn}:user')
        app._store.append_turn(session.conversation_id, HistoryEntry(turn, 'user', user, attribution=source),
                               HistoryEntry(turn, 'assistant', "I'll check that."))
        task = DelegationRequest(turn, session.conversation_id, turn, user,
            ContextSnapshot(session.conversation_id, session.revision, profile_id=session.profile_id),
            source_turn_id=turn, source_context=(ContextRecord(user, (source,)),),
            session_created_at=session.created_at,
            detached=DetachedBinding(app._host.runtime_epoch, sha256(user.encode()).hexdigest()))
        app._scheduler.submit_background(session.profile_id, task, PausedWorker(), budget_seconds=5, reserve=True)
        app._scheduler.publish_reserved(session.profile_id, turn, queue_seconds=0.000001)
        assert app.task(key, turn)['status'] == 'failed'
        return
    if 'job' in case:
        turn = prepare_case(app, key, 'pending', case['job'])
        if family == 'cancelled':
            assert app.task(key, turn, cancel=True)['status'] == 'cancelled'
        return turn


def measure(app, case, out):
    key = case['id']
    model = app._native_model
    sample = model._llm.sample
    prefix = []

    def timed(**kwargs):
        token = sample(**kwargs)
        if len(prefix) < 2:
            prefix.append((token, round(perf_counter() - model.last_metrics.started_monotonic, 4)))
        return token

    with patch.object(model._llm, 'sample', timed):
        row = run_turn(app, key, case['user'], seed=SEED)
    native = [e for e in row['trace'] if e['stage'] == 'native_input']
    first = native[0]
    text = first['rendered_prompt']
    (out / (key + '.txt')).write_text(text)
    missing = [s for s in [case['user'], *case.get('need', ())] if s not in text]
    reply, newline, delegate = model._spoken_ids
    guard = row['guarded_repeat']
    if guard:
        route = 'guard'
    elif len(prefix) == 2 and prefix[0][0] == reply and prefix[1][0] == newline:
        route = 'R'
    elif len(prefix) == 2 and prefix[0][0] == delegate and prefix[1][0] in model._spoken_stops:
        route = 'D'
    else:
        route = 'invalid'
    result = row['result']
    task = result.get('task')
    if task:
        assert row['authorized'] and route == 'D'
        stopped = app.task(key, UUID(task['task_id']), cancel=True)
        assert stopped['status'] == 'cancelled' and not stopped['execution']['inference_started']
    assert not app.runtime_status()['l2']['loaded']
    assert all(e['input_token_count'] + e['output_reservation'] <= 4096 for e in native)
    assert first['output_reservation'] == 256
    if task:
        assert len(native) == 2 and native[1]['output_reservation'] == 64
    return dict(id=key, expected=case['route'], route=route, missing=missing,
                sha256=first['rendered_prompt_sha256'], tokens=[e['input_token_count'] for e in native],
                route_s=None if guard or len(prefix) != 2 else prefix[1][1],
                visible_s=round(row['first_visible'], 4) if row['first_visible'] else None,
                stop=row['native']['finish_reason'], authorized=row['authorized'], admitted=bool(task),
                passes=row['passes'], loaded=False, outcome=result['outcome'], public=row['stream'],
                error=result.get('error'))


def evaluate(app, out, partitions, only):
    from app.ai.conversation.interaction import TOKEN_DECISION_GUIDANCE as guide

    fixtures = json.loads(CASES.read_text())
    assert fixtures['seed'] == SEED
    tokens = app._native_model._llm.tokenize
    print('Guide', sha256(guide.encode()).hexdigest(), len(tokens(guide.encode(), add_bos=False, special=False)),
          'base', len(tokens(app._host.interaction._identity.encode(), add_bos=False, special=False)), flush=True)
    for part in partitions:
        for case in fixtures[part]:
            key = case['id']
            if only and key not in only:
                continue
            with app._scheduler.pause_background(cancellation=CancellationToken(uuid4(), Event())):
                family = case['family']
                with app._lock:
                    prior = seed(app, case, fixtures)
                    session = app._session(key)
                    if family == 'ready':
                        pin = uuid4()
                        app._scheduler.pin_result(session.profile_id, prior, pin)
                row = measure(app, case, out)
                if prior:
                    if family == 'ready':
                        with app._lock:
                            app._scheduler.unpin_result(session.profile_id, prior, pin)
                            app._scheduler.invalidate_result(session.profile_id, prior)
                    elif family != 'cancelled':
                        assert app.task(key, prior)['status'] == 'queued'
                        assert app.task(key, prior, cancel=True)['status'] == 'cancelled'
                with (out / 'rows.jsonl').open('a') as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                print(key, row['route'], row['outcome'], row['missing'], flush=True)
                # Only this new synthetic root. Prevent F discovery of earlier test cases.
                with app._lock:
                    app._host.switch_session(app._session_uuid('popup'))
                    app._store.delete_session(session.conversation_id)
                    if case.get('approval') or case.get('cross'):
                        app._store.delete_session(app._session_uuid(key + '-source'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('partitions', nargs='+', choices=('controls', 'dev', 'held'))
    parser.add_argument('--only', nargs='+')
    args = parser.parse_args()
    target = args.out.resolve()
    with companion(target) as app:
        evaluate(app, target, args.partitions, args.only)
