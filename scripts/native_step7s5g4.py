"""Unforced 7S5G.4 handoff, followed by ordinary dialogue and a cold store check."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import sleep
from unittest.mock import patch
from uuid import UUID, uuid4


def run(out, fresh):
    os.environ.update(AKANE_NEXT_DATA_DIR=str(out/'memory'), AKANE_DATA_DIR=str(out/'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    from app.ai.background.l2_memory import mac_memory
    from app.ai.continuity.task_findings import _receipts
    from app.ai.conversation.decisions import DelegateDecision
    from scripts.evaluate_step7s5g2 import companion
    from scripts.evaluate_step7s5g4 import b, f, CHANGE, SEED, preflight, check_model_holders

    policy, start = preflight('L1')
    policy.check(start, start, entry=True, allocation_bytes=policy.qwen_allocation_bytes)
    limit = 'Our total museum ticket budget is $100.'
    offers = 'Museum tickets cost $6 per visitor plus one $8 group fee.'
    prior = 'For 12 visitors the museum tickets cost $80 with $20 left.'
    text = ('Please check this in the background. Our museum trip has grown from 12 to 16 visitors. '
            'Use the earlier museum ticket prices and approved budget. Can we afford tickets for everyone? '
            'Give the new total and budget margin.'
            if fresh else CHANGE)
    calls = []
    readings = [start]
    stream, close = b.NativeModel._stream, b.NativeModel.close

    def measured_memory():
        reading = mac_memory()
        readings.append(reading)
        return reading

    def record(**row):
        with (out/'journey.jsonl').open('a') as file:
            print(json.dumps(dict(**row, memory=asdict(mac_memory())), ensure_ascii=False), file=file)
        print(row, flush=True)

    def observe(model, prompt, **kw):
        worker = model.architecture == 'qwen35'
        model.seed = 84121 if worker else SEED
        index = len(calls)
        calls.append(model.architecture)
        (out/f'input-{index}.txt').write_text(prompt.text)
        audit = dict(call=index, model=model.architecture, tokens=len(prompt.tokens), reserve=prompt.max_tokens,
                     exact=text in prompt.text, sha256=sha256(prompt.text.encode()).hexdigest())
        audit.update(approval=(limit if fresh else f.LIMIT) in prompt.text,
                     offers=(offers if fresh else f.OFFERS) in prompt.text,
                     prior=(prior if fresh else f.PRIOR) in prompt.text)
        if worker:
            assert json.loads(prompt.messages[-1].content)['task'] == text
            assert (prompt.reasoning_tokens, prompt.max_tokens, prompt.reasoning_seconds) == (1024, 256, 72)
        try:
            yield from stream(model, prompt, **kw)
        finally:
            m = model.last_metrics
            record(**audit, stop=m.finish_reason, seconds=round(m.total_seconds,3), sampled=m.sampled_tokens,
                   private_count=m.reasoning_tokens, final_count=m.finding_tokens)

    def release(model):
        close(model)
        record(closed=model.architecture)

    def send(user):
        active = app.reserve('current', str(uuid4()), include_messages=False, text=user)
        response = app.run_turn(active, user, skip_memory=False, on_delta=lambda _: None)
        audit = app._host.delegation_status()
        task = response.get('task')
        record(user=user, delegated=isinstance(audit['passes'][0]['decision'], DelegateDecision),
               authorized=bool(audit.get('authorized')), admitted=bool(task), outcome=response['outcome'],
               public=response['reply'])
        if task:
            assert audit['authorized'].request.task == user and UUID(task['task_id']) == active.turn_id
        return task

    with (patch.object(b.NativeModel, '_stream', observe), patch.object(b.NativeModel, 'close', release),
          patch('app.companion.next_adapter.mac_memory', measured_memory), companion(out) as app):
        store, profile = app._store, app._store.profile_id
        original = app._session('earlier')
        if fresh:
            turn = f.append(store, original, limit, 'Understood.')
            app.edit_memory(proposal=dict(session_id='earlier', source_turn_id=str(turn), text=limit, confirmed=True))
            f.append(store, original, offers, 'Understood.')
            old = 'How much are museum tickets for 12 visitors against our museum ticket budget?'
            evidence = f.select(store, store.get_session(original.conversation_id), old, b.TurnCancellationOwner().begin(uuid4()), 'L2')[1]
            f.publish(store, original, old, prior, evidence)
        else:
            f.juniper(store, original, conflict=False)
        with store._locked():
            before = store._load(original.conversation_id)[0], _receipts(store, original)
        session = app._session('current')
        task = send(text)
        if task:
            job = UUID(task['task_id'])
            result = app._scheduler.wait_result(profile, job, timeout=190)
            finding = result.payload.findings[0] if result.payload and result.payload.findings else None
            record(status=result.status.value, finding=finding.text if finding else None,
                   used=len(finding.sources)-2 if finding else 0,
                   failure=app.task('current', job).get('failure'), foreground=app._l1_lifecycle)
            if finding:
                with app._lock:
                    app._lock.wait_for(lambda: app.task('current', job)['status'] == 'consumed'
                                       or app.task('current', job).get('delivery_error'), timeout=80)
                    status = app.task('current', job)
                    snapshot = app.snapshot('current')
                    record(consumed=status['status']=='consumed', revision=snapshot['revision'],
                           version=snapshot['version'], delivery_error=status.get('delivery_error'),
                           delivered=snapshot['turns'][-1]['content'] if status['status']=='consumed' else None)
            check_model_holders(b.SETTINGS.next_l2_model_path)
            if not app.foreground_ready:
                sleep(7)
            reading = mac_memory()
            sleep(2)
            current = mac_memory()
            if current.pressure == 1 and reading.pressure == 1:
                policy.check(current, reading, entry=not app.foreground_ready,
                             allocation_bytes=0 if app.foreground_ready else policy.gemma_allocation_bytes)
                extra = send('What is a good name for a sleepy orange cat? Just one suggestion, please answer directly.')
                if extra:
                    app.task('current', UUID(extra['task_id']), cancel=True)
            record(restored=app.foreground_ready, lifecycle=app._l1_lifecycle)
    record(holders_released=True, peak_pressure=max(r.pressure for r in readings),
           minimum_pool=min(r.available_vm_bytes for r in readings),
           swap_growth=max(r.swap_mib for r in readings)-start.swap_mib,
           pageout_growth=max(r.pageout_mib for r in readings)-start.pageout_mib)
    with b.JSONContinuityStore(out/'memory', profile) as store:
        target = store.get_session(session.conversation_id)
        pending = f.recover_findings(store, target, uuid4())
        with store._locked():
            data = store._load(target.conversation_id)[0]
            assert before == (store._load(original.conversation_id)[0], _receipts(store, original))
            try:
                archived = len(_receipts(store, target)['findings'])
            except FileNotFoundError:
                archived = 0
            record(reopened=True, continuations=len(data.get('continuations', {})), pending=len(pending),
                   archived=archived, revision=target.revision)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--fresh', action='store_true')
    args = parser.parse_args()
    run(args.out.resolve(), args.fresh)
