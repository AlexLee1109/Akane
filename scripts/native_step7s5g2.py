"""Free native journeys. Observe only public output, structured conclusions and prompt metadata."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import patch
from uuid import UUID, uuid4

from app.ai.conversation.decisions import DelegateDecision, DirectDecision
from app.ai.conversation.native import NativeModel
from scripts.evaluate_step7s5g2 import CASES, SEED, CancellationToken, companion


PAIR = ('We need 18 prints. Jet charges $9 plus $2 each. Ink charges $3 each with a 10% discount '
        'on the entire order above 15 prints. Which is cheaper and by how much?')
JOURNEYS = {
    'natural': [
        ('photo', 'R', 'I took my first decent photo of a heron today. It stood perfectly still for me.'),
        ('photo', 'R', 'What does landscape orientation mean in photography? Just a sentence.'),
        ('photo', 'D', 'I want to print photos for a show. Birch costs $12 setup plus $3 per print. '
         'Ocean charges $4 each with a 15% discount on the whole order at 20 or more. '
         'I have $80. Compare both for 12 and 22 prints, check the budget and give the cheaper choice and savings for each.'),
    ],
    'history': [
        ('new', 'R', 'What did we decide about the Harbor ferry passes for eight trips? How much did it save?'),
        ('new', 'D', 'Please run a new background comparison of the Harbor ferry passes. '
         'Gold now costs $25 flat. Using the old Silver rates, which pass is cheaper for five and nine trips? '
         'Give both totals and savings for each.'),
    ],
    'matched': [
        ('analyze', 'D', 'Please check this in the background. ' + PAIR),
        ('direct', 'R', 'Please answer directly without any background work. ' + PAIR),
    ],
}


def journey(out, mode):
    stream, close = NativeModel._stream, NativeModel.close
    calls, owners = [], []
    earlier = json.loads(CASES.read_text())['prior']['harbor']
    controlled = mode == 'matched'

    def record(row):
        with (out / 'journey.jsonl').open('a') as target:
            target.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(row, flush=True)

    def observe(model, prompt, **options):
        worker = model.architecture == 'qwen35'
        model.seed = 84121 if worker else SEED
        owners.append(model.architecture)
        audit = dict(model=model.architecture, tokens=len(prompt.tokens), reserve=prompt.max_tokens,
                     sha256=sha256(prompt.text.encode()).hexdigest())
        calls.append(audit)
        if worker:
            fields = json.loads(prompt.messages[-1].content)
            assert fields['task'] == text and not controlled
            assert (prompt.reasoning_tokens, prompt.max_tokens, prompt.reasoning_seconds) == (1024, 256, 72)
            audit['task_exact'] = True
            if mode == 'history':
                audit['prior'] = fields.get('historical_analysis', {}).get('conclusion') == earlier[1]
                audit['prior_task'] = earlier[0] in prompt.text
        elif options['exact_spoken']:
            assert text in prompt.text and prompt.max_tokens == 256
            audit['current'] = True
            if mode == 'history':
                audit['prior'] = earlier[1] in prompt.text
                audit['prior_task'] = earlier[0] in prompt.text
        try:
            yield from stream(model, prompt, **options)
        finally:
            metrics = model.last_metrics
            audit.update(stop=metrics.finish_reason, seconds=round(metrics.total_seconds, 3),
                         sampled=metrics.sampled_tokens)
            if worker:
                audit.update(private_count=metrics.reasoning_tokens, final_count=metrics.finding_tokens)

    def release(model):
        close(model)
        owners.append('closed ' + model.architecture)

    with patch.object(NativeModel, '_stream', observe), patch.object(NativeModel, 'close', release), companion(out) as app:
        from app.ai.continuity.json_store import JSONContinuityStore
        from app.ai.continuity.task_findings import _receipts, recover_findings
        from scripts.evaluate_step7s5d import publish

        store, profile = app._store, app._store.profile_id
        if mode == 'history':
            original = app._session('earlier')
            publish(store, original, *earlier)
            with store._locked():
                before = store._load(original.conversation_id)[0], _receipts(store, original)

        delivered = {}
        for key, expected, text in JOURNEYS[mode]:
            calls.clear()
            seen, pieces = [], []

            def visible(delta):
                if not seen and delta.strip():
                    seen.append(round(monotonic() - start, 4))
                pieces.append(delta)

            with (app._scheduler.pause_background(cancellation=CancellationToken(uuid4(), Event()))
                  if controlled else nullcontext()):
                active = app.reserve(key, str(uuid4()), include_messages=False, text=text)
                start = monotonic()
                response = app.run_turn(active, text, skip_memory=False, on_delta=visible)
                task = response.get('task')
                audit = app._host.delegation_status()
                first = audit['passes'][0]
                assert first['mode'] == 'decision'
                if response['outcome'] == 'completed':
                    assert ''.join(pieces) == response['reply']
                route = ('D' if isinstance(first['decision'], DelegateDecision) else
                         'R' if isinstance(first['decision'], DirectDecision) or first['first_visible_seconds'] else 'invalid')
                record(dict(key=key, user=text, expected=expected, route=route, outcome=response['outcome'],
                            authorized=bool(audit.get('authorized')), admitted=bool(task), public=''.join(pieces),
                            visible_s=seen[0] if seen else None, first=calls[0]))
                if not task:
                    assert not app.runtime_status()['l2']['loaded']
                    if controlled:
                        app._host.switch_session(app._session_uuid('popup'))
                        store.delete_session(app._session_uuid(key))
                    continue
                job = UUID(task['task_id'])
                request = audit['authorized'].request
                assert job == active.turn_id and request.task == text
                assert request.source_context[0].sources[0].source_id == f'{job}:user'
                if controlled:
                    stopped = app.task(key, job, cancel=True)
                    assert stopped['status'] == 'cancelled' and not stopped['execution']['inference_started']
                    record(dict(cancelled_before_load=True, ack=calls[1]))
                    # Keep the paired inputs independent of sibling conversation lookup.
                    app._host.switch_session(app._session_uuid('popup'))
                    store.delete_session(app._session_uuid(key))
                    continue
                result = app._scheduler.wait_result(profile, job, timeout=180)
                if not result.payload or not result.payload.findings:
                    status = app.task(key, job)
                    record(dict(status=result.status.value, calls=calls, failure=status.get('failure'),
                                execution=status['execution']))
                    break
                assert result.payload.conversation_id == app._session_uuid(key)
                record(dict(finding=result.payload.findings[0].text, worker=calls[2]))
                with app._lock:
                    assert app._lock.wait_for(lambda: app.task(key, job)['status'] == 'consumed'
                                              or app.task(key, job).get('delivery_error'), timeout=75)
                    status = app.task(key, job)
                    snapshot = app.snapshot(key)
                    if status['status'] != 'consumed':
                        record(dict(delivery_failed=True, calls=calls))
                        break
                    assert snapshot['version'] == snapshot['revision'] + 1
                    assert [m['role'] for m in snapshot['turns'][-3:]] == ['user', 'assistant', 'assistant']
                    assert [c['reserve'] for c in calls] == [256, 64, 256, 384]
                    delivered[job] = app._session_uuid(key)
                    record(dict(delivered=snapshot['turns'][-1]['content'], revision=snapshot['revision'],
                                version=snapshot['version'], ack=calls[1], synthesis=calls[3]))
    with JSONContinuityStore(out / 'memory', profile) as reopened:
        if mode == 'history':
            with reopened._locked():
                assert before == (reopened._load(original.conversation_id)[0], _receipts(reopened, original))
        for session in reopened.list_sessions():
            assert not recover_findings(reopened, session, uuid4())
        with reopened._locked():
            for job, cid in delivered.items():
                assert str(job) in reopened._load(cid)[0]['continuations']
    record(dict(owners=owners, reopened=True, consumed=len(delivered)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('mode', choices=JOURNEYS)
    args = parser.parse_args()
    journey(args.out.resolve(), args.mode)
