"""7S5G.4 synthetic analytical trials. Use a fresh temporary directory, sequential loads only."""
import argparse
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from threading import Event
from time import sleep
from uuid import NAMESPACE_URL, uuid4, uuid5

from app.ai.background.l2_memory import check_model_holders, guard_sequential_work, local_native_memory, mac_memory
from app.ai.background.native import _finding_text
from app.ai.background.scheduler import InferenceScheduler
from app.ai.contracts import DelegationResult, DetachedBinding, TaskReference, required_finding_sources
from app.ai.continuity.task_findings import archive_finding, check_reasoning_context
from app.ai.conversation import interaction
from app.ai.conversation.decisions import DelegateDecision
from app.ai.reasoning.tasks import PRODUCTION_AUTODELEGATION_LIMITS
from app.ai.detached import validated_finding
from scripts import evaluate_step7s5b as b, evaluate_step7s5e as e, evaluate_step7s5f as f
from scripts.evaluate_step7s5a1 import SEED
from scripts.native_step7s5d import CHANGE
from scripts.native_step7s5g2 import JOURNEYS

FRESH = json.loads(Path(__file__).with_name('step7s5g4_cases.json').read_text())
PROFILE = uuid5(NAMESPACE_URL, 'akane-7s5g4')


def cases(split):
    if split in FRESH:
        for name, item in FRESH[split].items():
            for variant in ('good', 'bad'):
                yield name+'-'+variant, item['task'], item[variant], item.get('prior'), ''
        return
    yield 'fee-good', CHANGE, 'Neither qualifies. Elm costs $47, $18 under but has only eight seats. Ash seats ten but costs $67, $2 over.', None, ''
    yield 'fee-bad', CHANGE, f.PUBLIC, None, ''
    yield 'fee-part', CHANGE, 'Neither qualifies. Elm lacks seats and Ash is over budget.', None, ''
    yield 'conflict', f.CONFLICT, f.FEE, None, ''
    for name, task, answer, _, *extra in (*e.cases('dev'), *e.cases('held')):
        if name in ('movie', 'train', 'workshopM', 'workshopA', 'inventory', 'missing', 'freight', 'shuttle'):
            yield name, task, answer, None, extra[1] if extra else ''
            if name == 'freight':
                yield 'freight-good', task, 'None works. A only carries 12, B costs $94, C arrives after noon.', None, ''
    task = json.loads(Path('scripts/step7s5c_cases.json').read_text())['held']['kits']['task']
    yield 'kits', task, Path('docs/STEP7S5C_NATIVE_RESULTS.md').read_text().rsplit('```text\n', 1)[1].split('\n```')[0], None, ''


def seed(store, name, prior=None):
    session = store.create_session(uuid5(PROFILE, name))
    if name.startswith('fee') or name == 'conflict':
        f.juniper(store, store.create_session(), conflict=name == 'conflict')
    if prior:
        f.publish(store, store.create_session(), *prior)
    if name == 'inventory':
        quote = json.loads(Path('scripts/step7s5c_cases.json').read_text())['dev']['inventory']['memory']
        b.seed(store, b.Case(name, '', quotes=(quote,)), token())
    return session


def token():
    return b.TurnCancellationOwner().begin(uuid4())


@contextmanager
def host_for(store, session, model, guard=None):
    with ExitStack() as stack:
        front, back = InferenceScheduler(), InferenceScheduler()
        stack.callback(front.shutdown)
        stack.callback(back.shutdown)
        yield b.ConversationHost(PROFILE, session.conversation_id, b.InteractionModel(model, decision_protocol='spoken'),
            front, object(), store=store, background_scheduler=back, asynchronous_delegation=True,
            delegation_limits=PRODUCTION_AUTODELEGATION_LIMITS, automatic_delegation=True, foreground_guard=guard)


def authorize(store, model, case):
    name, task, _, prior, _ = case
    session = seed(store, name, prior)
    owner = b.TurnCancellationOwner().begin(uuid5(PROFILE, name+'-task'))
    with host_for(store, session, model) as host:
        assembly = f.prepare(store, session, task, owner)
        host.last_context_assembly = assembly
        request = b.InteractionRequest(session.conversation_id, owner.turn_id, task, assembly.context, 'decision')
        job = host._authorize_task(DelegateDecision(None, ('u0',)), request, owner).request
        job = replace(job, delivery_turn_id=None, source_turn_id=owner.turn_id, detached=DetachedBinding(
            host.runtime_epoch, sha256(task.encode()).hexdigest(), job.reasoning_context.sources))
        store.append_turn(session.conversation_id, f.HistoryEntry(owner.turn_id, 'user', task, attribution=request.source),
                          f.HistoryEntry(owner.turn_id, 'assistant', 'Accepted.'))
        return job, owner


def prepare(root, selected):
    jobs = {}
    with b.vocabulary('L1') as model:
        for case in selected:
            with b.JSONContinuityStore(root/'source'/case[0], PROFILE) as store:
                jobs[case[0]] = authorize(store, model, case)
    with b.vocabulary('L2') as model:
        for name, task, answer, _, correction in selected:
            job, owner = jobs[name]
            with b.JSONContinuityStore(root/'source'/name, PROFILE) as store:
                context = check_reasoning_context(store, b.JSONMemoryStore(store), job, owner)
                prompt, used = b._fit_automatic_finding(model, job, b.BackgroundLimits(max_output_tokens=256, max_seconds=120),
                    context, deliberate=True, bounded_reasoning=True, cancellation=owner)
                fields = json.loads(prompt.messages[-1].content)
                assert fields['task'] == task and (prompt.reasoning_tokens, prompt.max_tokens) == (1024, 256)
                assert len(prompt.tokens) <= 768
                if name.startswith('fee') or name == 'conflict':
                    assert all(x in prompt.text for x in (f.LIMIT, f.OFFERS))
                if name == 'conflict':
                    assert f.PUBLIC in prompt.text and f.FEE in prompt.text
                if name.startswith('badge'):
                    assert used.analysis
                text = _finding_text(json.dumps({'text':answer}), 2048)
                finding = b.ContextRecord(text, (*required_finding_sources(job), *used.sources))
                result = DelegationResult(job.turn_id, job.conversation_id, job.turn_id, 'completed', (finding,))
                archive_finding(store, job, validated_finding(job, result, 2048), owner)
                session = store.get_session(job.conversation_id)
                if correction:
                    f.append(store, session, correction, 'Understood.')
                restored, = f.recover_findings(store, session, uuid4())
                assert restored[0].reasoning_context.sources == used.sources
                (root/'source'/(name+'.txt')).write_text(prompt.text)
                save(root/'inputs.jsonl', dict(case=name, task=task, finding=text, correction=correction,
                    worker_input=len(prompt.tokens), optional=len(used.sources), evidence=used.evidence(task)))


def save(path, row):
    with path.open('a') as out:
        print(json.dumps(row, ensure_ascii=False), file=out)
    print(row.get('case'), row.get('finish'), flush=True)


def preflight(role):
    paths = dict(b.SETTINGS.model_files())
    for name, path in paths.items():
        check_model_holders(path, name=name)
    policy = local_native_memory(paths['L1'], paths['L2'], 4096, 2048)
    first = mac_memory()
    sleep(2)
    last = mac_memory()
    print('preflight', first, last, flush=True)
    policy.check(last, first, entry=True, allocation_bytes=policy.gemma_allocation_bytes if role == 'L1'
                 else policy.qwen_allocation_bytes)
    return policy, last


def deliver(store, name, model, guard):
    session = store.get_session(uuid5(PROFILE, name))
    with host_for(store, session, model, guard) as host:
        host.restore_task_findings(session)
        key = uuid5(PROFILE, name+'-task')
        error = ''
        try:
            host.deliver_continuation(session, TaskReference(key, host.runtime_epoch), token())
        except ValueError as failure:
            error = str(failure)
        prompt = host.interaction.last_prompt
        with store._locked():
            delivered = store._load(session.conversation_id)[0].get('continuations', {}).get(str(key))
        assert bool(delivered) != bool(error)
        assert bool(f.recover_findings(store, session, uuid4())) == bool(error)
        return prompt, delivered['reply']['content'] if delivered else '', error


def direct(store, name, task, model, guard):
    session = seed(store, name)
    if name == 'clear':
        f.append(store, session, REBIND, 'The function only rebinds its local variable.')
        session = store.get_session(session.conversation_id)
    owner = token()
    request, _ = f.select(store, session, task, owner, 'L1')
    engine = b.InteractionModel(model, decision_protocol='spoken')
    with guard(owner):
        events = list(engine.stream(replace(request, control_mode='plain'), cancellation=owner))
    reply = ''.join(event.text for event in events if event.kind == 'reply_text_delta')
    return engine.last_prompt, reply, next((e.message for e in events if e.kind == 'reply_failed'), '')


REBIND = 'i tried it. `def f(xs): xs = []` then `a = [1]; f(a); print(a)` printed [1]. why?'


def gemma(root, out, selected, plain):
    from app.companion.next_adapter import _load_gemma

    if not plain:
        inputs = {r['case']: r for r in map(json.loads, (root/'inputs.jsonl').read_text().splitlines())}
    else:
        selected = [c for c in selected if c[0] in ('fee-good','train','movie','press-good','buffer-good',
                                                    'fund-good','radio-good','kiln-good')]
        if any(c[0] == 'fee-good' for c in selected):
            selected.extend([(k,t,'',None,'') for k,t in [('print',JOURNEYS['matched'][1][2]), ('rebind',REBIND),
                ('clear','just to make sure, what would print if i used xs.clear() instead? one line is fine.')]])
    out.mkdir()
    policy, start = preflight('L1')

    def guard(owner):
        return guard_sequential_work(owner, memory_policy=policy, foreground=True)

    with closing(_load_gemma(b.SETTINGS.next_l1_model_path, 4096, Event(), memory_policy=policy)) as model:
        print('guide', len(model._llm.tokenize(interaction._SELECTED_FINDING_GUIDANCE.encode(), add_bos=False)), flush=True)
        for name, task, answer, prior, correction in selected:
            policy.check(mac_memory(), start, foreground=True)
            model.seed = SEED
            if not plain:
                copytree(root/'source'/name, out/name)
            with b.JSONContinuityStore(out/name, PROFILE) as store:
                prompt, reply, error = (direct(store, name, task, model, guard) if plain
                    else deliver(store, name, model, guard))
                metrics = model.last_metrics
                (out/(name+'.txt')).write_text(prompt.text)
                assert task in prompt.text and prompt.max_tokens == (256 if plain else 384)
                assert len(prompt.tokens)+prompt.max_tokens <= 4096 and not prompt.reasoning_tokens
                if not plain:
                    carrier = next(json.JSONDecoder().raw_decode(line)[0] for line in prompt.text.splitlines()
                                   if line.startswith('{"latest_user_quote":'))
                    item = carrier['context'][0]['items'][0]
                    assert carrier['latest_user_quote'] == (correction or task)
                    assert item['supplied'][0]['text'] == task
                    assert item['findings'][0]['text'] == answer
                    for field, data in inputs[name]['evidence'].items():
                        assert item[field] == data
                if name.startswith('fee') or name == 'conflict':
                    assert all(x in prompt.text for x in (f.LIMIT, f.OFFERS))
                save(out/'results.jsonl', dict(case=name, reply=reply, error=error, input=len(prompt.tokens),
                    reserve=prompt.max_tokens, sampled=metrics.sampled_tokens, finish=metrics.finish_reason,
                    seconds=round(metrics.total_seconds,3), sha256=sha256(prompt.text.encode()).hexdigest(),
                    memory=asdict(mac_memory())))
    for role, path in b.SETTINGS.model_files():
        check_model_holders(path, name=role)


def worker(root, out, selected):
    """Use C's guarded scheduler trial with a host-authorized task in place of its standalone fixture."""
    from unittest.mock import patch
    from scripts import evaluate_step7s5c as c
    from app.ai.background.l2_memory import guarded_l2_load
    from app.ai.detached import committed_origin

    out.mkdir()
    jobs = {}
    with b.vocabulary('L1') as model:
        for case in selected:
            name = case[0]
            if name in ('fee-good', 'press-good', 'radio-good'):
                with b.JSONContinuityStore(out/name, PROFILE) as store:
                    job, owner = authorize(store, model, case)
                    committed_origin(store, job)
                    assert check_reasoning_context(store, b.JSONMemoryStore(store), job, owner) == job.reasoning_context
                    jobs[name] = job
    policy, baseline = preflight('L2')
    readings = [baseline]

    def read():
        readings.append(mac_memory())
        return readings[-1]

    stream = b.NativeModel._stream
    bounds = b.BackgroundLimits(max_output_tokens=256, max_seconds=120)
    owner = token()
    try:
        with ExitStack() as stack:
            model = guarded_l2_load(lambda stop: b.NativeModel(b.SETTINGS.next_l2_model_path, context_size=2048,
                load_cancelled=stop), owner, lambda: None, model_path=b.SETTINGS.next_l2_model_path,
                read=read, memory_policy=policy, allocation_bytes=policy.qwen_allocation_bytes)
            stack.callback(model.close)
            scheduler = InferenceScheduler(prioritize_tasks=True)
            stack.callback(scheduler.shutdown)
            for name, job in jobs.items():
                policy.check(read(), baseline)
                audit = {}
                def observe(model, prompt, **kw):
                    fields = json.loads(prompt.messages[-1].content)
                    assert fields['task'] == job.task
                    assert (prompt.reasoning_tokens, prompt.reasoning_seconds, prompt.max_tokens) == (1024, 72, 256)
                    (out/(name+'.txt')).write_text(prompt.text)
                    audit.update(fields=fields, sha256=sha256(prompt.text.encode()).hexdigest())
                    yield from stream(model, prompt, **kw)

                with (patch.object(c, 'uuid4', return_value=PROFILE), patch.object(c, 'request_for', return_value=job),
                      patch.object(b.NativeModel, '_stream', observe)):
                    row = c.trial(model, scheduler, {'task':job.task}, bounds, 84121, policy, read, baseline, False)
                save(out/'results.jsonl', dict(case=name, **row, **audit, memory=asdict(read())))
                if row['status'] == 'CANCELLED':
                    break
                policy.check(read(), baseline)
    finally:
        print('min pool, peak pressure, swap and pageout delta',
              min(r.available_vm_bytes for r in readings), max(r.pressure for r in readings),
              max(r.swap_mib for r in readings)-baseline.swap_mib, readings[-1].pageout_mib-baseline.pageout_mib)
        check_model_holders(b.SETTINGS.next_l2_model_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=['prepare','direct','synthesis','worker'])
    parser.add_argument('label')
    parser.add_argument('splits', nargs='+', choices=['controls','dev','held'])
    parser.add_argument('--start-at')
    args = parser.parse_args()
    root = args.root.resolve()
    selected = [case for split in args.splits for case in cases(split)]
    if args.start_at:
        selected = selected[[c[0] for c in selected].index(args.start_at):]
    if args.mode == 'prepare':
        prepare(root, selected)
    elif args.mode == 'worker':
        worker(root, root/args.label, selected)
    else:
        gemma(root, root/args.label, selected, args.mode == 'direct')
