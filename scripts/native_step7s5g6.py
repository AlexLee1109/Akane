"""Final sequential qualification. Use a new disposable directory per journey."""
import argparse
from contextlib import ExitStack, closing, nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from subprocess import check_output
from threading import Lock
from time import monotonic, sleep
from unittest.mock import patch
from uuid import UUID, uuid4

CHAT = (
    'I finished my first tiny watercolor today. The sky came out a little lopsided.',
    'I prefer moss green for my sketchbook covers.',
    'What color did I say I like for my sketchbooks?',
    'In one sentence, what does a file extension tell me?',
    'Correction, I prefer navy for my sketchbook covers now. What should I use?',
)
B = ('Please work this out in the background. I need 14 seats and can spend at most $100 including delivery. '
     'Cedar seats 12 for $72 with free delivery. Pine seats 16 for $84 plus $9 delivery. '
     'Oak seats 18 for $95 plus $8 delivery. Which options qualify? Give all totals and the winning margin.')
LIMIT = 'Our Brook poster printing budget is $85 in total.'
PRICE = 'Brook poster printing costs $5 per poster plus one $8 setup fee per order.'
OLD = 'Check the Brook poster printing cost for ten posters against our budget.'
PRIOR = 'Ten Brook posters cost $58 including setup, leaving $27.'
PUBLIC = 'I worked out $60 for ten Brook posters.'
C = ('Please check this in the background. The Brook poster printing order has grown from ten to 16 posters. '
     'Use our earlier pricing and approved budget. Can we afford it? Give the total and the budget margin.')
UPDATE = 'Correction for the pending Brook order only, the budget is now $90. Still 16 posters. Just acknowledge that here.'
CANCEL = ('Please compare these plans in the background. For 12 and 23 rides, compare a $20 pass plus $2 per ride '
          'with $4 per ride and a $65 unlimited pass. Give each total, cheapest choice and savings over second place.')
AFTER = 'Suggest one name for a friendly tortoise. Just one name.'
RECALL = 'What did we conclude about the Cedar, Pine and Oak seat options? Just remind me here.'
BROOK_RECALL = 'What did we conclude about the 16 Brook posters with my corrected budget? Just remind me here.'
OFF = 'Please compare in the background what 3 books at $6 each cost versus a $20 bundle. Answer briefly.'


def qualify(root, mode, controlled):
    restart = mode in ('restart', 'off')
    if not restart:
        root.mkdir(mode=0o700)
        (root/'synthetic-g6').touch()
    assert (root/'synthetic-g6').is_file()
    os.environ.update(AKANE_NEXT_DATA_DIR=str(root/'memory'), AKANE_DATA_DIR=str(root/'legacy'),
                      AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
    if mode == 'off':
        os.environ['AKANE_NEXT_AUTO_DELEGATION'] = 'false'
    import llama_cpp
    from app.companion import next_adapter as adapter
    from app.ai.reasoning import findings
    from app.ai.background.l2_memory import check_model_holders, local_native_memory, mac_memory
    from app.ai.continuity.task_findings import _receipts
    from app.ai.contracts import required_finding_sources
    from app.ai.conversation.decisions import DelegateDecision
    from scripts.evaluate_step7s5g4 import b, f, token
    from scripts.native_step7s5d import delegate

    cfg = adapter.SETTINGS
    assert cfg.next_auto_delegation == (mode != 'off') and cfg.next_runtime == 'independent'
    assert cfg.next_l2_lazy_load and not cfg.next_l2_concurrent and not cfg.next_l2_remote_url
    assert (cfg.next_l1_context_size, cfg.next_l2_context_size) == (4096, 2048)
    assert cfg.deliberate_l2 == (mode != 'off')
    assert mode == 'off' or (cfg.next_async_delegation and cfg.l2_execution_seconds == 120)
    log = (root/(mode+'.jsonl')).open('x')
    timer, lock = monotonic(), Lock()
    session = 'popup'
    profile = adapter._PROFILE_ID
    identity = adapter.NextCompanion._session_uuid(session)
    policy = local_native_memory(cfg.next_l1_model_path, cfg.next_l2_model_path, 4096, 2048)
    readings, live = [], set()

    def record(event, **row):
        with lock:
            print(json.dumps(dict(t=round(monotonic()-timer, 4), event=event, **row),
                             default=str, ensure_ascii=False), file=log, flush=True)
            print(event, row.get('state', ''), flush=True)

    def resources():
        return dict(rss_kib=int(check_output(['ps', '-o', 'rss=', '-p', str(os.getpid())])),
                    memory=asdict(mac_memory()))

    def read():
        sample = mac_memory()
        readings.append(sample)
        return sample

    def check_free():
        for role, path in cfg.model_files():
            check_model_holders(path, name=role)
        assert not live

    cfg.validate_model_files(headers=True)
    check_free()
    first = read()
    sleep(2)
    last = read()
    record('preflight', first=asdict(first), last=asdict(last), policy=asdict(policy), profile=profile,
           session=identity, holders=[], leases=[], controlled=controlled, automatic=cfg.next_auto_delegation,
           mode=mode, binding=llama_cpp.__version__, metal=llama_cpp.llama_supports_gpu_offload(),
           files=[(name, path.name, path.stat().st_size) for name, path in cfg.model_files()], **resources())
    policy.check(last, first, entry=True, allocation_bytes=policy.gemma_allocation_bytes)
    if mode in ('B', 'C', 'cancel'):
        policy.check(last, first, entry=True, allocation_bytes=policy.qwen_allocation_bytes)
    record('admitted')
    model = b.NativeModel
    init, close, stream = model.__init__, model.close, model._stream
    fit, load = findings._fit_automatic_finding, adapter.guarded_l2_load
    prompts = []

    def construct(owner, path, **kw):
        assert not live
        start = monotonic()
        init(owner, path, **kw)
        live.add(owner.architecture)
        record('resident', model=owner.architecture, load_s=round(monotonic()-start, 4), **resources())

    def release(owner):
        start = monotonic()
        close(owner)
        live.discard(owner.architecture)
        record('closed', model=owner.architecture, close_s=round(monotonic()-start, 4), **resources())

    def guarded(*args, **kw):
        record('request_load', file=kw['model_path'].name)
        return load(*args, read=read, **kw)

    def fitted(*args, **kw):
        prompt, used = fit(*args, **kw)
        record('worker_fit', fields=json.loads(prompt.messages[-1].content),
               sources=[asdict(s) for s in used.sources])
        return prompt, used

    def observe(owner, prompt, **kw):
        worker = owner.architecture == 'qwen35'
        owner.seed = 84121 if worker else 320
        n = len(prompts)
        prompts.append(prompt.text)
        (root/f'{mode}-{n}.txt').write_text(prompt.text)
        info = dict(index=n, model=owner.architecture, tokens=len(prompt.tokens), reserve=prompt.max_tokens,
                    reasoning=prompt.reasoning_tokens, hash=sha256(prompt.text.encode()).hexdigest(),
                    spoken=kw['exact_spoken'])
        if worker:
            assert (prompt.reasoning_tokens, prompt.max_tokens, prompt.reasoning_seconds) == (1024, 256, 72)
        if prompt.max_tokens == 384:
            info['carrier'] = next(json.JSONDecoder().raw_decode(line)[0] for line in prompt.text.splitlines()
                                   if line.startswith('{"latest_user_quote":'))
        record('input', **info)
        sample, generate = owner._llm.sample, owner._llm.generate
        times = []

        def draw(**opts):
            value = sample(**opts)
            if len(times) < 2:
                times.append(monotonic())
            return value

        def generate_stage(*args, **opts):
            if opts.get('reset') is False:
                record('final_generation', index=n)
            return generate(*args, **opts)

        try:
            with patch.object(owner._llm, 'sample', draw), patch.object(owner._llm, 'generate', generate_stage):
                yield from stream(owner, prompt, **kw)
        finally:
            m = owner.last_metrics
            record('stop', index=n, reason=m.finish_reason, sampled=m.sampled_tokens,
                   private=m.reasoning_tokens, boundary=m.reasoning_boundary, final=m.finding_tokens,
                   decision_s=round(times[1]-m.started_monotonic, 4) if kw['exact_spoken'] and len(times)>1 else None,
                   first=m.first_text_seconds, seconds=round(m.total_seconds, 4))

    def snapshot(store, label):
        current = store.get_session(identity)
        pending = len(f.recover_findings(store, current, uuid4()))
        with store._locked():
            data, entries = store._load(identity)
            try:
                receipts = _receipts(store, current)['findings']
            except FileNotFoundError:
                receipts = {}
            delivered = data.get('continuations', {})
            record(label, incarnation=current.created_at, revision=current.revision,
                   version=current.revision+len(delivered), pending=pending,
                   transcript=[[e.turn_id, e.role, e.text] for e in entries],
                   receipts=receipts, continuations=delivered)
        return data

    def archive(store):
        original = store.get_session(adapter.NextCompanion._session_uuid('prices'))
        with store._locked():
            content = store._load(original.conversation_id)[0], _receipts(store, original)
        return sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()

    def memories(store):
        state = b.JSONMemoryStore(store).list_active(repair=False)
        return state.revision, [[r.memory_id, r.status, r.content] for r in state.records]

    def seed():
        original = app._session('prices')
        turn = f.append(store, original, LIMIT, 'Understood.')
        app.edit_memory(proposal=dict(session_id='prices', source_turn_id=str(turn), text=LIMIT, confirmed=True))
        f.append(store, original, PRICE, 'That includes one setup charge.')
        evidence = f.select(store, store.get_session(original.conversation_id), OLD, token(), 'L2')[1]
        f.publish(store, original, OLD, PRIOR, evidence, public=PUBLIC)
        f.append(store, app._session('unrelated'), 'I took the blue umbrella to the station.', 'Good idea.')
        record('history', digest=archive(store), approved=memories(store), session=original.conversation_id)
        return archive(store)


    def send(text, *, permit=False, url=None):
        start = monotonic()
        index = len(prompts)
        previous = memories(store)
        record('request', user=text, memory=previous)
        chunks, times = [], []

        def show(piece):
            times.append(monotonic())
            chunks.append(piece)

        rid = str(uuid4())
        with patch.object(model, '_sample_spoken', delegate) if controlled and permit else nullcontext():
            if url:
                from companion_http import http
                with http(url, '/api/chat/stream', dict(message=text, request_id=rid)) as response:
                    events = []
                    for line in response:
                        result = json.loads(line)
                        events.append(result['type'])
                        if result['type'] == 'delta':
                            show(result['content'])
                record('http', events=events)
                turn = UUID(result['generation_id'])
            else:
                active = app.reserve(session, rid, include_messages=False, text=text)
                turn = active.turn_id
                result = app.run_turn(active, text, skip_memory=False, on_delta=show)
        audit = app._host.delegation_status()
        first_pass = {'mode': 'plain'} if mode == 'off' else audit['passes'][0]
        route = ('plain' if first_pass['mode'] == 'plain' else
                 'D' if isinstance(first_pass['decision'], DelegateDecision) else 'R')
        task = result.get('task')
        reply = result.get('reply', '')
        record('reply', state=route, outcome=result['outcome'], turn=turn, public=reply, task=task,
               exact=text in prompts[index], streamed=''.join(chunks)==reply, chunks=len(chunks),
               ttft=round(times[0]-start, 4) if times else None, seconds=round(monotonic()-start, 4),
               tokens=len(app._native_model._llm.tokenize(reply.encode(), add_bos=False, special=False)),
               memory=memories(store))
        assert previous == memories(store)
        if result['outcome']=='completed':
            assert ''.join(chunks)==reply and app.messages(session)[-1]['content']==reply
        if task:
            job = UUID(task['task_id'])
            item = app._scheduler.get_job(profile, job)
            request = item.request
            assert job == turn == request.request_id == request.turn_id == request.source_turn_id
            assert item.profile_id == request.snapshot.profile_id == profile
            assert identity == request.conversation_id and request.session_created_at == store.get_session(identity).created_at
            assert request.task == audit['authorized'].request.task == request.source_context[0].text == text
            assert request.source_context[0].sources[0].source_id == f'{turn}:user'
            record('authorized', task=job, session=identity, incarnation=request.session_created_at,
                   sources=[asdict(s) for s in request.detached.context_sources],
                   digest=request.detached.source_sha256, revision=request.snapshot.revision)
            if not permit:
                record('unexpected', status=app.task(session, job, cancel=True))
            return job

    def wait(job):
        end = monotonic()+200
        stage = None
        while monotonic()<end:
            progress = app._scheduler.background_progress(profile, job) or {}
            if progress and progress['stage'] != stage:
                stage = progress['stage']
                record('progress', state=stage, **progress)
            if mode=='cancel' and stage=='reasoning' and (progress.get('reasoning_tokens') or 0)>=12:
                record('cancel', progress=progress, status=app.task(session, job, cancel=True))
                break
            if app._scheduler.get_result(profile, job):
                break
            sleep(.05)
        result = app._scheduler.wait_result(profile, job, timeout=40)
        finding = result.payload.findings[0] if result.payload else None
        request = app._scheduler.get_job(profile, job).request
        record('result', state=result.status.value, error=result.error, cause=result.cancellation_cause,
               foreground=app._l1_lifecycle, finding=finding.text if finding else None,
               used=[asdict(s) for s in finding.sources[len(required_finding_sources(request)):]] if finding else [])
        if finding:
            with app._lock:
                app._lock.wait_for(lambda: app.task(session, job)['status']=='consumed'
                                   or app.task(session, job).get('delivery_error'), timeout=80)
        task = app.task(session, job)
        snap = app.snapshot(session)
        delivered = snap['turns'][-1]['content'] if task['status']=='consumed' else None
        record('delivery', state=task['status'], task=task, version=snap['version'], revision=snap['revision'],
               delivered=delivered, consumed_by=app._scheduler.get_job(profile, job).delivered_turn_id,
               public_tokens=len(app._native_model._llm.tokenize(delivered.encode(), add_bos=False,
                                                                 special=False)) if delivered else None,
               active=app._scheduler.background_activity())
        check_model_holders(cfg.next_l2_model_path)
        if not app.foreground_ready:
            sleep(7)
        sample = read()
        sleep(2)
        current = read()
        record('post_worker', state=app._l1_lifecycle, reading=asdict(current))
        if current.pressure == sample.pressure == 1:
            policy.check(current, sample, entry=not app.foreground_ready,
                         allocation_bytes=0 if app.foreground_ready else policy.gemma_allocation_bytes)
            with app._scheduler.pause_background(cancellation=token()):
                send('Did the plan comparison stop, or is it still running?' if mode=='cancel' else AFTER)
                if mode=='cancel':
                    send(AFTER)
            record('restored', ready=app.foreground_ready)

    try:
        with ExitStack() as stack:
            for obj, name, wrapper in [(model, '__init__', construct), (model, 'close', release),
                                       (model, '_stream', observe), (findings, '_fit_automatic_finding', fitted),
                                       (adapter, 'guarded_l2_load', guarded), (adapter, 'mac_memory', read)]:
                stack.enter_context(patch.object(obj, name, wrapper))
            app = stack.enter_context(closing(adapter.NextCompanion()))
            assert app.root.resolve()==root/'memory'
            app.start()
            store = app._store
            assert app.runtime_status()['l2']['execution_policy']=='sequential'
            url = None
            if mode in ('A', 'B'):
                from companion_http import listener, read as fetch
                from app.companion import server
                stack.enter_context(patch.object(server, 'SETTINGS', replace(server.SETTINGS,
                                    server_api_token='isolated-test-credential')))
                url = stack.enter_context(listener(app))
            before = seed() if mode=='C' else None
            snapshot(store, 'initial')
            job = None
            with app._scheduler.pause_background(cancellation=token()):
                if mode=='A':
                    for user in CHAT:
                        send(user, url=url)
                elif mode=='restart':
                    send(BROOK_RECALL if (root/'C.jsonl').exists() else RECALL)
                    send('What color would suit a yellow raincoat as a scarf? One idea.')
                elif mode=='off':
                    send(OFF)
                    send('What is a synonym for quiet?')
                    manual = app.submit_job(session, 'Check 6 plus 5.')
                    record('manual', admitted=manual, stopped=app.job(session, UUID(manual['job_id']), 'cancel'))
                else:
                    job = send(dict(B=B, C=C, cancel=CANCEL)[mode], permit=True, url=url)
                    if job and mode=='C':
                        send(UPDATE)
                    if job:
                        record('dispatch', status=app.task(session, job))
            if job:
                wait(job)
            if url:
                state = fetch(url, '/api/state')
                assert [e['content'] for e in state['messages']]==[e['content'] for e in app.messages(session)]
                record('http_state', version=state['version'], messages=len(state['messages']))
            data = snapshot(store, 'final')
            approved = memories(store)
            record('idle', activity=app._scheduler.background_activity(), **resources())
    finally:
        check_free()
        record('cleanup', holders=[], leases=[], peak=max(x.pressure for x in readings),
               minimum_pool=min(x.available_vm_bytes for x in readings),
               swap_delta=max(x.swap_mib for x in readings)-first.swap_mib,
               pageout_delta=max(x.pageout_mib for x in readings)-first.pageout_mib, **resources())
    with b.JSONContinuityStore(root/'memory', profile) as reopened:
        assert snapshot(reopened, 'reopened')==data and approved==memories(reopened)
        assert not before or archive(reopened)==before
        record('verified', history=before, approved=approved)
    log.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=['A','B','C','cancel','restart','off'])
    parser.add_argument('--controlled', action='store_true')
    args = parser.parse_args()
    qualify(args.root.resolve(), args.mode, args.controlled)
