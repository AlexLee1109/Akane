"""Matched windows under production owner and scheduler control."""
from time import perf_counter as now, sleep
from uuid import uuid4, UUID
import os

paint = 'I just started a watercolor of a lighthouse by the sea.'
sky = 'What color would you paint the sky? One sentence.'
task = 'In the background, compare five $8 passes with a $45 group ticket and tell me which is cheaper and by how much.'


def journey(p, app):
    t = now()
    app.start()
    assert app.ready and app._residency.experimental and app._residency.policy == p.r.OPTIMIZED_NATIVE_MEMORY
    model = app._l1.model
    owner = app._l2.model
    scheduler = app._l2.scheduler
    p.emit('startup', seconds=now()-t)
    interaction = app._host.interaction
    assemble = interaction._assemble

    def timed(*args, **kw):
        t = now()
        result = assemble(*args, **kw)
        p.emit('assembly', ms=1000*(now()-t))
        return result

    interaction._assemble = timed

    def say(key, text, speech=False):
        pieces, times, shown, pcm = [], [], [], []

        def audio(**kw):
            assert kw['rate'] == 24000 and len(kw['pcm'])
            pcm.append(now())

        if speech:
            from app.ai.speech import tts
            stream = tts.SpeechStream(audio, shown.append)

        def delta(value):
            times.append(now())
            pieces.append(value)
            if speech:
                stream.push(value)

        p.emit('send', key=key, single=bool(os.getenv('AKANE_I_SINGLE')), resident=owner.ready)
        t = now()
        try:
            active = app.reserve(key, str(uuid4()), include_messages=True, text=text)
            response = app.run_turn(active, text, skip_memory=False, on_delta=delta)
            p.emit('reply', key=key, first=times[0]-t if times else None, total=now()-t, reply=response.get('reply'),
                   outcome=response['outcome'], delegated='task' in response)
            assert times and response['outcome']=='completed'
        finally:
            if speech:
                stream.finish()
        if speech:
            assert pcm and ''.join(pieces) == ''.join(shown)
            p.emit('speech', seconds=pcm[0]-t, chunks=len(pcm))
        if 'task' in response:
            job = UUID(response['task']['task_id'])
            req = scheduler.get_job(p.profile, job).request
            assert req.task == text == req.source_context[0].text and job == active.turn_id
            return job

    if p.mode == 'recall':
        return history(p, app, say)
    assert not say('warm', paint)
    assert not say('warm', sky)
    if p.mode == 'graph':
        for i, flag in enumerate('01101001'):
            if flag=='1':
                os.environ['AKANE_I_SINGLE']='1'
            else:
                os.environ.pop('AKANE_I_SINGLE', None)
            assert not say(f'graph{i}', sky)
        return
    if p.mode == 'matched':
        for i in range(4):
            assert not say(f'pair{i}', paint)
            assert not say(f'pair{i}', sky)
        return
    mixed(p, app, say, owner, scheduler)


def mixed(p, app, say, owner, scheduler):
    def wait_for(check, timeout):
        end = now()+timeout
        while not check():
            assert now()<end, owner.snapshot()
            sleep(.01)

    def working(since, private):
        _, m = owner.generation_metrics()
        return (m and m.started_monotonic >= since and m.sampled_tokens >= 8
                and (not private or m.reasoning_tokens) and not m.generator_exit_monotonic)

    def overlap(key, message, **kwargs):
        _, m = owner.generation_metrics()
        n = m.sampled_tokens
        assert not say(key, message, **kwargs)
        p.emit('overlap', key=key, before=n, after=m.sampled_tokens, private=m.reasoning_boundary is None)
        assert m.sampled_tokens > n

    reading = p.r.mac_memory()
    assert reading.free_file_bytes >= p.paths['L2'].stat().st_size
    policy = app._residency.policy
    policy.check(reading, reading, entry=True, allocation_bytes=policy.qwen_allocation_bytes)
    p.pages('L2')
    since = now()
    job = say('order', task)
    assert job
    wait_for(lambda: owner.snapshot()['lifecycle_state']=='loading', 15)
    assert not say('loading', paint)
    wait_for(lambda: working(since, True), 35)
    for i, reset in enumerate((True, False, False, True)):
        if reset:
            app._l1.model.discard_prefix()
        overlap(f'active{i}', paint)
    result = scheduler.wait_result(p.profile, job, timeout=150)
    assert result.status.value=='COMPLETED' and result.payload.findings[0].sources[0].owner=='l2'
    with app._lock:
        assert app._lock.wait_for(lambda: app.task('order',job)['status']=='consumed', timeout=40)
    messages = app.messages('order')
    assert len(messages)==3 and messages[-1]['role']=='assistant'
    p.emit('delivery', text=messages[-1]['content'], finding=result.payload.findings[0].text, load=owner.snapshot())
    p.pages('L2')
    assert owner.ready and not say('idle', paint)
    assert not say('idle', sky)
    history(p, app, say, overlap, wait_for, working)
    assert len(app.messages('order'))==3 and app.task('order',job)['status']=='consumed'


def history(p, app, say, overlap=None, wait_for=None, working=None):
    from app.ai.contracts import HistoryEntry
    from scripts.native_step7s5g6 import CHAT
    import json
    owner = app._l2.model
    manager = app._host.automatic
    sid = app.select_session('history').conversation_id
    entries = json.loads((p.here/'history.json').read_text())
    for u,a in entries+[(q,'Sounds good.') for q in CHAT+('Bye.',)]:
        tid = uuid4()
        manager.store.append_turn(sid,HistoryEntry(tid,'user',u),HistoryEntry(tid,'assistant',a))
    old = manager.store.transcript(sid)
    since = now()
    with manager._condition:
        manager._deadline = 0
        assert manager.check_periodic() == 'scheduled'
    message = 'How could we make an imaginary storm sound real onstage? One sentence.'
    if overlap:
        wait_for(lambda: working(since, False), 30)
        overlap('history', message, speech=True)
    else:
        tid = uuid4()
        previous = next(r['reply'] for r in map(json.loads, (p.here/'Mixed.jsonl').read_text().splitlines())
                        if r['event']=='reply' and r['key']=='history')
        manager.store.append_turn(sid,HistoryEntry(tid,'user',message),HistoryEntry(tid,'assistant',previous))
    manager.wait_idle(timeout=65)
    status = manager.status(sid)
    manifest = manager.compactor.summaries.get_segments(sid)
    p.emit('summary', method=status.method, frontier=manifest.frontier, originals=len(old), load=owner.snapshot())
    assert manager.store.transcript(sid)[:len(old)]==old and manifest.frontier > 0
    assert status.method==owner.model_path.name and app.runtime_status()['l2']['history_method']=='semantic'
    assert not say('history', 'Who gave me the brass compass?')
    p.emit('content', text=manifest.segments[0].candidate.text)
    if not overlap:
        return
    p.pages('L2')
    p.pages('L1')
