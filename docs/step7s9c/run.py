"""One uninterrupted protected journey or one explicitly selected bounded check."""
from time import monotonic, sleep
from uuid import UUID
import threading
from dataclasses import asdict

import observe as o
from observe import app, log, say, tier, safe, memory, until, session

paint = 'I just started a watercolor of a lighthouse by the sea.'
sky = 'What color would you paint the sky? One sentence.'
passes = 'In the background, compare five $8 passes with a $45 group ticket and tell me which is cheaper and by how much.'
recall = 'What is my favorite lighthouse color?'
checks = {}


def at(seconds):
    until(lambda: monotonic() >= began+seconds, seconds+5)


def direct(key, text, **kw):
    answer = say(key, text, **kw)
    if not answer or 'task' in answer:
        log('unexpected_route', key=key, text=text)
        raise AssertionError('Unexpected route')
    return answer


def reason(key, message, *, cancel=False, switch=False, context=None, preempt=False):
    owner, scheduler = app._l2.model, app._l2.scheduler
    m = memory('before_task')
    policy = app._residency.policy
    cold_pair = tier=='C' and not owner.ready
    policy.check(m, m, entry=tier!='C' or cold_pair, allocation_bytes=policy.qwen_allocation_bytes if cold_pair else 0)
    n = len(app.messages(key))
    since = monotonic()
    response = say(key, message, **({'context_turn_id':context} if context else {}))
    if not response or 'task' not in response:
        log('missing_delegation', key=key)
        return
    job = UUID(response['task']['task_id'])
    profile = session._PROFILE_ID
    record = scheduler.get_job(profile, job)
    assert record.request.task == record.request.source_context[0].text == message
    if context:
        assert record.request.supporting_source
    log('accepted', key=key, job=job, attached=bool(record.request.supporting_source),
        acquired=record.acquired_monotonic-o.origin if record.acquired_monotonic else None,
        worker=app.list_tasks(key)['worker'])

    def active():
        _, g = owner.generation_metrics()
        return (g and g.started_monotonic >= since and g.reasoning_tokens and
                g.sampled_tokens >= 8 and not g.generator_exit_monotonic)
    if switch or cancel:
        until(lambda: active() or app.task(key, job)['status'] in ('consumed','failed','cancelled'), 38)
    other = None
    if switch:
        assert active()
        app.select_session('studio')
        before = app.messages('studio')
        _, g = owner.generation_metrics()
        draws = g.sampled_tokens
        log('switch_pending', private=g.reasoning_boundary is None, draws=draws)
        if tier == 'C' or preempt:
            other = say('studio', paint)
            log('pending_reply', completed=bool(other), draws_after=g.sampled_tokens)
            if tier == 'C':
                assert other and g.sampled_tokens > draws
            else:
                assert other is None and app.messages('studio') == before
        other_history = app.messages('studio')
    if cancel and active():
        log('cancel', key=key)
        app.task(key, job, cancel=True)
    result = scheduler.wait_result(profile, job, timeout=175)
    log('terminal', key=key, status=result.status.value, detail=app.task(key, job),
        owner=owner.snapshot(), decision=app._residency.decision)
    safe()
    until(lambda: app.foreground_ready, 32)
    if preempt:
        assert app.task(key, job)['terminal']['failure']=='foreground_preemption'
    if cancel or preempt:
        assert result.status.value=='CANCELLED' and len(app.messages(key))==n+2
        if cancel:
            assert app.task(key,job)['terminal']['failure']=='user_cancelled'
    else:
        if result.status.value!='COMPLETED':
            if app.task(key,job).get('failure')=='l2_resources':
                raise RuntimeError('Stopped on resource refusal')
            log('incomplete_task', key=key)
            return
        assert result.payload.findings[0].sources[0].owner=='l2'
        until(lambda: app.task(key,job)['status']=='consumed' or app.task(key,job).get('delivery_error'), 50)
        rows = app.messages(key)
        log('published', key=key, count=len(rows)-n, status=app.task(key,job)['status'],
            text=rows[-1]['content'], finding=result.payload.findings[0].text)
        assert len(rows)==n+3 and rows[-1]['role']=='assistant' and app.task(key,job)['status']=='consumed'
    checks[key] = app.messages(key)
    memory('restored')
    if switch:
        assert app.messages('studio') == other_history
        if other is None:
            direct('studio', paint)


def history():
    manager = app._host.automatic
    sid = app.select_session('art').conversation_id
    lines = [paint, sky, 'I bet a seagull would give my painting three fries out of five.',
             'My favorite lighthouse color is green.', 'Correction. My favorite lighthouse color is cobalt blue.',
             'The painting is for my brother. I decided to frame it in oak.',
             'I am nervous about showing him. He taught me to paint and his work is beautiful.',
             'I just needed someone to hear that. Thanks.',
             'New topic. How does a browser queue two audio clips without a gap? Two sentences.',
             'What happens if the second clip arrives late?',
             'Back to my painting. What frame did I pick?', 'Suggest a short title for it.']
    block = monotonic()-began
    for i, line in enumerate(lines):
        at(block+i*23)
        answer = direct('art', line)
        if i in (3, 4):
            proposal = dict(session_id='art', confirmed=True, text=line.split('Correction. ')[-1],
                            source_turn_id=answer['messages'][-2]['id'])
            rows = app.edit_memory(proposal=proposal, memory_id=None if i==3 else identifier)
            assert len(rows)==1 and rows[0]['text']==proposal['text']
            identifier = rows[0]['id']
            log('memory', rows=app.memories(include_evidence=True))
    old = app.messages('art')
    log('before_timer', periodic=manager.periodic_status(), originals=len(old))
    at(block+308)
    manager.wait_idle(timeout=20)
    status = manager.status(sid)
    manifest = manager.compactor.summaries.get_segments(sid)
    log('timer', periodic=manager.periodic_status(), status=asdict(status), frontier=manifest.frontier,
        segments=[s.candidate.text for s in manifest.segments])
    assert app.messages('art')==old
    if not (manifest.frontier and manager.periodic_status()['scheduled']):
        log('maintenance_incomplete')
    assert len(old)//2-manifest.frontier >= 6 and app.foreground_ready
    direct('art', 'Who is getting the painting, and what color did I settle on?')
    at(block+333)
    direct('recall', recall, recall=True)


def journey():
    direct('warm', paint)
    at(22)
    reason('passes', passes, switch=True)
    if 'passes' not in checks:
        raise RuntimeError('No live finding')
    history()
    at(505)
    reason('priority', passes, switch=True, preempt=True)
    at(549)
    direct('studio', sky)
    at(568)
    direct('art', 'The oak frame finally arrived. I think I am ready to wrap the painting.')
    at(603)
    msg = 'The workshop charges $14 per student or $90 for a whole group. Six students signed up.'
    source = direct('workshop', msg)['messages'][-2]['id']
    at(638)
    reason('workshop', 'In the background, use my earlier workshop prices and attendance to calculate which option is cheaper and by how much.', context=UUID(source))
    at(817)
    direct('after', 'How would you welcome someone to their first painting class? One sentence.')
    at(860)
    direct('after', 'Make that sound like an invitation from a pirate.')
    at(901)
    reason('cancel', 'In the background, compare nine $12 tickets with a $100 pass and tell me the savings.', cancel=True)
    direct('recovery', 'Hi again. What color do blue and yellow paint make?')
    at(986)
    reason('recovered', 'In the background, compare four $7 tickets with a $32 group pass and tell me which costs less and by how much.')
    at(1160)
    direct('notes', 'My brother loved the painting. He wants a matching postcard.')
    for i, text in enumerate([
        'Give me one idea for the postcard.', 'What would you put on the back?',
        'Let’s keep the message short. Just five words.', 'I want to print twelve copies.',
        'How do I avoid a white border when trimming them?', 'What does bleed mean here?',
        'The print shop asked for a PDF. Why?',
        'I will ask them for a proof first.', 'We are taking a break for tea.',
        'Which tea would go with ginger cookies?', 'That sounds good.']):
        at(1195+i*29)
        direct('notes', text)
    at(1505)
    log('later_timer', periodic=app._host.automatic.periodic_status())
    direct('studio', 'What were we painting in this chat?')
    at(1565)
    direct('new', recall, recall=True)
    at(1620)
    direct('art', 'Do you remember what the frame was made of?')
    at(1670)
    direct('return', 'I finished my postcards. Time to put the brushes away.')
    at(1720)
    direct('return', 'How can I keep the bristles in shape?')
    at(1787)
    direct('return', 'Thanks for keeping me company today.')
    at(1800)


def recovery():
    # Deliberately use the known delegating request. A different arithmetic
    # request in Endurance was answered directly and created no task to cancel.
    reason('cancel', passes, cancel=True)
    assert 'cancel' in checks
    direct('recovery', 'I just finished painting a little red boat.')
    text = 'The museum group ticket costs $45.'
    tid = direct('museum', text)['messages'][-2]['id']
    reason('museum', 'In the background, compare five $8 passes with the group ticket price I gave you earlier and tell me which is cheaper and by how much.', context=UUID(tid))
    direct('recovery', 'What was I painting?')
    for key in ('cancel', 'museum'):
        log('final_rows', key=key, roles=[m['role'] for m in app.messages(key)])


def bounded():
    direct('warm', paint)
    direct('warm', sky)
    reason('passes', passes, switch=tier=='C')
    if tier=='C':
        reason('cancel', passes, cancel=True)
        until(lambda: not app._l2.model.ready, 78)
    direct('after', 'What is a good color for a lighthouse? One word.')


o.preflight()
o.observe()
monitor = threading.Thread(target=o.watch, daemon=True)
try:
    o.start()
    monitor.start()
    began = monotonic()
    log('begin')
    if tier=='A' and o.label.startswith('Recovery'):
        recovery()
    elif tier=='A' and o.label!='Protected':
        import continuation, sys
        continuation.resume(sys.modules[__name__])
    elif tier=='A':
        journey()
    else:
        bounded()
    safe()
    for key, rows in checks.items():
        assert app.messages(key)==rows
    log('finish', elapsed=monotonic()-began, verified=list(checks), worker=app._l2.model.snapshot())
finally:
    o.stop.set()
    if monitor.is_alive():
        monitor.join()
    app.close()
    memory('closed')
    o.clear()

if tier=='A' and not o.label.startswith('Recovery'):
    o.preflight(foreground_only=True)
    reopened = session.Application()
    try:
        reopened.start()
        for key, rows in checks.items():
            assert [(m['id'],m['content']) for m in reopened.messages(key)]==[(m['id'],m['content']) for m in rows]
        sid = reopened.select_session('art').conversation_id
        frontier = reopened._host.automatic.compactor.summaries.get_segments(sid).frontier
        log('reopened', frontier=frontier, records=reopened.memories(), sessions=list(checks))
        assert frontier and len(reopened.memories())==1
        o.app = reopened
        direct('restart', recall, recall=True)
    finally:
        reopened.close()
        memory('shutdown')
        o.clear()
