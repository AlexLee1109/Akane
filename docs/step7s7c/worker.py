"""Separate live character checks with production dispatch. Only synthetic public text."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from time import perf_counter as now, sleep
from unittest.mock import patch
from uuid import UUID, uuid4, uuid5

import run

TASK = ("Please work this out in the background. We're printing 60 programs for a concert. "
        "Orchid charges $18 setup plus $0.50 per program, Willow charges $0.90 each with no setup, "
        "and Iris charges $45 flat plus $8 delivery. Which is cheapest and by how much? Give all three totals.")
CHAT = ("While that's going, my cat just tried to sit in the violin case.",
        "The orchestra has a purrcussion section now.")
RETURN = "Back to the printing. Just remind me of the cheapest shop and the total."
FAULT = ("Please check in the background whether 9 cartons of 14 cups will cover 125 guests "
         "plus 8 spares. Compare that with 8 cartons of 17 cups.")
ASK = "Did that cup check finish? Just tell me if there's a result, don't retry."


def say(app, key, text, worker=None):
    times, pieces = [], []
    overlap = []
    def piece(value):
        if worker is not None and session._sampling_together(app._l1.model.last_metrics, worker):
            overlap.append(worker.sampled_tokens)
        times.append(now())
        pieces.append(value)

    turn = uuid5(app._session_uuid(key), text)
    start = now()
    with patch.object(session, 'uuid4', return_value=turn):
        active = app.reserve(key, str(turn), include_messages=False, text=text)
    result = app.run_turn(active, text, skip_memory=False, on_delta=piece)
    end = now()
    assert result['reply'] == ''.join(pieces)
    emit('reply', user=text, answer=result['reply'], first=times[0]-start if times else None, seconds=end-start,
         outcome=result['outcome'], task='task' in result)
    if result['outcome']=='completed':
        assert result['reply'] == app.messages(key)[-1]['content']
    if worker is not None:
        emit('overlap', count=len(overlap), first=overlap[0] if overlap else None, last=overlap[-1] if overlap else None)
    if 'task' in result:
        job = UUID(result['task']['task_id'])
        run.verify_job(app, key, active, job, text)
        emit('authorized', exact=True)
        if text in (TASK, FAULT):
            return job
        app.task(key, job, cancel=True)
        raise AssertionError('Unexpected background work')


def observe(self, prompt, **kw):
    self.seed = 320
    worker = self.architecture == 'qwen35'
    if worker:
        assert json.loads(prompt.messages[-1].content)['task'] == TASK
        assert prompt.reasoning_tokens == 1024 and prompt.reasoning_seconds == 72
    emit('start', owner=self.architecture, tokens=len(prompt.tokens), reserve=prompt.max_tokens,
         context=self.context_size, device=self.device, layers=self._llm.model_params.n_gpu_layers,
         thread=threading.get_ident(), ctx=id(self._llm._ctx), cancel=id(kw['cancellation']))
    try:
        yield from stream(self, prompt, **kw)
    finally:
        m = self.last_metrics
        emit('end', owner=self.architecture, draws=m.sampled_tokens, private=m.reasoning_tokens,
             final=m.finding_tokens, stop=m.finish_reason, first=m.first_text_seconds, seconds=m.total_seconds)


def dispatch(app, key, task):
    with app._l2.scheduler.pause_background(cancellation=TurnCancellationOwner().begin(uuid4())):
        job = say(app, key, task)
        assert len(app.messages(key)) == 2
        return job


def progress(app, job):
    sched = app._l2.scheduler
    until = now()+175
    while now()<until and sched.get_result(profile,job) is None:
        _, m = app._l2.model.generation_metrics()
        if m and (m.reasoning_tokens or 0)>=24 and m.generator_exit_monotonic is None:
            if app._residency.decision[0]!='simultaneous' or not app.foreground_ready:
                return
            for text in CHAT:
                if m.generator_exit_monotonic is not None or not app.foreground_ready:
                    return
                before = m.sampled_tokens
                say(app, 'programs', text, m)
                emit('chat', before=before, after=m.sampled_tokens, same=m is app._l2.model.generation_metrics()[1],
                     open=m.generator_exit_monotonic is None)
            return
        sleep(.025)


def exercise(app, mode):
    sched = app._l2.scheduler
    assert app._l1.scheduler is not sched
    if mode == 'failure':
        # Inject an unavailable executor after origin validation, before loading Qwen.
        from app.ai.reasoning.reasoning import NativeBackgroundExecutor
        with patch.object(NativeBackgroundExecutor, 'execute', side_effect=RuntimeError('synthetic outage')):
            job = dispatch(app, 'cups', FAULT)
            if not job:
                return
            result = sched.wait_result(profile, job, timeout=55)
        emit('injected', status=result.status.value, transcript=len(app.messages('cups')))
        assert result.status.value == 'FAILED' and len(app.messages('cups')) == 2
        say(app, 'cups', ASK)
        # In recant both arms already preferred the bookstore. Here the user's
        # new constraint rules out whichever venue the model actually chose.
        say(app, 'outing', 'For our club outing, pick one: a planetarium or an aquarium. Why?')
        say(app, 'outing', 'Bad news, your pick just sold out. The other one has enough seats. Where now?')
        say(app, 'outing', 'Which place was your original choice, and why did you switch?')
        return

    job = dispatch(app, 'programs', TASK)
    if not job:
        return
    if mode == 'concurrent':
        progress(app, job)
    result = sched.wait_result(profile, job, timeout=185)
    state = app.runtime_status()['l2']
    emit('terminal', status=result.status.value, lease=state['last_lease_mode'], reason=state['concurrency_reason'],
         terminal=result.terminal, load=state['last_load_seconds'])
    if result.status.value != 'COMPLETED':
        return
    finding, = result.payload.findings
    assert finding.sources[0].owner == 'l2'
    emit('validated', l2=True, totals=[str(v) in finding.text for v in (48,54,53)], winner='Orchid' in finding.text)
    with app._lock:
        app._lock.wait_for(lambda: app.task('programs',job)['status']=='consumed'
                           or app.task('programs',job).get('delivery_error'), timeout=55)
    messages = app.messages('programs')
    status = app.task('programs',job)['status']
    emit('delivery', status=status, count=len(messages), answer=messages[-1]['content'] if status=='consumed' else '')
    assert status == 'consumed' and len(messages) % 2 == 1
    say(app, 'programs', RETURN)


if __name__ == '__main__':
    variant, mode, output = sys.argv[1:]
    root = Path.cwd()
    assert __debug__ and (root/'models').is_symlink() and not (root/'.git').exists()
    assert root != run.HERE.parents[1] and root.name == 'live'
    assert variant in ('base', 'cadence', 'grounded') and mode in ('protected', 'concurrent', 'failure')
    guide = run.HERE.parent/'step7s7b/original.md' if variant=='base' else run.HERE/f'{variant}.md'
    assert (root/'app/ai/conversation/conversation.md').read_bytes()==guide.read_bytes()
    os.umask(0o077)
    with TemporaryDirectory() as tmp, Path(output).open('x') as run.out:
        data = Path(tmp).resolve()/'synthetic'
        os.environ.update(AKANE_NEXT_DATA_DIR=str(data), AKANE_DATA_DIR=str(data.parent/'legacy'))
        if mode=='concurrent':
            os.environ['AKANE_NEXT_L2_CONCURRENT']='true'
        from app import session
        from app.ai.inference.model import NativeModel
        from app.ai.inference.cancellation import TurnCancellationOwner
        from app.ai.memory.findings import recover_findings
        profile = session._PROFILE_ID
        stream = NativeModel._stream
        lock = threading.Lock()
        start = now()

        def emit(event, **fields):
            with lock:
                run.emit(event, t=round(now()-start,5), **fields)

        emit('plan', variant=variant, mode=mode, seed=320, driver=run.digest(Path(__file__).read_text()))
        with patch.object(NativeModel, '_stream', observe), run.opened(data, mode=='concurrent') as app:
            exercise(app, mode)
            key = 'cups' if mode=='failure' else 'programs'
            transcript = [row['content'] for row in app.messages(key)]
        with session.JSONContinuityStore(data, profile) as store:
            target, entries = store.open_session(app._session_uuid(key), with_entries=True)
            assert transcript == [entry.text for entry in entries]
            assert not recover_findings(store, target, uuid4())
        emit('complete', reopened=len(entries), pending=0)
