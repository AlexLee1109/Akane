"""One protected 7S8G journey in a private, immutable product export. Never repeat N1."""
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import threading
from time import monotonic
from unittest.mock import patch
from uuid import UUID, uuid4

here = Path(__file__).resolve().parent
assert __debug__ and sys.argv[1:] == ['N1'] and Path.cwd().name == 'live'
assert Path('models').is_symlink() and not Path('.git').exists() and here.parents[1] != Path.cwd()
root = Path.cwd().parent / 'N1'
root.mkdir(mode=0o700)
os.environ.update(AKANE_NEXT_DATA_DIR=str(root / 'memory'), AKANE_DATA_DIR=str(root / 'legacy'))
from app import session
from app.ai.inference import resources as r
from scripts import evaluate_step7s5g4 as g
from scripts.native_step7s5g6 import C, CHAT, LIMIT, PRICE

cfg = session.SETTINGS
assert cfg.qualified_local_l2 and cfg.next_auto_delegation and cfg.next_async_delegation and cfg.deliberate_l2
assert cfg.l2_execution_seconds == 120 and not session._QUALIFIED_PAIRS and cfg.next_l2_concurrent
assert (cfg.next_l1_embedding, cfg.next_l1_outputs, cfg.next_l2_outputs) == ('on', 'last', 'last')
paths = dict(cfg.model_files())
profile = session._PROFILE_ID
policy = r.local_native_memory(paths['L1'], paths['L2'], 4096, 2048)
out = (here / 'N1.jsonl').open('x')
start = monotonic()
lock = threading.Lock()
live = set()
samples = []
navy = 'I prefer navy for my sketchbook covers now.'
roof = 'The Marigold observatory roof is copper.'
other = 'The Marigold theater roof is slate.'
budget = 'Our Brook poster printing budget is now $90 in total.'
quotes = [CHAT[1], navy, roof, other, LIMIT, budget, PRICE]
label = 'start'


def emit(event, **fields):
    with lock:
        print(json.dumps(dict(event=event, t=round(monotonic()-start, 4), **fields), default=str),
              file=out, flush=True)


def clear():
    for role, path in paths.items():
        r.check_model_holders(path, name=role)
        emit('clear', role=role)
    assert not live


def sample():
    reading = r.mac_memory()
    samples.append(reading)
    emit('memory', **asdict(reading))
    return reading


model = g.b.NativeModel
construct, release, stream = model.__init__, model.close, model._stream


def opened(self, path, **kw):
    assert not live
    construct(self, path, **kw)
    live.add(self.architecture)
    emit('open', role=self.architecture, context=self.context_size)


def closed(self):
    release(self)
    live.discard(self.architecture)
    emit('close', role=self.architecture)


def observe(self, prompt, **kw):
    evidence = [i for i, text in enumerate(quotes) if text in prompt.text]
    emit('prompt', label=label, role=self.architecture, tokens=len(prompt.tokens), output=prompt.max_tokens,
         reasoning=prompt.reasoning_tokens, private_seconds=prompt.reasoning_seconds, quotes=evidence,
         task=C in prompt.text, digest=sha256(prompt.text.encode()).hexdigest())
    if self.architecture == 'qwen35':
        assert (prompt.reasoning_tokens, prompt.max_tokens, prompt.reasoning_seconds) == (1024, 256, 72)
        assert json.loads(prompt.messages[-1].content)['task'] == C
    yield from stream(self, prompt, **kw)


def admit(text, prior=None):
    turn = g.f.append(app._store, app._session('sources'), text, 'Understood.')
    rows = app.edit_memory(memory_id=prior, proposal=dict(session_id='sources', source_turn_id=str(turn),
                                                         text=text, confirmed=True))
    return next(row['id'] for row in rows if row['text'] == text)


def say(key, text):
    global label
    label = key
    t = monotonic()
    pieces, times = [], []
    def piece(value):
        times.append(monotonic()-t)
        pieces.append(value)
    active = app.reserve(key, str(uuid4()), include_messages=True, text=text)
    response = app.run_turn(active, text, skip_memory=False, on_delta=piece)
    emit('reply', key=key, text=text, outcome=response['outcome'], public=response['reply'],
         seconds=round(monotonic()-t, 4), first=round(times[0], 4) if times else None, delegated='task' in response)
    assert response['outcome'] == 'completed' and pieces and response['reply'] == ''.join(pieces)
    assert app.messages(key)[-1]['content'] == response['reply']
    if 'task' in response:
        job = UUID(response['task']['task_id'])
        if key != 'order':
            app.task(key, job, cancel=True)
            raise AssertionError('Unexpected delegation')
        req = app._l2.scheduler.get_job(profile, job).request
        assert active.turn_id == job == req.turn_id == req.request_id == req.source_turn_id
        assert req.task == text == req.source_context[0].text
        assert req.source_context[0].sources[0].source_id == f'{job}:user'
        assert req.snapshot.profile_id == profile and req.conversation_id == app._session_uuid(key)
        assert req.session_created_at == app._session(key).created_at
        assert req.detached.source_sha256 == sha256(text.encode()).hexdigest()
        emit('authorization', task=job, exact=True, sources=[asdict(s) for s in req.detached.context_sources])
        return job


def journey():
    global label
    app.start()
    status = app.runtime_status()
    emit('defaults', l1=status['l1'], l2=status['l2'])
    assert not status['l2']['pair_eligible'] and not status['l2']['loaded']
    assert status['l1']['embedding'] == 'on' and status['l1']['outputs'] == status['l2']['outputs'] == 'last'
    green = admit(CHAT[1])
    admit(roof)
    admit(other)
    say('ordinary', CHAT[3])
    say('recall', CHAT[2])
    admit(navy, green)
    say('updated', 'What color do I currently prefer for my sketchbook covers?')
    say('project', 'What covers the Marigold observatory roof?')
    old = admit(LIMIT)
    admit(budget, old)
    g.f.append(app._store, app._session('prices'), PRICE, 'Understood.')
    scheduler = app._l2.scheduler
    with scheduler.pause_background(cancellation=g.token()):
        job = say('order', C)
        label = 'work'
        assert len(app.messages('order')) == 2
    if job:
        result = scheduler.wait_result(profile, job, timeout=170)
        finding = result.payload.findings[0] if result.payload and result.payload.findings else None
        emit('result', status=result.status.value, finding=finding.text if finding else None,
             owners=[s.owner for s in finding.sources] if finding else [], cause=result.cancellation_cause)
        assert finding and result.status.value == 'COMPLETED' and finding.sources[0].owner == 'l2'
        with app._lock:
            assert app._lock.wait_for(lambda: app.task('order', job)['status']=='consumed'
                                      or app.task('order', job).get('delivery_error'), timeout=60)
        messages = app.messages('order')
        state = app.task('order', job)['status']
        emit('delivery', status=state, public=messages[-1]['content'], length=len(messages),
             mode=app.runtime_status()['l2']['last_lease_mode'])
        assert state == 'consumed' and len(messages) == 3
    assert {row.content for row in g.b.JSONMemoryStore(app._store).list_active().records} == {roof, other, navy, budget}
    return job, app.messages('order')[-1]['content']


emit('plan', case='N1', script=sha256(Path(__file__).read_bytes()).hexdigest(), policy=asdict(policy),
     code={str(p):sha256(p.read_bytes()).hexdigest() for p in sorted(Path('app').rglob('*.py'))},
     approved_inputs=quotes)
clear()
first = sample()
policy.check(first, first, entry=True, minimum_vm_bytes=12000*2**20)
checked, last = g.preflight('L1')
assert checked == policy
emit('preflight', **asdict(last))
policy.check(last, first, entry=True, minimum_vm_bytes=12000*2**20)
app = session.Application()
assert app.root == root / 'memory'
with patch.object(model, '__init__', opened), patch.object(model, 'close', closed), patch.object(model, '_stream', observe):
    try:
        job, final = journey()
    finally:
        schedulers = [runtime.scheduler for runtime in app._runtimes()]
        app.close()
        drained = all(not s._active and not s._background and not (s._thread and s._thread.is_alive())
                      for s in schedulers)
        emit('drain', schedulers=len(schedulers), drained=drained, live=list(live))
        clear()
        sample()
        assert drained
with g.b.JSONContinuityStore(root / 'memory', profile) as store:
    target, entries = store.open_session(app._session_uuid('order'), with_entries=True)
    assert entries[-1].text == final and len(entries) == (3 if job else 2)
    assert not g.f.recover_findings(store, target, uuid4())
    assert {row.content for row in g.b.JSONMemoryStore(store).list_active().records} == {roof, other, navy, budget}
    emit('reopen', messages=len(entries), active=4, pending=0)
emit('complete', delegated=bool(job))
