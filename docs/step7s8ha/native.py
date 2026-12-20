"""Single H1 attempt in an isolated export. Record timing and counters, never private tokens."""
import ctypes
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import threading
from time import perf_counter as now, sleep
from unittest.mock import patch
from uuid import UUID, uuid4

here = Path(__file__).resolve().parent
assert __debug__ and sys.argv[1:] == ['H1'] and Path.cwd().name == 'live'
assert Path('models').is_symlink() and not Path('.git').exists() and here.parents[1] != Path.cwd()
root = Path.cwd().parent / 'H1'
root.mkdir(mode=0o700)
os.environ.update(AKANE_NEXT_DATA_DIR=str(root / 'memory'), AKANE_DATA_DIR=str(root / 'legacy'),
                  AKANE_NEXT_L2_CONCURRENT='true')
from app import session
from app.ai.inference import resources as r
from app.ai.inference.model import NativeModel, GenerationMetrics
from scripts import evaluate_step7s5g4 as g
from scripts.native_step7s5g6 import B

cfg = session.SETTINGS
assert cfg.qualified_local_l2 and cfg.deliberate_l2 and cfg.l2_execution_seconds == 120
assert not session._QUALIFIED_PAIRS and cfg.next_l2_concurrent
assert (cfg.next_l1_embedding, cfg.next_l1_outputs, cfg.next_l2_outputs) == ('on', 'last', 'last')
paths = dict(cfg.model_files())
profile = session._PROFILE_ID
policy = r.local_native_memory(paths['L1'], paths['L2'], 4096, 2048)
assert policy == r.UNIFIED_NATIVE_MEMORY and r.calibrated_host()
out = (here / 'H1.jsonl').open('x')
start, lock = now(), threading.Lock()
live = {}
thread = threading.local()
chat = 'Tell me in three sentences what a quiet rainy morning by the window feels like.'


def emit(event, **fields):
    with lock:
        print(json.dumps(dict(event=event, t=round(now()-start, 6), **fields), default=str),
              file=out, flush=True)


def clear():
    for role, path in paths.items():
        r.check_model_holders(path, name=role)
        emit('clear', role=role)
    assert not live


# Same TASK_VM_INFO layout as the project's llama_memory_benchmark.ProcessMemory.
lib = ctypes.CDLL('/usr/lib/libSystem.dylib')
task = ctypes.c_uint32.in_dll(lib, 'mach_task_self_')
info = lib.task_info
info.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]


def memory():
    data = (ctypes.c_uint64 * 128)()
    count = ctypes.c_uint32(ctypes.sizeof(data) // 4)
    if info(task, 22, data, ctypes.byref(count)) or count.value < 38:
        return dict(unavailable=True)
    return dict(rss=data[2], physical=data[18], compressed=data[15])


check = r.NativeMemoryPolicy.check
construct, release, stream = NativeModel.__init__, NativeModel.close, NativeModel._stream
assign = GenerationMetrics.__setattr__


def checked(self, reading, baseline, **kw):
    error = None
    try:
        return check(self, reading, baseline, **kw)
    except r.L2ResourceError as failure:
        error = str(failure)
        raise
    finally:
        emit('guard', reading=asdict(reading), options=kw, denial=error, live=sorted(live), **memory())


def opened(self, path, **kw):
    role = 'L1' if path == paths['L1'] else 'L2'
    emit('construct', role=role, live=sorted(live))
    assert role not in live
    construct(self, path, **kw)
    llm = self._llm
    live[role] = id(llm)
    emit('open', role=role, device=self.device, context=self.context_size, layers=llm.model_params.n_gpu_layers,
         binding=id(llm), ctx=id(llm._ctx), model=id(llm._model), batch=id(llm._batch), slot=id(self._slot),
         turns=self.turns is not None, **memory())


def closed(self):
    release(self)
    role = 'L1' if self.architecture == 'gemma4' else 'L2'
    live.pop(role, None)
    emit('close', role=role, **memory())


def reset_context(self):
    emit('reset', binding=id(self), ctx=id(self._ctx))
    return reset(self)


def recorded(self, name, value):
    assign(self, name, value)
    if name == 'last_checkpoint_monotonic' and value is not None and hasattr(thread, 'owner'):
        llm = thread.owner._llm
        emit('draw', role=thread.role, at=round(value-start, 6), n=self.sampled_tokens,
             private=self.reasoning_tokens is not None and self.reasoning_boundary is None,
             ctx=id(llm._ctx), sampler=id(llm._sampler), position=llm.n_tokens)


def observe(self, prompt, **kw):
    role = 'L1' if self.architecture == 'gemma4' else 'L2'
    thread.owner, thread.role = self, role
    emit('generation', role=role, ctx=id(self._llm._ctx), scheduler=id(app._l1.scheduler if role=='L1' else app._l2.scheduler),
         token=id(kw['cancellation']), worker=threading.get_ident(), turns=self.turns is not None,
         tokens=len(prompt.tokens), output=prompt.max_tokens, reasoning=prompt.reasoning_tokens,
         private_seconds=prompt.reasoning_seconds)
    try:
        if role == 'L2':
            assert (prompt.reasoning_tokens, prompt.max_tokens, prompt.reasoning_seconds) == (1024, 256, 72)
            assert json.loads(prompt.messages[-1].content)['task'] == B
        yield from stream(self, prompt, **kw)
    finally:
        emit('exit', role=role, metrics=asdict(self.last_metrics) if self.last_metrics else None)
        del thread.owner


def say(key, text):
    pieces, times = [], []

    def piece(value):
        times.append(now()-start)
        pieces.append(value)

    emit('send', key=key, text=text)
    active = app.reserve(key, str(uuid4()), include_messages=True, text=text)
    response = app.run_turn(active, text, skip_memory=False, on_delta=piece)
    emit('reply', key=key, outcome=response['outcome'], public=response.get('reply'),
         first=times[0] if times else None, last=times[-1] if times else None, delegated='task' in response)
    if 'task' in response:
        job = UUID(response['task']['task_id'])
        if key != 'order':
            app.task(key, job, cancel=True)
            emit('unexpected_delegation_cancelled', task=job)
            return
        req = app._l2.scheduler.get_job(profile, job).request
        assert active.turn_id == job == req.turn_id == req.request_id == req.source_turn_id
        assert req.task == text == req.source_context[0].text
        assert req.source_context[0].sources[0].source_id == f'{job}:user'
        assert req.snapshot.profile_id == profile and req.conversation_id == app._session_uuid(key)
        assert req.session_created_at == app._session(key).created_at
        assert req.detached.source_sha256 == sha256(text.encode()).hexdigest()
        emit('authorization', task=job, exact=True)
        return job


def journey():
    app.start()
    status = app.runtime_status()
    emit('defaults', l1=status['l1'], l2=status['l2'])
    assert status['l2']['experimental_allowed'] and not status['l2']['pair_qualified']
    assert status['l1']['embedding'] == 'on' and status['l1']['outputs'] == status['l2']['outputs'] == 'last'
    assert app._residency.turns is None and not status['l2']['loaded']
    scheduler = app._l2.scheduler
    with scheduler.pause_background(cancellation=g.token()):
        job = say('order', B)
    if not job:
        emit('no_delegation')
        return
    deadline = now()+170
    while now() < deadline and scheduler.get_result(profile, job) is None:
        _, m = app._l2.model.generation_metrics()
        if m and (m.reasoning_tokens or 0) >= 24 and m.reasoning_boundary is None:
            if app._residency.decision[0] == 'simultaneous' and app.foreground_ready:
                emit('ongoing', private_count=m.reasoning_tokens, l2=app.runtime_status()['l2'])
                try:
                    say('ordinary', chat)
                except Exception as error:
                    emit('foreground_error', reason=str(error))
            break
        sleep(.02)
    result = scheduler.wait_result(profile, job, timeout=max(0, deadline-now()))
    finding = result.payload.findings[0] if result.payload and result.payload.findings else None
    emit('result', status=result.status.value, finding=finding.text if finding else None,
         owners=[s.owner for s in finding.sources] if finding else [], cause=result.cancellation_cause,
         error=result.error, l2=app.runtime_status()['l2'])
    if result.status.value == 'COMPLETED':
        assert finding and finding.sources[0].owner == 'l2'
        with app._lock:
            app._lock.wait_for(lambda: app.task('order', job)['status']=='consumed'
                               or app.task('order', job).get('delivery_error'), timeout=60)
        messages = app.messages('order')
        state = app.task('order', job)['status']
        emit('delivery', status=state, public=messages[-1]['content'], length=len(messages))
        assert state == 'consumed' and len(messages) == 3
    return result.status.value


def run():
    global app, reset
    emit('plan', case='H1', script=sha256(Path(__file__).read_bytes()).hexdigest(), policy=asdict(policy),
         code={str(p):sha256(p.read_bytes()).hexdigest() for p in
               map(Path, ['app/session.py','app/config.py','app/ai/inference/resources.py','app/ai/inference/model.py'])})
    clear()
    with patch.object(r.NativeMemoryPolicy, 'check', checked):
        first = r.mac_memory()
        policy.check(first, first, entry=True, minimum_vm_bytes=12000*2**20)
        verified, last = g.preflight('L1')
        assert verified == policy
        policy.check(last, first, entry=True, minimum_vm_bytes=12000*2**20)
        from llama_cpp import Llama
        reset = Llama.reset
        app = session.Application()
        assert app.root == root / 'memory'
        with (patch.object(NativeModel, '__init__', opened), patch.object(NativeModel, 'close', closed),
              patch.object(NativeModel, '_stream', observe), patch.object(Llama, 'reset', reset_context),
              patch.object(GenerationMetrics, '__setattr__', recorded)):
            try:
                outcome = journey()
            finally:
                schedulers = [runtime.scheduler for runtime in app._runtimes()]
                app.close()
                drained = all(not s._active and not s._background and not (s._thread and s._thread.is_alive())
                              for s in schedulers)
                emit('drain', schedulers=len(schedulers), drained=drained, live=sorted(live))
                assert drained
    with g.b.JSONContinuityStore(root / 'memory', profile) as store:
        target, entries = store.open_session(app._session_uuid('order'), with_entries=True)
        pending = g.f.recover_findings(store, target, uuid4())
        emit('reopen', messages=len(entries), pending=len(pending))
        assert len(entries) == (3 if outcome == 'COMPLETED' else 2) and not pending


try:
    run()
except BaseException as failure:
    emit('abort', error=str(failure), kind=type(failure).__name__)
    raise
finally:
    clear()
    emit('final', reading=asdict(r.mac_memory()), **memory())
