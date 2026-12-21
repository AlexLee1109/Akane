"""Desktop harness for isolated exports. Only the window loop is replaced."""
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
case = os.environ['H_CASE']
assert __debug__ and case in ('S1','C1','E1') and Path.cwd().name == 'desktop'
assert not Path('.git').exists() and Path('models').is_symlink()
assert not {'NEXT_L2_CONCURRENT','AKANE_NEXT_L2_CONCURRENT'}.intersection(os.environ)
from app import session
from app.ai.inference import resources as r
from app.ai.inference.model import NativeModel, GenerationMetrics
from scripts import evaluate_step7s5g4 as g

cfg = session.SETTINGS
root = Path.cwd().parent / 'synthetic'
assert Path(os.environ['AKANE_NEXT_DATA_DIR']) == root
assert cfg.qualified_local_l2 and cfg.deliberate_l2 and cfg.l2_execution_seconds == 120
assert cfg.next_l2_concurrent == (case!='S1') and not session._QUALIFIED_PAIRS
assert Path(sys.prefix).resolve() == Path('.venv').resolve()
paths = dict(cfg.model_files())
profile = session._PROFILE_ID
policy = r.local_native_memory(paths['L1'], paths['L2'], 4096, 2048)
out = (here / (case+'.jsonl')).open('x')
start, lock = now(), threading.Lock()
live, thread = {}, threading.local()
factory = ('Please work this out in the background. A factory must supply 1200 valves in a day. '
           'Line A makes 47 valves per hour, costs $29 per hour, and needs a $70 setup. '
           'B makes 65 per hour, costs $46 per hour with a $10 setup. C makes 98 per hour '
           'at $77 per hour with no setup. Each line can run up to 9 whole hours, independently. '
           'Pay setup only if used. Find the cheapest feasible plan, prove it, and report the total '
           'cost and spare valves. Also find the best plan if line A loses two hours.')
warehouse = ('Please work this out in the background. A warehouse needs 54 boxes. A truck holds '
             '12 boxes per trip at $37, a van holds 7 at $22. A single $14 fee applies if any '
             'trucks run. At most 6 trips in total are allowed. Find the cheapest mix. Give the '
             'number of each trip, cost breakdown and unused capacity. Compare feasible alternatives.')
cancel_task = 'Please calculate in the background how the warehouse plan changes for 73 boxes, 12 per truck at $34 and 5 per van at $17, including a $30 fee for any trucks. Compare every feasible mix up to 8 trips.'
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
            assert (prompt.reasoning_tokens, prompt.max_tokens, prompt.reasoning_seconds) == (1024, 512, 72)
            assert json.loads(prompt.messages[-1].content)['task'] in (factory,warehouse,cancel_task)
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
        if not key.startswith("job"):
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



def run_task(key, text, chats=(), cancel=False):
    scheduler = app._l2.scheduler
    with scheduler.pause_background(cancellation=g.token()):
        job = say(key, text)
    if not job:
        emit('no_delegation', key=key)
        return False
    stop = now()+185
    if chats or cancel:
        while now()<stop and scheduler.get_result(profile,job) is None:
            _, m = app._l2.model.generation_metrics()
            if m and m.generator_exit_monotonic is None and (m.reasoning_tokens or 0)>=24:
                if app._residency.decision[0]!='simultaneous' or not app.foreground_ready:
                    break
                emit('ready',key=key,progress=m.sampled_tokens)
                if cancel:
                    fired = False
                    def piece(value):
                        nonlocal fired
                        if not fired and not m.reasoning_closed and m.generator_exit_monotonic is None:
                            fired = True
                            emit('cancel',key=key,progress=m.sampled_tokens)
                            app.task(key,job,cancel=True)
                    message = 'In two sentences, tell me what you like about the night sky.'
                    active = app.reserve('stars', str(uuid4()), include_messages=True, text=message)
                    emit('cancel_reply',outcome=app.run_turn(active,message,skip_memory=False,on_delta=piece)['outcome'])
                else:
                    for i,message in enumerate(chats):
                        if m.generator_exit_monotonic is not None or not app.foreground_ready:
                            break
                        say(key.replace('job','chat')+str(i), message)
                    while now()<stop and m.generator_exit_monotonic is None and not m.reasoning_closed:
                        sleep(.01)
                    if m.reasoning_closed and m.generator_exit_monotonic is None and app.foreground_ready:
                        say(key.replace('job','final'),'In one sentence, describe the smell of fresh coffee.')
                break
            sleep(.025)
    result = scheduler.wait_result(profile,job,timeout=max(0,stop-now()))
    state = app.runtime_status()['l2']
    emit('result', key=key, task=job, status=result.status.value, terminal=result.terminal,
         lease=state['last_lease_mode'], reason=state['concurrency_reason'])
    if result.status.value != 'COMPLETED':
        return False
    assert result.payload.findings[0].sources[0].owner=='l2'
    with app._lock:
        app._lock.wait_for(lambda: app.task(key,job)['status']=='consumed'
                           or app.task(key,job).get('delivery_error'),timeout=55)
    messages = app.messages(key)
    state = app.task(key,job)['status']
    emit('delivery',key=key,status=state,count=len(messages),answer=messages[-1]['content'])
    assert state=='consumed' and len(messages)==3
    return True


def exercise(window):
    global app
    assert window.server is not None
    app = window.server._server.config.app.state.companion
    assert app.root == root
    status = window.api.runtime_health()['inference']
    prefs = window.api.runtime_preferences()
    emit('desktop', l1=status['l1'], l2=status['l2'], saved=prefs['values']['NEXT_L2_CONCURRENT'],
         restart=prefs['restart_required'], history=len(prefs['diagnostics']))
    assert prefs['values']['NEXT_L2_CONCURRENT']==cfg.next_l2_concurrent and not prefs['restart_required']
    assert status['l2']['experimental_allowed']==cfg.next_l2_concurrent
    assert status['l1']['outputs']==status['l2']['outputs']=='last'
    if case=='S1':
        pending = window.api.runtime_preferences({'changes':{'NEXT_L2_CONCURRENT':True}})
        assert pending['restart_required'] and not pending['effective']['concurrent'] and pending['configured']['concurrent']
        emit('restart_required', saved=True, active=False)
        run_task('job_s',warehouse)
    if case=='C1':
        first = run_task('job_1',factory,(
            'Describe a quiet snowy street in three sentences.',
            'Tell me two things that make a library welcoming.',
            'What does a rainbow look like? Answer in two sentences.'))
        if first and app._l2.model.ready:
            second = run_task('job_2',warehouse)
            if second and app._l2.model.ready:
                emit('idle',reading=asdict(r.mac_memory()),**memory())
                end = now()+72
                while now()<end and app._l2.model.snapshot()['loaded']:
                    sleep(.3)
                status = app._l2.model.snapshot()
                emit('idle_end',snapshot=status,reading=asdict(r.mac_memory()),**memory())
                if not status['loaded'] and status['last_unload_reason']=='idle':
                    run_task('job_3',cancel_task,cancel=True)
    if case=='E1':
        run_task('job_e',warehouse,('Describe a river at dawn in three sentences.',
                                     'What does a small bakery smell like?'))
    emit('history',rows=window.api.runtime_preferences()['diagnostics'])


def launch():
    global reset
    emit('plan',case=case,script=sha256(Path(__file__).read_bytes()).hexdigest(),policy=asdict(policy),
         code={str(p):sha256(p.read_bytes()).hexdigest() for p in map(Path,[
             'app/__main__.py','app/config.py','app/session.py','app/ai/inference/resources.py',
             'app/ai/inference/model.py','app/ai/reasoning/findings.py','app/ai/reasoning/tasks.py'])})
    clear()
    try:
        with patch.object(r.NativeMemoryPolicy,'check',checked):
            first = r.mac_memory()
            policy.check(first,first,entry=True,minimum_vm_bytes=12000*2**20)
            verified,last = g.preflight('L1')
            policy.check(last,first,entry=True,minimum_vm_bytes=12000*2**20)
            from llama_cpp import Llama
            reset = Llama.reset
            with (patch.object(NativeModel,'__init__',opened),patch.object(NativeModel,'close',closed),
                  patch.object(NativeModel,'_stream',observe),patch.object(Llama,'reset',reset_context),
                  patch.object(GenerationMetrics,'__setattr__',recorded)):
                window = PopupApp()
                try:
                    exercise(window)
                finally:
                    if window.server is not None:
                        companion = window.server._server.config.app.state.companion
                        schedulers = [rt.scheduler for rt in companion._runtimes()]
                        window.server.shutdown()
                        drained = all(not s._active and not s._background and not (s._thread and s._thread.is_alive())
                                      for s in schedulers)
                        emit('drain',drained=drained,live=sorted(live),threads=len(threading.enumerate()))
                        assert drained
        with g.b.JSONContinuityStore(root,profile) as store:
            for item in store.list_sessions():
                target, entries = store.open_session(item.conversation_id,with_entries=True)
                pending = g.f.recover_findings(store,target,uuid4())
                emit('reopen',messages=len(entries),pending=len(pending))
                assert not pending
    except BaseException as error:
        emit('abort',kind=type(error).__name__,error=str(error))
        raise
    finally:
        clear()
        emit('final',reading=asdict(r.mac_memory()),**memory())


launch()
