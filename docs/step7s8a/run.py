"""Single-use observer. Run from a clean linked export with python - MODE < run.py."""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

now = time.monotonic
start = now()
lib = ctypes.CDLL('/usr/lib/libproc.dylib')
pid = os.getpid()


def process():
    # Darwin proc_taskinfo and rusage_info_v2. Report binary MiB.
    task = (ctypes.c_int32 * 24)()
    usage = (ctypes.c_uint64 * 20)()
    if lib.proc_pidinfo(pid, 4, 0, task, 96) != 96 or lib.proc_pid_rusage(pid, 2, usage):
        raise OSError('process counters')
    sizes = ctypes.cast(task, ctypes.POINTER(ctypes.c_uint64))
    return [round(x / 2**20, 3) for x in (sizes[1], usage[9], sizes[0])] + [task[21]]


early = process()
import re
import threading
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from subprocess import check_output
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID, uuid4, uuid5

mode, = sys.argv[1:]
assert mode in ('worker', 'application', 'idle', 'remaining', 'receipt')
os.umask(0o077)
scratch = TemporaryDirectory()
root = Path(scratch.name).resolve()
os.environ.update(AKANE_NEXT_DATA_DIR=str(root/'memory'), AKANE_DATA_DIR=str(root/'legacy'),
                  AKANE_NEXT_L2_CONCURRENT='false', AKANE_TIMING='false')
sys.path.insert(0, 'tests')
out = Path('../'+mode+'.jsonl').open('x')
lock = threading.Lock()


def emit(event, **data):
    with lock:
        print(json.dumps(dict(t=round(now()-start, 6), event=event, **data),
                         separators=(',', ':')), file=out, flush=True)


def checkpoint(name):
    stats = check_output(['vm_stat'], text=True)
    pages = dict(re.findall(r'^([\w -]+):\s+(\d+)\.', stats, re.M))
    emit(name, p=process(), fd=len(os.listdir('/dev/fd'))-1, python_threads=threading.active_count(),
         vm={k: int(pages[k]) for k in ('Pageins','Pageouts','Pages occupied by compressor',
             'Pages stored in compressor','Pages wired down','File-backed pages','Pages free')},
         memory=asdict(resources.mac_memory()))


emit('python', p=early, utc=datetime.now(timezone.utc).isoformat(), python=sys.version, mode=mode)
emit('observer', p=process())
from app import session
from app.ai.inference import model, resources
emit('session', p=process())
import companion_http
from app import server
emit('server_import', p=process())
from app.ai.conversation import dialogue
from app.ai.host import ConversationHost
from app.ai.memory import compaction, context, storage
from app.ai.reasoning import reasoning, findings
from app.ai.reasoning.scheduler import InferenceScheduler
from scripts import evaluate_step7s5g4 as g
from scripts.native_step7s5g6 import CHAT, B, AFTER

cfg = session.SETTINGS
assert cfg.qualified_local_l2 and cfg.deliberate_l2 and not cfg.next_l2_concurrent
assert cfg.l2_execution_seconds == 120 and cfg.next_auto_delegation and cfg.next_async_delegation
cfg.validate_model_files()
checkpoint('headless')
import llama_cpp as lc
from llama_cpp import llama_cpp as api
emit('binding', p=process(), version=lc.__version__, info=api.llama_print_system_info().decode(),
     sampling=[model._TEMPERATURE,model._SAMPLING,model._QWEN_THINKING_SAMPLING],
     files=[[k,path.name,path.stat().st_size] for k,path in cfg.model_files()],
     policy=asdict(resources.local_native_memory(*dict(cfg.model_files()).values(),4096,2048)))
Native = model.NativeModel
Store = storage.JSONContinuityStore
live = set()
series = []
stop = threading.Event()


def sample():
    while not stop.wait(.1):
        series.append((now(), *process()))


def peaks(t):
    rows = [row for row in reversed(series.copy()) if row[0] >= t]
    return dict(n=len(rows), peak=[max(c) for c in list(zip(*rows))[1:]])


@api.llama_log_callback
def log(level, text, _):
    if loading and text:
        line = text.decode(errors='replace').strip()
        if re.search(r'buffer size|KV self|MiB|offloaded |n_(ctx|swa|layer|head|embd|batch|ubatch)|flash_attn|graph (nodes|splits)|recurrent|swa_full|cache size',line):
            if len(line)<300 and 'tokenizer' not in line:
                allocations.append(line)


loading = False
allocations = []
init, close, stream = Native.__init__, Native.close, Native._stream
check = resources.NativeMemoryPolicy.check


def guarded(self, reading, baseline, **kw):
    frame = sys._getframe(1)
    phase = frame.f_locals.get('boundary', frame.f_code.co_name)
    if phase == 'check_loading' and frame.f_back.f_code.co_name == 'checkpoint':
        phase = frame.f_back.f_locals['boundary']
    try:
        check(self, reading, baseline, **kw)
    except Exception as exc:
        global denied
        denied = True
        emit('denied', phase=phase, p=process(), error=str(exc), memory=asdict(reading))
        raise
    emit('guard', phase=phase, p=process(), m=list(asdict(reading).values()), options=kw)


def construct(self, path, **kw):
    global loading
    assert not live
    emit('construct', file=path.name, p=process())
    allocations.clear()
    loading = True
    t = now()
    try:
        init(self,path,**kw)
    finally:
        loading = False
        emit('construction_end', seconds=now()-t, p=process(), allocations=allocations, **peaks(t))
    live.add(self.architecture)
    meta = self._llm.metadata
    emit('owner', arch=self.architecture, ctx=self.context_size, device=self.device,
         prefix=self.supports_static_prefill, meta={k:v for k,v in meta.items()
            if k.startswith((self.architecture+'.','general.')) and len(str(v))<256})


def release(self):
    if mode=='worker' and live and not denied:
        time.sleep(1)
        checkpoint('warm_idle')
    t = now()
    emit('release', arch=self.architecture, p=process())
    close(self)
    live.discard(self.architecture)
    emit('released', seconds=now()-t, p=process())


def observe(self, prompt, **kw):
    worker = self.architecture=='qwen35'
    self.seed = 84121 if worker else 320
    llm = self._llm
    evaluate, generate, draw = llm.eval, llm.generate, llm.sample
    marks = {}
    def counters():
        d = api.llama_perf_context(llm._ctx.ctx)
        return (d.n_p_eval,d.t_p_eval_ms,d.n_eval,d.t_eval_ms,d.n_reused)
    original = counters()
    drawn = 0
    t = now()
    emit('input', arch=self.architecture, p=process(), tokens=len(prompt.tokens), reserve=prompt.max_tokens,
         seed=self.seed, digest=sha256(prompt.text.encode()).hexdigest(), spoken=kw['exact_spoken'],
         reasoning=prompt.reasoning_tokens, seconds=prompt.reasoning_seconds)

    def evaluate_tokens(tokens):
        if drawn:
            return evaluate(tokens)
        before = now()
        result = evaluate(tokens)
        marks.update(prefill=now()-before, evaluated=len(tokens), after_eval=process(), prefill_peak=peaks(before))
        return result

    def generate_phase(*args, **opts):
        if opts.get('reset') is False:
            marks.update(final_start=now()-t, transition=now()-marks['last_draw'])
        return generate(*args, **opts)

    def sample_token(*args, **opts):
        nonlocal drawn
        value = draw(*args, **opts)
        drawn += 1
        marks['last_draw'] = now()
        if drawn == 1:
            marks["first_peak"] = peaks(t)
        if drawn <= 2:
            marks['draw'+str(drawn)] = now()-t
        if 'final_start' in marks and 'first_final' not in marks:
            marks['first_final'] = now()-t
        return value

    try:
        with (patch.object(llm,'eval',evaluate_tokens), patch.object(llm,'generate',generate_phase),
              patch.object(llm,'sample',sample_token)):
            yield from stream(self,prompt,**kw)
    finally:
        metrics = self.last_metrics
        marks["backend_delta"] = [x-y for x,y in zip(counters(),original)]
        marks.pop('last_draw',None)
        emit('stop', p=process(), **peaks(t), **marks, draws=drawn, decode=metrics.decode_tokens_per_second,
             **{k:v for k,v in asdict(metrics).items() if not k.endswith('monotonic')})


def timed(owner, name):
    fn = getattr(owner,name)
    def wrapper(*args, **kw):
        t, cpu = now(), time.thread_time()
        try:
            return fn(*args, **kw)
        finally:
            elapsed = now()-t
            emit(name, ms=round(elapsed*1000,4), cpu=round((time.thread_time()-cpu)*1000,4))
    return patch.object(owner,name,wrapper)


def install(stack):
    api.llama_log_set(log,None)
    stack.callback(api.llama_log_set,lc._logger.llama_log_callback,None)
    for obj,name,fn in [(Native,'__init__',construct),(Native,'close',release),(Native,'_stream',observe),
                        (resources.NativeMemoryPolicy,'check',guarded)]:
        stack.enter_context(patch.object(obj,name,fn))
    for obj,names in [
        (Native,'prepare'), (lc.Llama,'tokenize'), (session,'guarded_l2_load'),
        (resources.LocalResidency,'restore'), (resources.LazyL2,'acquire unload'),
        (findings,'_fit_automatic_finding _finding_text validated_finding'),
        (reasoning,'archive_finding'), (Store,'append_turn commit_continuation'),
        (ConversationHost,'_publish_admission _validate_delivery _commit_delivery'),
        (InferenceScheduler,'submit_background publish_reserved pin_result consume_result _finish'),
        (dialogue,'prepare_automatic'), (context.ContextAssembler,'assemble'),
        (context,'relevant_groups prior_exchanges historical_evidence'), (storage,'_publish')]:
        for name in names.split():
            stack.enter_context(timed(obj,name))


def worker():
    # G4 uses C's scheduler trial and the real bounded automatic protocol.
    cases = [next(x for x in g.cases(split) if x[0]==name)
             for split,name in [('dev','press-good'), ('controls','fee-good')]]
    def read():
        reading = resources.mac_memory()
        emit("worker_read", memory=asdict(reading))
        return reading
    with patch.object(g, "mac_memory", read):
        g.worker(root,root/"worker",cases)
    for line in (root/'worker/results.jsonl').read_text().splitlines():
        row = json.loads(line)
        emit('result', **{k:row.get(k) for k in ('case','status','finding','input','private','final',
            'boundary','finish','cancel_origin','sha256','queue','total','private_s','final_s','memory')})


def idle():
    with ExitStack() as stack:
        app = stack.enter_context(closing(session.Application()))
        checkpoint('application_created')
        backend = server.BackgroundServer('127.0.0.1',0,server.create_app(app))
        stack.callback(backend._socket.close)
        checkpoint('server_bound')
        store = stack.enter_context(Store(root/'l3', g.PROFILE))
        current = store.create_session()
        memory = g.b.JSONMemoryStore(store)
        checkpoint('store')
        scheduler = InferenceScheduler(prioritize_tasks=True)
        stack.callback(scheduler.shutdown)
        checkpoint('scheduler')
        for i in range(8):
            g.f.append(store,current,f'Synthetic record {i}.','Recorded.')
        summary = compaction.JSONSummaryStore(store)
        for obj,names in [(Store,'get_session transcript'),(type(memory),'list_active'),
                          (type(summary),'capture_segment'),(json,'dump'),(os,'fsync')]:
            for name in names.split():
                stack.enter_context(timed(obj,name))
        for i in range(3):
            with store._locked():
                t = now()
                store._load(current.conversation_id)
                emit('locked_read',ms=1000*(now()-t))
            store.get_session(current.conversation_id)
            store.transcript(current.conversation_id)
            memory.list_active(repair=False)
            summary.capture_segment(current.conversation_id,limits=compaction.CompactionLimits(),cancellation=g.token())
            g.f.append(store,current,f'Extra record {i}.','Recorded.')


def main():
    for role,path in cfg.model_files():
        resources.check_model_holders(path,name=role)
    poller = threading.Thread(target=sample)
    poller.start()
    try:
        with ExitStack() as stack:
            install(stack)
            checkpoint('before')
            if mode=='worker':
                worker()
            elif mode=='idle':
                idle()
            else:
                application()
    except BaseException as exc:
        emit('interrupted',reason=type(exc).__name__)
        raise
    finally:
        stop.set()
        poller.join()
        checkpoint('shutdown')
        time.sleep(2)
        for role,path in cfg.model_files():
            resources.check_model_holders(path,name=role)
        assert not live
        checkpoint('no_holders')
        scratch.cleanup()


denied = False


def application():
    from app.ai.memory import findings as archive
    profile = session._PROFILE_ID
    sid = session.Application._session_uuid('popup')
    transcripts = {}

    def send(key, text, label):
        assert len(text)<=cfg.max_input_chars
        emit('request', case=label, chars=len(text), p=process())
        t = now()
        chunks = []
        first = None
        with companion_http.http(url,'/api/chat/stream',
                dict(message=text,session_id=key,request_id=str(uuid4()))) as response:
            for line in response:
                row = json.loads(line)
                if row['type']=='delta':
                    first = first or now()-t
                    chunks.append(row['content'])
        elapsed = now()-t
        reply = row.get('reply','')
        job = row.get('task')
        emit('reply', case=label, outcome=row['outcome'], delegated=bool(job), public=reply,
             ttft=first, seconds=elapsed, deltas=len(chunks),
             tokens=len(app._l1.model._llm.tokenize(reply.encode(),add_bos=False,special=False)))
        if label=='long' and row['outcome']=='failed' and not chunks and not job:
            emit('failed_long_retained')
            return
        assert row['type']=='done' and row['outcome']=='completed'
        assert reply==''.join(chunks)==app.messages(key)[-1]['content']
        if job:
            jid = UUID(job['task_id'])
            if label!='B':
                app.task(key,jid,cancel=True)
                emit('unexpected_route',case=label)
                return
            item = scheduler.get_job(profile,jid)
            request = item.request
            assert jid==UUID(row['generation_id'])==request.request_id==request.turn_id==request.source_turn_id
            assert item.profile_id==request.snapshot.profile_id==profile
            assert sid==request.conversation_id and request.session_created_at==app._store.get_session(sid).created_at
            assert request.task==app._host.delegation_status()['authorized'].request.task==request.source_context[0].text==B
            assert request.source_context[0].sources[0].source_id==f'{jid}:user'
            emit('authorized', task=str(jid), digest=request.detached.source_sha256, session=str(sid))
            return jid

    def state(store):
        current = store.get_session(sid)
        pending = len(g.f.recover_findings(store,current,uuid4()))
        with store._locked():
            data = store._load(sid)[0]
            try:
                receipts = archive._receipts(store,current)['findings']
            except FileNotFoundError:
                receipts = {}
        emit('durable',revision=current.revision,pending=pending,receipts=list(receipts),
             continuations=list(data.get('continuations',{})))
        return data,receipts,pending

    if mode=='receipt':
        fixture = json.loads(Path('docs/step7s7a/synthetic.json').read_text())['press-good']
        folder = root/'press'
        for relative,contents in fixture.items():
            path = (folder/relative).resolve()
            assert path.is_relative_to(folder) and path.suffix=='.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(contents))
        with Store(folder,g.PROFILE) as seeded:
            current = seeded.get_session(uuid5(g.PROFILE,'press-good'))
            assert len(g.f.recover_findings(seeded,current,uuid4()))==1
            emit('press_pending',pending=1)
    with ExitStack() as stack:
        stack.enter_context(timed(archive,'_receipts'))
        app = stack.enter_context(closing(session.Application()))
        assert app.root.resolve()==root/'memory'
        stack.enter_context(patch.object(server,'SETTINGS',replace(server.SETTINGS,
                            server_api_token='isolated-test-credential')))
        policy, baseline = g.preflight('L1')
        if mode=='application':
            policy.check(baseline,baseline,entry=True,allocation_bytes=policy.qwen_allocation_bytes)
        checkpoint('admission')
        url = stack.enter_context(companion_http.listener(app))
        scheduler = app._l2.scheduler
        assert app.ready and app.runtime_status()['l2']['execution_policy']=='sequential'
        assert not app.runtime_status()['l2']['loaded']
        checkpoint('listening')
        with scheduler.pause_background(cancellation=g.token()):
            app._session('popup')
            job = send('popup',B,'B') if mode=='application' else None
        emit('dispatch',admitted=bool(job))
        delivered = None
        if job:
            result = scheduler.wait_result(profile,job,timeout=200)
            finding = result.payload.findings[0] if result.payload else None
            emit('result',status=result.status.value, finding=finding.text if finding else None,
                 cause=str(result.cancellation_cause), foreground=app._residency.phase)
            if finding:
                with app._lock:
                    app._lock.wait_for(lambda: app.task('popup',job)['status']=='consumed'
                        or app.task('popup',job).get('delivery_error'),timeout=80)
            status = app.task('popup',job)['status']
            if status=='consumed':
                delivered = app.messages('popup')[-1]['content']
            emit('delivery',state=status,public=delivered,
                 tokens=len(app._l1.model._llm.tokenize(delivered.encode(),add_bos=False,special=False))
                 if delivered else None, by=str(scheduler.get_job(profile,job).delivered_turn_id))
        checkpoint('post_worker')
        resources.check_model_holders(cfg.next_l2_model_path)
        keys = ['popup']
        if app.foreground_ready and resources.mac_memory().pressure==1:
            with scheduler.pause_background(cancellation=g.token()):
                if mode=='application':
                    send('popup',AFTER,'follow_up')
                if not denied:
                    quote = 'My preferred tea is jasmine tea.'
                    turn = g.f.append(app._store, app._session('tea'),quote,'Acknowledged.')
                    app.edit_memory(proposal=dict(session_id='tea', source_turn_id=str(turn),
                                                  text=quote,confirmed=True))
                    keys.append('tea')
                    if mode=='application':
                        keys += ['art','direct']
                        for key,message,label in [('art',CHAT[0],'casual'),('art','What did I just finish?','warm'),
                                                  ('direct',CHAT[3],'fact')]:
                            send(key,message,label)
                    boxes = [('medium',72),('long',202)] if mode=='application' else [('bounded',138)]
                    if mode=='receipt':
                        boxes = []
                    for key,count in boxes:
                        keys.append(key)
                        text = ''.join(f'Box {i}: {i%7+1} blue pens, {i%3+1} red.\n' for i in range(count))
                        send(key,text+'What does the last box contain? Answer in one sentence.',key)
                    if mode=='receipt':
                        with Store(folder,g.PROFILE) as store:
                            guard = lambda token: resources.guard_sequential_work(token,memory_policy=policy,foreground=True)
                            emit('request',case='validated_press')
                            _,answer,error = g.deliver(store,'press-good',app._l1.model,guard)
                            emit('synthesis',public=answer,ok=not error,
                                 tokens=len(app._l1.model._llm.tokenize(answer.encode(),add_bos=False,special=False)))
            time.sleep(1)
            checkpoint('warm_idle')
        snapshot = state(app._store)
        for key in keys:
            transcripts[key] = [(e['role'],e['content']) for e in app.messages(key)]
        approved = g.b.JSONMemoryStore(app._store).list_active(repair=False).records
    if mode=='receipt':
        with Store(folder,g.PROFILE) as reopened:
            current = reopened.get_session(uuid5(g.PROFILE,'press-good'))
            with reopened._locked():
                receipts = archive._receipts(reopened,current)['findings']
                continued = reopened._load(current.conversation_id)[0]['continuations']
            assert len(receipts)==1 and list(receipts)==list(continued)
            assert next(iter(continued.values()))['reply']['content']==answer
            assert not g.f.recover_findings(reopened,current,uuid4())
            emit('press_reopened',receipts=1,continuations=1,pending=0)
    with Store(root/'memory',profile) as store:
        assert snapshot==state(store)
        for key,rows in transcripts.items():
            assert rows==[(e.role,e.text) for e in store.transcript(session.Application._session_uuid(key))]
        assert approved==g.b.JSONMemoryStore(store).list_active(repair=False).records
        if delivered:
            assert list(snapshot[0]['continuations'])==list(snapshot[1])==[str(job)] and not snapshot[2]
        emit('reopened',messages={k:len(v) for k,v in transcripts.items()},approvals=len(approved))


main()
