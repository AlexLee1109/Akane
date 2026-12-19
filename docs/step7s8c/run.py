"""One isolated C trial. Read README before use. Execute via stdin from patched B export."""
import json
import os
import sys
from pathlib import Path

case = sys.argv[1]
here = Path(os.environ['D'])
matrix = json.loads((here/'experiment-matrix.json').read_text())
os.environ['B_LEDGER'] = str(here/(case+'.jsonl'))
sys.argv[1:] = ['application']
observer = Path('docs/step7s8a/run.py').read_text()
assert 'series_at' in observer and "Path('../synthetic')" in observer
observer = observer.replace("Path('../synthetic')","Path('../synthetic-'+case)")
# Keep the B native observer, guards, process polling, release series and journey.
# Separate subprocess probes around every short draw would dominate screening.
observer = '\n'.join(line for line in observer.splitlines()
                      if not line.lstrip().startswith(("later('generation_start'", "later('draw_sample'", "later('after_generation'")))
exec(compile(observer.rsplit('\nmain()',1)[0], 'B-observer', 'exec'))

from workloads import gemma, request, teacher, qprompt, task
from app.ai.contracts import ReplyTextDelta
from app.ai.reasoning import tasks
from subprocess import check_output

M = 2**20
role,ctx,seed = matrix['roles'][case[0]]
selection = json.loads((here/'provisional.json').read_text()) if case[1] not in matrix['compute'] else {}
which = selection.get(case[0],case[1])
if case[1]=='X':
    which=selection.get(case[0]+'X',which)
batch,micro,k,v,extra = matrix['compute'][which]
if case[1] in matrix['cache']:
    k,v,extra = matrix['cache'][case[1]]
elif case[1]=='X':
    ctx,extra = matrix['context'][case]
elif case=='GI':
    assert (batch,micro,k,v)==(512,128,'Q8_0','Q8_0')
    extra=0
assert case=='GI' or case[1] in (*matrix['compute'],*matrix['cache'],'X')
base = resources.local_native_memory(*dict(cfg.model_files()).values(),4096,2048)
assert asdict(base)==json.loads(Path('docs/step7s8b/policy-before.json').read_text())
allocation = 'gemma_allocation_bytes' if role=='L1' else 'qwen_allocation_bytes'
review = replace(base,**{allocation:getattr(base,allocation)+extra*M},
                 cold_load_allowance_bytes=base.cold_load_allowance_bytes+extra*M)
head = check_output(['git','-C',str(here),'rev-parse','HEAD'],text=True).strip()
emit('plan',case=case,head=head,role=role,context=ctx,batch=batch,micro=micro,K=k,V=v,
     seed=seed,extra=extra,policy=asdict(review))
number = 0


def note(message):
    with (here.parent/'STEP7S8C_RESTART.md').open('a') as f:
        print(f'\n{case} · {message} · {datetime.now(timezone.utc).isoformat()} · {head[:10]}',file=f,flush=True)
        os.fsync(f.fileno())


def config(which_role):
    if case=='GI':
        return (4096 if which_role=='L1' else 2048),512,128,'Q8_0','Q8_0'
    if which_role==role:
        return ctx,batch,micro,k,v
    return 4096,512,256,'Q8_0','Q8_0'


original_load = model._load_with_checkpoints
def configured(llama,lib,cancelled,**kw):
    # The delegated constructor still installs every production checkpoint and abort callback.
    code = next(r for r,path in cfg.model_files() if str(path.resolve())==str(Path(kw['model_path']).resolve()))
    size,b,u,key,value = config(code)
    assert kw['n_ctx']==size and kw['n_gpu_layers']==-1 and kw['use_mmap'] and kw['flash_attn']
    assert kw['offload_kqv'] and kw['op_offload'] and kw['n_threads']==kw['n_threads_batch']==6
    kw.update(n_batch=b,n_ubatch=u,type_k=getattr(lib,'GGML_TYPE_'+key),type_v=getattr(lib,'GGML_TYPE_'+value))
    return original_load(llama,lib,cancelled,**kw)


original_construct = construct
def construct(self,path,**opts):
    global number
    number+=1
    code = next(r for r,p in cfg.model_files() if p.resolve()==path.resolve())
    size,b,u,key,value = config(code)
    label = f'construction {number} {code} {size} {b}/{u} {key}/{value}'
    note(label+' IN PROGRESS. Check ledger and ownership before continuing.')
    try:
        original_construct(self,path,**opts)
        llm=self._llm
        ptr=llm._ctx.ctx
        actual = [int(fn(ptr)) for fn in (api.llama_n_ctx,api.llama_n_batch,api.llama_n_ubatch)]
        logs='\n'.join(allocations)
        pairs=re.findall(r'K \((\w+)\):.*?V \((\w+)\):',logs)
        offload='43/43' if code=='L1' else '33/33'
        emit('effective',role=code,shape=actual,pairs=pairs,swa_full=bool(llm.context_params.swa_full),
             prefix=self.supports_static_prefill,device=self.device)
        assert actual==[size,b,u] and 'MTL0' in self.device
        assert len(pairs)==(2 if code=='L1' else 1)
        assert all((x.upper(),y.upper())==(key,value) for x,y in pairs)
        assert 'offloaded '+offload in logs and re.search(r'flash_attn\s+= enabled',logs)
        assert logs.count('MTL0 KV buffer size')==len(pairs) and 'MTL0 compute buffer size' in logs
        if code=='L2':
            assert 'MTL0 RS buffer size' in logs
    except BaseException:
        if live:
            self.close()
        note(label+' FAILED. Preserve partial results.')
        raise
    note(label+' COMPLETE. Work and cleanup IN PROGRESS.')


def screen():
    path=dict(cfg.model_files())[role]
    _,last=g.preflight(role)
    amount=getattr(review,allocation)
    review.check(last,last,entry=True,allocation_bytes=amount)
    checkpoint('admission')
    scheduler=InferenceScheduler()
    native=None
    token=g.token()
    prompts={}
    try:
        with scheduler.foreground(g.PROFILE,uuid4(),cancellation=token) as lease:
            native=resources.load_model(Native,path,ctx,role,guard=resources.guarded_l2_load,
                cancellation=lease,on_abort=lambda:emit('abort'),exact_context=True,name='Gemma L1' if role=='L1' else 'Qwen L2',
                memory_policy=review,allocation_bytes=amount)
            with resources.guard_sequential_work(lease,read=resources.mac_memory,memory_policy=review,
                                                 foreground=role=='L1'):
                if role=='L1':
                    def turn(engine,store,conversation,label,query):
                        lease.raise_if_cancelled()
                        emit('case',label=label)
                        req=request(store,conversation,query,lease)
                        t=now()
                        first=None
                        pieces=[]
                        for event in engine.stream(req,cancellation=lease):
                            if isinstance(event,ReplyTextDelta):
                                first=first or now()-t
                                pieces.append(event.text)
                        lease.raise_if_cancelled()
                        prompt=engine.last_prompt
                        if prompt is not None:
                            prompts[label]=prompt
                        emit('answer',label=label,status=type(event).__name__,public=''.join(pieces),
                             first_delta=first,elapsed=now()-t,route=engine.last_control_status,
                             fit_error=getattr(engine.last_automatic_info,'error',None),
                             sheets=[i for i in range(6) if prompt and f'Sheet {i}.' in prompt.text])
                    with Store(root/'work',g.PROFILE) as store:
                        gemma(store,native,turn,expansion=case in ('G0','GX'))
                    check_prompt=prompts['boxes']
                    suffix='Box 71 contains two blue pens.'
                else:
                    for label,query in [('reason',B),('reason_long',task(52)),('warm',B)]:
                        prompt=qprompt(native,query)
                        assert (prompt.reasoning_tokens,prompt.reasoning_seconds,prompt.max_tokens)==(1024,72,256)
                        # Diagnostic only. Short private window including boundary, production final allowance.
                        prompt=replace(prompt,reasoning_tokens=48)
                        emit('case',label=label)
                        prompts[label]=prompt
                        response=''.join(native.stream(prompt,cancellation=lease))
                        try:
                            finding=findings._finding_text(response,2048)
                        except ValueError:
                            finding=None
                        emit('answer',label=label,status='valid' if finding else 'invalid',public=finding)
                    check_prompt=prompts['reason_long']
                    suffix='The total is 17 dollars.'
                emit('teacher',**teacher(native,check_prompt,suffix,lease,api))
                checkpoint('warm_idle')
    finally:
        try:
            if native is not None:
                native.close()
        finally:
            scheduler.shutdown()
            emit('drained',active=scheduler._active is not None,owners=sorted(live))


if case=='GI':
    emit('candidate',files={f:sha256(Path(f).read_bytes()).hexdigest() for f in
         ('app/session.py','app/ai/inference/model.py','app/ai/inference/resources.py')},
         context=[4096,2048],batch=512,micro=128,override=False)
elif case!='QX':
    application=screen
else:
    # This changes only the acquisition size in the disposable host. Preserve the approved
    # default protocol and caps, as changing both app settings would implicitly alter them.
    open_lazy=session._open_lazy_runtime
    def expanded(startup,path,*,context_size,**kw):
        assert context_size==2048
        return open_lazy(startup,path,context_size=ctx,**kw)
    session._open_lazy_runtime=expanded
    session.local_native_memory=lambda *args:review
    original_observe=observe
    def observe(self,prompt,**kw):
        if self.architecture=='qwen35':
            from app.ai.contracts import ReasoningContext
            from types import SimpleNamespace
            limits=tasks.production_limits(bounded_reasoning=True,remote_timeout=None,execution_seconds=120).worker_limits()
            text=task(88)
            synthetic=SimpleNamespace(task=text,source_context=[SimpleNamespace(text=text)])
            fitted,_=findings._fit_automatic_finding(self,synthetic,limits,ReasoningContext(),deliberate=True,
                                                   bounded_reasoning=True,cancellation=kw['cancellation'])
            emit('capacity',prompt=len(fitted.tokens),private=fitted.reasoning_tokens,
                 final=fitted.max_tokens,deadline=fitted.reasoning_seconds,generated=False)
        yield from original_observe(self,prompt,**kw)

note('IN PROGRESS. Exclusive ledger '+case+'.jsonl. No retry.')
try:
    with ExitStack() as scope:
        if case!='GI':
            scope.enter_context(patch.object(model,'_load_with_checkpoints',configured))
        main()
except BaseException as failure:
    note(('BLOCKED' if denied else 'FAILED')+' '+type(failure).__name__+'. Inspect terminal rows and stderr before next action.')
    raise
else:
    emit('complete',case=case,constructions=number,denied=denied)
    note('COMPLETE. '+str(number)+' constructions. No holders. Inspect results before next gate.')
