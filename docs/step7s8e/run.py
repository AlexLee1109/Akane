"""One isolated E trial. Read README before use. Execute via stdin from patched B export."""
import json
import os
import sys
from pathlib import Path

case = sys.argv[1]
here = Path(os.environ['D'])
matrix = json.loads((here/'experiment-matrix.json').read_text())
micro,threads,batch_threads = matrix['trials'][case]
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

from workloads import gemma, request, teacher
from app.ai.contracts import ReplyTextDelta
from subprocess import check_output

M = 2**20
base = resources.local_native_memory(*dict(cfg.model_files()).values(),4096,2048)
assert asdict(base) == json.loads((here/matrix['policy']).read_text())
inventory = json.loads((here/'inventory.json').read_text())
assert lc.__version__==inventory['version']
assert [model._TEMPERATURE,model._SAMPLING,model._QWEN_THINKING_SAMPLING]==inventory['sampling']
assert [[r,p.name,p.stat().st_size] for r,p in cfg.model_files()]==inventory['files']
head = check_output(['git','-C',str(here),'rev-parse','HEAD'],text=True).strip()
files = {f:sha256(Path(f).read_bytes()).hexdigest() for f in
         ('app/session.py','app/ai/inference/model.py','app/ai/inference/resources.py')}
if case=='EM':
    old = map(json.loads,Path('docs/step7s8c/GI.jsonl').read_text().splitlines())
    assert files==next(r for r in old if r['event']=='candidate')['files']
else:
    for f,digest in files.items():
        assert sha256(check_output(['git','-C',str(here),'show',matrix['start']+':'+f])).hexdigest()==digest
emit('plan',case=case,head=head,files=files,threads=[threads,batch_threads],batch=512,
     micro=micro,thread_override=case=='GT',policy=asdict(base))
number = 0


def note(message):
    with (here.parent/'STEP7S8E_RESTART.md').open('a') as f:
        print(f'\n{case} · {message} · {datetime.now(timezone.utc).isoformat()} · {head[:10]}',file=f,flush=True)
        os.fsync(f.fileno())


original_preflight = g.preflight
def preflight(role):
    policy,last = original_preflight(role)
    emit('starting_pool',memory=asdict(last),minimum_mib=matrix['start_screen_MiB'])
    if last.available_vm_bytes < matrix['start_screen_MiB']*M:
        raise resources.L2ResourceError('Outside comparison screen')
    return policy,last


original_construct = construct
def construct(self,path,**opts):
    global number
    number += 1
    code = next(r for r,p in cfg.model_files() if p.resolve()==path.resolve())
    size = matrix['roles'][code]['context']
    label = f'construction {number} {code} {size} 512/{micro} threads {threads}/{batch_threads}'
    note(label+' started. No retry.')
    try:
        original_construct(self,path,**opts)
        llm=self._llm
        ptr=llm._ctx.ctx
        shape=[int(fn(ptr)) for fn in (api.llama_n_ctx,api.llama_n_batch,api.llama_n_ubatch)]
        counts=[int(fn(ptr)) for fn in (api.llama_n_threads,api.llama_n_threads_batch)]
        flags=dict(mmap=llm.model_params.load_mode==api.LLAMA_LOAD_MODE_MMAP,
                   offload_kqv=bool(llm.context_params.offload_kqv),op_offload=bool(llm.context_params.op_offload),
                   all_layers=llm.model_params.n_gpu_layers==0x7fffffff)
        logs='\n'.join(allocations)
        pairs=re.findall(r'K \((\w+)\):.*?V \((\w+)\):',logs)
        offload='43/43' if code=='L1' else '33/33'
        emit('effective',role=code,shape=shape,pairs=pairs,threads=counts,binding=flags,
             prefix=self.supports_static_prefill,device=self.device)
        assert shape==[size,512,micro] and counts==[threads,batch_threads] and all(flags.values())
        assert 'MTL0' in self.device and len(pairs)==(2 if code=='L1' else 1)
        assert all((x.upper(),y.upper())==('Q8_0','Q8_0') for x,y in pairs)
        assert 'offloaded '+offload in logs and re.search(r'flash_attn\s+= enabled',logs)
        assert logs.count('MTL0 KV buffer size')==len(pairs) and 'MTL0 compute buffer size' in logs
        if code=='L2':
            assert 'MTL0 RS buffer size' in logs
    except BaseException:
        if live:
            self.close()
        note(label+' failed. Preserve ledger.')
        raise
    note(label+' verified. Work and cleanup pending.')


original_load = model._load_with_checkpoints
def reduced_threads(llama,lib,cancelled,**kw):
    assert kw['n_threads']==kw['n_threads_batch']==6
    kw.update(n_threads=threads,n_threads_batch=batch_threads)
    return original_load(llama,lib,cancelled,**kw)


def screen():
    role,ctx='L1',4096
    review=replace(base,gemma_allocation_bytes=base.gemma_allocation_bytes+512*M,
                   cold_load_allowance_bytes=base.cold_load_allowance_bytes+512*M)
    emit('screen_policy',policy=asdict(review))
    path=dict(cfg.model_files())[role]
    _,last=g.preflight(role)
    amount=review.gemma_allocation_bytes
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
                    gemma(store,native,turn)
                check_prompt=prompts['boxes']
                suffix='Box 71 contains two blue pens.'
                emit('teacher',**teacher(native,check_prompt,suffix,lease,api))
                checkpoint('warm_idle')
    finally:
        try:
            if native is not None:
                native.close()
        finally:
            scheduler.shutdown()
            emit('drained',active=scheduler._active is not None,owners=sorted(live))


if case=='GT':
    application=screen
note('IN PROGRESS. Exclusive '+case+'.jsonl. No production change.')
try:
    with ExitStack() as scope:
        scope.enter_context(patch.object(g,'preflight',preflight))
        if case=='GT':
            scope.enter_context(patch.object(model,'_load_with_checkpoints',reduced_threads))
        main()
except BaseException as failure:
    note('STOPPED '+type(failure).__name__+'. Review partial ledger and cleanup.')
    raise
else:
    emit('complete',case=case,constructions=number,denied=denied)
    note(f'Observer ended. {number} constructions, denied={denied}, no holders. Review before selection.')
