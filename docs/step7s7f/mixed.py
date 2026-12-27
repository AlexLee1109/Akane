"""One live companion. Unmodified policies, synthetic data and public output only."""
from dataclasses import asdict
from pathlib import Path
from time import perf_counter as now, sleep, time
import asyncio, ctypes, json, os, sys, threading
from unittest.mock import patch
from uuid import uuid4, UUID
D=Path(__file__).resolve().parent
for stage in ('step7s7dc','step7s7ca','step7s7c','step7s7e'):
    sys.path.insert(0,str(D.parent/stage))
import run, local_integration, workers
workers.tasks['ferry']=('For 23 people, compare individual ferry tickets at $8 each with a charter for $141 plus $1 per person and one $12 port fee. Which fits a $180 budget and how much does it save?', '184 vs 176, charter saves 8')
assert __debug__ and Path.cwd().name=='live' and Path('models').is_symlink()
assert Path.cwd().parent.parent==Path('/private/tmp')
root=Path.cwd()/'synthetic'
assert not root.exists()
concurrent=not sys.argv[1].startswith('P')
os.environ.update(AKANE_NEXT_DATA_DIR=str(root),AKANE_NEXT_L2_CONCURRENT=str(concurrent).lower())
from app import session
from app.ai.inference import resources as r
from app.ai.inference.model import NativeModel,GenerationMetrics
from app.ai.inference.cancellation import TurnCancellationOwner
from app.ai.memory.findings import recover_findings
from llama_cpp import Llama
from hashlib import sha256
# Same task_info fields as the 8H observer.
src=(D.parent/'step7s8h/native.py').read_text()
exec(src[src.index('lib = ctypes'):src.index('check = r.NativeMemoryPolicy')])
start=now()
seed=3023
lock=threading.Lock()
out=open(sys.argv[2],'x')
def emit(event,**row):
    with lock:
        print(json.dumps(dict(event=event,t=round(now()-start,5),**row),default=str,ensure_ascii=False),file=out,flush=True)
run.emit=emit
profile=session._PROFILE_ID
stream,create,close=NativeModel._stream,NativeModel.__init__,NativeModel.close
sampler,check,record=Llama._init_sampler,r.NativeMemoryPolicy.check,GenerationMetrics.__setattr__
local=threading.local()
def checked(self,reading,baseline,**kw):
    ok=False
    try:
        check(self,reading,baseline,**kw)
        ok=True
    finally:
        emit('guard',ok=ok,vm=asdict(reading),policy=self.qwen_entry_bytes,opts=kw,**memory())
def opened(self,path,**kw):
    emit('loading',file=Path(path).name)
    create(self,path,**kw)
    emit('loaded',role=self.architecture,context=self.context_size,device=self.device,
         layers=self._llm.model_params.n_gpu_layers,**memory())
    assert self.device.startswith('MTL0') and self._llm.model_params.n_gpu_layers>0
def closed(self):
    close(self)
    emit('closed',role=self.architecture,**memory())
def make(self,*args,**kw):
    assert self._seed==seed
    emit('sampler',seed=self._seed,grammar=kw.get('grammar') is not None,
         **{k:v for k,v in kw.items() if isinstance(v,(int,float,bool))})
    return sampler(self,*args,**kw)
def draw(self,name,value):
    record(self,name,value)
    if name=='last_checkpoint_monotonic' and value and hasattr(local,'times'):
        local.times.append(round(value-start,5))
def observed(self,prompt,**kw):
    self.seed=seed
    q=self.architecture=='qwen35'
    if q:
        assert json.loads(prompt.messages[-1].content)['task']==current
    local.times=[]
    emit('start',q=q,owner=threading.get_ident(),context=id(self._llm._ctx),positions=len(prompt.tokens),
         reserve=prompt.max_tokens,reasoning=prompt.reasoning_tokens,sha=run.digest(prompt.text),
         evidence=[m.content for m in prompt.messages if m.role=='recall'] if not q else [])
    try:
        yield from stream(self,prompt,**kw)
    finally:
        m=self.last_metrics
        emit('end',q=q,times=local.times,tps=m.decode_tokens_per_second,metrics=asdict(m))
        del local.times
def tick():
    vm=r.mac_memory()
    emit('monitor',vm=asdict(vm),wall=time(),l2=app._l2.model.snapshot(),**memory())
    r.UNIFIED_NATIVE_MEMORY.check(vm,baseline)
def until(seconds):
    while now()-origin<seconds:
        tick()
        sleep(min(10,max(0,seconds+origin-now())))
    tick()
def say(key,text,work=False):
    tick()
    parts=[]; ts=[]
    def piece(v):
        if v:
            ts.append(now())
            parts.append(v)
    with sched.pause_background(cancellation=TurnCancellationOwner().begin(uuid4())) if work else __import__('contextlib').nullcontext():
        before=now()
        active=app.reserve(key,str(uuid4()),include_messages=False,text=text)
        result=app.run_turn(active,text,skip_memory=False,on_delta=piece)
        emit('reply',key=key,user=text,answer=result['reply'],first=ts[0]-before if ts else None,seconds=now()-before,
             outcome=result['outcome'],task='task' in result)
        assert result['reply']==''.join(parts) and result['outcome']=='completed'
        if 'task' in result:
            job=UUID(result['task']['task_id'])
            run.verify_job(app,key,active,job,text)
            emit('authorized',key=key)
            if not work:
                app.task(key,job,cancel=True)
                raise AssertionError('unexpected work')
            return job
        return None if work else active.turn_id
def save(text,prior=None):
    token=say('source',text)
    rows=app.edit_memory(prior,proposal=dict(session_id='source',source_turn_id=str(token),text=text,confirmed=True))
    emit('approval',current=[row['text'] for row in rows])
    return next(row['id'] for row in rows if row['text']==text)
def job_run(key,question,chat=(),cancel=False):
    global current
    current='Please analyze this in the background. '+question
    job=say(key,current,True)
    if not job:
        emit('miss',key=key)
        return
    deadline=now()+185
    while (chat or cancel) and now()<deadline and sched.get_result(profile,job) is None:
        _,m=app._l2.model.generation_metrics()
        if m and (m.reasoning_tokens or 0)>=30 and m.generator_exit_monotonic is None:
            if cancel:
                emit('cancel',key=key,count=m.sampled_tokens)
                app.task(key,job,cancel=True)
            elif app._residency.decision[0]=='simultaneous' and app.foreground_ready:
                for text in chat:
                    if m.generator_exit_monotonic is not None or not app.foreground_ready:
                        break
                    emit('pending',key=key,status=app.task(key,job)['status'],n=m.sampled_tokens)
                    say(key,text)
            break
        sleep(.05)
    result=sched.wait_result(profile,job,timeout=max(1,deadline-now()))
    state=app.runtime_status()['l2']
    emit('result',key=key,status=result.status.value,terminal=result.terminal,
         lease=state['last_lease_mode'],reason=state['concurrency_reason'])
    if result.status.value!='COMPLETED':
        say(key,'Is there a finished result? No retry, please.')
        return
    finding,=result.payload.findings
    assert finding.sources[0].owner=='l2'
    emit('finding',key=key,answer=finding.text)
    with app._lock:
        app._lock.wait_for(lambda: app.task(key,job)['status']=='consumed' or app.task(key,job).get('delivery_error'),timeout=55)
    messages=app.messages(key)
    state=app.task(key,job)['status']
    emit('delivery',key=key,status=state,count=len(messages),answer=messages[-1]['content'])
    assert state=='consumed' and len(messages)%2==1
    say(key,'Back to the task. What was the bottom line again? No new work.')
def conversation(key,*texts):
    for text in texts:
        say(key,text)
def exercise():
    global origin,sched,baseline
    origin=now()
    baseline=r.mac_memory()
    sched=app._l2.scheduler
    assert sched is not app._l1.scheduler
    old=save('My workshop apron has a red pocket.')
    conversation('early','What color is my workshop apron pocket?', 'Whose apron is that?', 'Quick one. What is 15% of 80?')
    job_run('boat',workers.tasks['ferry'][0],('While you work, my cactus has a new job as a bouncer.','I call him Spike. Give him a catchphrase.', 'Is the ferry comparison still running? No retry.', 'What job did I give Spike?'))
    job_run('room','A room opens at 14:10. Setup is 15 minutes, then two 22 minute talks with a 6 minute break between, then 10 minutes cleanup. Can we finish by 15:20? Give earliest finish and slack or overrun.')
    until(260)
    job_run('cancel',workers.tasks['boxes'][0],cancel=True)
    save('My workshop apron now has a green pocket.',old)
    conversation('later','What color is my workshop apron pocket now?','Did you say that about your own clothes or mine?')
    until(390)
    job_run('python',workers.tasks['code'][0],('Side note, I started drawing in pencil again.', 'No advice, just glad I did it.'))
    until(540)
    conversation('film','I named our silent movie Buttered Toast. Name its lead, a mole.', 'My opening shot is a spoon on trial.', 'What does len("hello") return in Python?', 'Back to the movie. Who is on trial?')
    until(665)
    job_run('poll','In one class of 40, 27 play tennis and 19 swim. How many do both? Give tight bounds and prove both are achievable.',('New subject. Would you rather draw a train or a jellyfish?', 'I vote train. Sell me on your choice.'))
    until(820)
    conversation('review','Who came up with the silent movie Buttered Toast, the mole name and the opening shot?', 'Did we decide on a soundtrack?')
    until(940)
    job_run('logs','Two equally credible clocks read 08:20 and 08:32 at one instant. No accuracy bounds. Can we tell if it was after 08:25? Is their midpoint necessarily correct?')
    until(1100)
    conversation('quiet','I thought I was fine about moving out. Now the keys are off my ring and it hit me.', 'No fixing. Stay a second.', 'Thanks. I’m going to bed.')
    until(1220)
    job_run('rows',workers.tasks['alias'][0])
    until(1360)
    asyncio.run(local_integration.speech(app))
    until(1490)
    job_run('deal','Option A costs $34 and arrives Friday. Option B costs $45 and arrives Tuesday of the same week. With no priorities supplied can you pick a unique winner? Explain the tradeoff.',('Our cactus bouncer gets weekends off. Name a ridiculous hobby for him.', 'Keep it between us.'))
    until(1660)
    conversation('late','What color is my workshop apron pocket?', 'Whose apron is that?', 'Quick one. What is 15% of 80?')
    until(1800)
    say('late','Good night, Akane.')
    emit('duration',elapsed=now()-origin)
emit('plan',seed=seed,wall=time(),driver=run.digest(Path(__file__).read_text()))
try:
    with (patch.object(NativeModel,'_stream',observed),patch.object(NativeModel,'__init__',opened),
          patch.object(NativeModel,'close',closed),patch.object(GenerationMetrics,'__setattr__',draw),
          patch.object(Llama,'_init_sampler',make),patch.object(r.NativeMemoryPolicy,'check',checked),
          run.opened(root,concurrent) as app):
        exercise()
        sessions={s.conversation_id:[m.text for m in app._store.open_session(s.conversation_id,with_entries=True)[1]] for s in app._store.list_sessions()}
    with session.JSONContinuityStore(root,profile) as store:
        for ident,transcript in sessions.items():
            target,rows=store.open_session(ident,with_entries=True)
            assert transcript==[e.text for e in rows] and not recover_findings(store,target,uuid4())
            emit('reopen',entries=len(rows),pending=0)
    emit('complete',wall=time(),**memory())
except BaseException as exc:
    emit('abort',error=type(exc).__name__)
    raise
