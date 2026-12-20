"""X1 only. Private paired qualification against unchanged production sources."""
from pathlib import Path

source = Path(__file__).with_name('journey.py').read_text().split("    if self.architecture=='qwen35' and self.last_metrics")[0]
source = source.replace("('Q1',)", "('X1',)")
extra = """
observer = observer.replace("AKANE_NEXT_L2_CONCURRENT='false'", "AKANE_NEXT_L2_CONCURRENT='true'")
observer = observer.replace("not cfg.next_l2_concurrent", "cfg.next_l2_concurrent")
assert observer.count("    assert not live\\n    emit('construct'") == 1
observer = observer.replace("    assert not live\\n    emit('construct'",
    "    assert live == ({'gemma4'} if path == paths['L2'] else set())\\n    if live: loading_q.set()\\n    emit('construct'")
"""
pos = source.index("exec(compile(observer")
exec(compile(source[:pos]+extra+source[pos:],"paired-observer","exec"))

observed = observe
from app.ai.memory import findings as archive
from scripts.native_step7s5g6 import CANCEL

loading_q, progress = threading.Event(), threading.Event()
old_fence, old_step = Native.synchronize, Native._worker_checkpoint
old_request = resources.DeviceTurns.request
old_resident = resources.check_resident_holder
pair = ('on','last','auto','last')
solo_digests = []
label = ''
positions = []
grants = []
profile = session._PROFILE_ID


def resident(path):
    old_resident(path)
    emit('resident_pid',file=path.name,exclusive=True)


def state(self):
    llm = self._llm
    return dict(context=id(llm._ctx),position=llm.n_tokens,sampler=id(llm._sampler),
                thread=threading.get_ident(),generation=id(self.last_metrics),
                accepted=getattr(self.last_metrics,'reasoning_tokens',None))


def fence(self):
    start_sync = now()
    old_fence(self)
    emit('fence',arch=self.architecture,label=label,seconds=now()-start_sync,**state(self))


def request(self, active):
    if active:
        emit('demand',label=label,live=sorted(live),loading=loading)
    else:
        emit('turn_finished',label=label)
    old_request(self,active)


def step(self, token):
    if self.turns is None:
        return old_step(self,token)
    assert self.turns._owner==threading.get_ident()
    before = state(self)
    if before['accepted']==48 and not progress.is_set():
        emit('private_progress',job=str(token.turn_id),live=sorted(live),**before)
        progress.set()
    # The outer lease cannot release during this call except through the worker checkpoint.
    n = len(grants)
    old_step(self,token)
    if n != len(grants):
        assert before==state(self)
        positions.append(before)
        emit('resumed',job=str(token.turn_id),live=sorted(live),**before)


original_lease = resources.DeviceTurns.lease


@contextmanager
def observe_lease(self, token=None, synchronize=None, *, foreground=False):
    with original_lease(self,token,synchronize,foreground=foreground):
        assert self._owner==threading.get_ident()
        if foreground:
            grants.append(label)
        emit('permission',foreground=foreground,cleanup=token is None,label=label,thread=threading.get_ident())
        yield


def observe(self,prompt,**kw):
    if self.architecture=='gemma4' and label in ('solo','during'):
        solo_digests.append((sha256(prompt.text.encode()).hexdigest(),len(prompt.tokens)))
    yield from observed(self,prompt,**kw)


def wait_for(event, job, timeout):
    end = now()+timeout
    while not event.wait(.05):
        assert not denied and now()<end and scheduler.get_result(profile,job) is None
    assert not denied


def healthy(first, *, incremental=False):
    assert not denied
    base.check(resources.mac_memory(),first,entry=incremental,
               allocation_bytes=base.qwen_allocation_bytes if incremental else 0)


def say(key,text,name):
    global label
    label = name
    assert not denied
    pieces, piece_time = [], []
    t = now()
    emit('request',case=name,chars=len(text),p=process())

    def piece(text):
        if not pieces:
            piece_time.append(now()-t)
            emit('public_piece',case=name,elapsed=now()-t,p=process())
        pieces.append(text)

    active = app.reserve(key,str(uuid4()),include_messages=True,text=text)
    result = app.run_turn(active,text,skip_memory=False,on_delta=piece)
    elapsed = now()-t
    emit('reply',case=name,outcome=result['outcome'],public=result['reply'],seconds=elapsed,ttft=piece_time[0] if piece_time else None,
         revision=result.get('revision'),delegated='task' in result)
    assert result['outcome']=='completed' and pieces and result['reply']==''.join(pieces)
    assert app.messages(key)[-1]['content']==result['reply']
    if name not in ('B','cancel'):
        assert not result.get('task')
        return
    job = UUID(result['task']['task_id'])
    request = scheduler.get_job(profile,job).request
    assert active.turn_id==job==request.request_id==request.turn_id==request.source_turn_id
    assert request.task==request.source_context[0].text==text
    assert request.source_context[0].sources[0].source_id==f'{job}:user'
    assert request.snapshot.profile_id==profile
    assert request.conversation_id==app._session_uuid(key)
    assert request.session_created_at==app._store.get_session(request.conversation_id).created_at
    messages = app.messages(key)
    assert len(messages)==2 and all(m['id']==str(job) for m in messages)
    emit('authorized',task=str(job),digest=request.detached.source_sha256,session=key)
    emit('ack_persisted',count=len(messages),linked=True)
    return job


def journey():
    global label, scheduler
    app.start()
    scheduler = app._l2.scheduler
    status = app.runtime_status()
    assert status['l2']['cooperative'] and not status['l2']['loaded']
    emit('candidate',l1=status['l1'],l2=status['l2'])
    checkpoint('g_start')
    say('prepare',CHAT[3],'prime')
    say('control',AFTER,'solo')
    resident(paths['L1'])
    with scheduler.pause_background(cancellation=g.token()):
        job = say('popup',B,'B')
        checkpoint('before_increment')
        healthy(first,incremental=True)
        time.sleep(1.5)
        healthy(first,incremental=True)
        holders(paths['L2'])
    wait_for(loading_q,job,22)
    say('loading',CHAT[3],'cold')
    healthy(first)
    wait_for(progress,job,24)
    assert live=={'gemma4','qwen35'}
    resident(paths['L1'])
    resident(paths['L2'])
    say('conversation',AFTER,'during')
    checkpoint('post_demand')
    healthy(first)
    assert len(solo_digests)==2
    emit('matched',inputs=solo_digests,equal=solo_digests[0]==solo_digests[1])
    label = 'delivery'
    result = scheduler.wait_result(profile,job,timeout=130)
    assert result
    finding = result.payload.findings[0] if result.payload and result.payload.findings else None
    emit('result',status=result.status.value,finding=finding.text if finding else None,
         cause=str(result.cancellation_cause),task=str(job),positions=positions)
    assert result.status.value=='COMPLETED' and finding and any((s['accepted'] or 0)>=48 for s in positions)
    with app._lock:
        assert app._lock.wait_for(lambda: app.task('popup',job)['status']=='consumed'
                                or app.task('popup',job).get('delivery_error'),timeout=60)
    status = app.task('popup',job)
    delivered = app.messages('popup')[-1]['content']
    emit('delivery',state=status['status'],public=delivered,by=str(scheduler.get_job(profile,job).delivered_turn_id))
    assert status['status']=='consumed' and len(app.messages('popup'))==3
    checkpoint('post_worker')
    healthy(first)
    assert app.runtime_status()['l2']['last_lease_mode']=='cooperative'
    present('paired')
    progress.clear()
    with scheduler.pause_background(cancellation=g.token()):
        warm = say('second',CANCEL,'cancel')
        healthy(first)
    wait_for(progress,warm,24)
    assert app.runtime_status()['l2']['warm_start_count']==1 and live=={'gemma4','qwen35'}
    t = now()
    app.task('second',warm,cancel=True)
    result = scheduler.wait_result(profile,warm,timeout=12)
    emit('cancelled',seconds=now()-t,status=result.status.value,task=str(warm),cause=str(result.cancellation_cause))
    assert result.status.value=='CANCELLED'
    checkpoint('warm_idle')
    healthy(first)
    end = now()+cfg.next_l2_idle_unload_seconds+6
    while app.runtime_status()['l2']['loaded']:
        assert now()<end and not denied
        time.sleep(.1)
    assert app.runtime_status()['l2']['last_unload_reason']=='idle'
    holders(paths['L2'])
    checkpoint('evicted')
    healthy(first)
    say('recovered',AFTER,'recovery')
    return job,delivered,{k:[(x['role'],x['content']) for x in app.messages(k)] for k in
                           ('prepare','control','popup','loading','conversation','second','recovered')}


def application():
    global app, first
    present('before')
    first = resources.mac_memory()
    emit('first_check',memory=asdict(first))
    base.check(first,first,entry=True,minimum_vm_bytes=12000*M)
    policy,last = g.preflight('L1')
    base.check(last,first,entry=True,minimum_vm_bytes=12000*M)
    assert policy==base and not session._QUALIFIED_PAIRS
    app = session.Application()
    assert app.root.resolve()==root/'memory'
    try:
        checkpoint('admission')
        with patch.object(session,'_QUALIFIED_PAIRS',frozenset({pair})):
            job,delivered,saved = journey()
    finally:
        background = app._l2.scheduler if app._l2 else None
        app.close()
        emit('drained',owners=sorted(live),active=bool(background and background._active),
             pending=len(background._background) if background else None,
             worker_alive=bool(background and background._thread and background._thread.is_alive()))
    with Store(root/'memory',profile) as store:
        for key,rows in saved.items():
            current,entries = store.open_session(session.Application._session_uuid(key),with_entries=True)
            assert rows==[(e.role,e.text) for e in entries]
            if key=='popup':
                assert not g.f.recover_findings(store,current,uuid4())
                with store._locked():
                    data = store._load(current.conversation_id)[0]['continuations']
                    receipts = archive._receipts(store,current)['findings']
                assert list(receipts)==list(data)==[str(job)]
                assert data[str(job)]['reply']['content']==delivered
        emit('reopened',equal=True,delivered=True,messages={k:len(v) for k,v in saved.items()})


with (patch.object(LlamaBatch,'set_batch',check_batch),
      patch.object(Native,'synchronize',fence), patch.object(Native,'_worker_checkpoint',step),
      patch.object(resources,'check_resident_holder',resident),
      patch.object(resources.DeviceTurns,'request',request), patch.object(resources.DeviceTurns,'lease',observe_lease)):
    main()
assert not denied and not live
emit('complete',case=case)
