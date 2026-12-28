"""Live synthetic chat through the E observer. Operator types the next message."""
from pathlib import Path
import sys
f=Path(__file__).resolve().parent
e=f.parent/'step7s7e'
sys.path.insert(0,str(e))
label,log=sys.argv[1:]
sys.argv=[str(e/'native.py'),'production','interactive',log]
src=(e/'native.py').read_text().replace("assert path in (","assert path in ('app/ai/memory/findings.py',")
left=src.index('    def append(key')
right=src.index('fit.exercise = exercise',left)
src=src[:left]+'''    global target
    assert app.root.resolve().is_relative_to(Path.cwd()) and Path.cwd().parent.parent==Path('/private/tmp')
    for k,target in enumerate((9079,9377,9719)):
        if k: assert app.forget_all_memory()['memory_reset']
        key='play'+str(target)
        ca.run.emit('case',name=key,seed=target)
        model=app._l1.model
        print('Ready',key,flush=True)
        for i in range(30):
            from app.ai.inference.cancellation import TurnCancellationOwner
            with app._l2.scheduler.pause_background(cancellation=TurnCancellationOwner().begin(uuid4())):
                text=input().strip()
            if text=='/next':
                assert i>=15
                break
            assert text
            ca.run.emit('input',key=key,index=i,user=text)
            _,status=ca.turn(app,key,key,target,i,text,None)
            info=app._host.interaction.last_automatic_info
            ca.run.emit('context',key=key,index=i,tps=model.last_metrics.decode_tokens_per_second,
                        retained=len(info.retained_turn_ids),cost=info.memory_tokens,error=info.error)
            print(i+1,app.messages(key)[-1]['content'],flush=True)
            assert status=='completed'
        transcript=[m['content'] for m in app.messages(key)]
        assert len(transcript)>=30
        from app import session
        from app.ai.memory.findings import recover_findings
        with session.JSONContinuityStore(app.root,session._PROFILE_ID) as store:
            s,entries=store.open_session(app._session_uuid(key),with_entries=True)
            assert transcript==[entry.text for entry in entries]
            assert not recover_findings(store,s,uuid4())
            ca.run.emit('reopen',key=key,entries=len(entries),pending=0)


'''+src[right:]
src=src.replace("    ca.run.emit('sampler', seed=binding._seed,", """    assert binding._seed==target
    ca.run.emit('sampler', seed=binding._seed, settings={k:v for k,v in kwargs.items() if isinstance(v,(float,bool,int))},""")
exec(compile(src,str(e/'native.py'),'exec'),dict(__file__=str(e/'native.py')))
