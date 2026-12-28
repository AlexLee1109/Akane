"""Use E driver and CA's live turns, including dispatch pause, cancellation and authority checks."""
from pathlib import Path
import sys
f=Path(__file__).resolve().parent
e=f.parent/'step7s7e'
sys.path.insert(0,str(e))
name,log=sys.argv[1:]
arm,_,batch=name.partition('-')
assert arm in ('E','archive','subject','layout','narrow','scope','combined','final')
if batch.startswith('qclock_'):
    import workers
    workers.tasks['clock']=('Two equally credible clocks read 08:20 and 08:32 at one instant. No accuracy bounds. Can we tell whether the time was after 08:25? Is the midpoint necessarily correct? Explain.',
        'unknown which side of 08:25, no guarantee of midpoint 08:26, no accuracy bounds')
sys.argv=[str(e/'native.py'),'production',batch,log]
src=(e/'native.py').read_text().replace("assert path in (","assert path in ('app/ai/memory/findings.py',").replace("case_file = D/","case_file = f/")
src=src.replace("'live','live2','live3'","'live','live2','live3','neighbors'")
src=src.replace("arm=arm, batch=batch","arm=trial, batch=batch")
src=src.replace('        import replay','        import layout as replay')
src=src.replace("    integration.main()",'''    if trial=="archive":
        import experiment
        with patch.object(experiment.context,"_dialogue",experiment.archived):
            integration.main()
    else:
        integration.main()''')
src=src.replace("    ca.run.emit('sampler', seed=binding._seed,","""    if not batch.startswith('replay') and batch not in ('controlled','failure','speech','protected'):
        assert binding._seed==target_seed
    ca.run.emit('sampler', seed=binding._seed, settings={k:v for k,v in kwargs.items() if isinstance(v,(int,float,bool))},""")
src=src.replace("        if batch=='past':", """        if batch=='after':
            import after
            fixture=after.fixtures()[case_index%len(after.fixtures())]
            assert key==fixture[0]+str(seeds[0]) and questions==[fixture[3]]
            after.setup(app._store,app._session(key+str(seeds[0])),fixture)
        if batch=='collision':
            import tasks
            name,old,new,want,route=tasks.cases()[case_index%len(tasks.cases())]
            assert key==name+str(seeds[0]) and questions==[new]
            tasks.setup(app._store,old)
            ca.run.emit('expected',analysis=want,route=route)
        if batch=='past':""")
src=src.replace('def exercise(app, **kw):','def exercise(app, **kw):\n    global target_seed')
src=src.replace('            session = key+str(seed)','            target_seed = seed\n            session = key+str(seed)')
exec(compile(src,str(e/'native.py'),'exec'),dict(__file__=str(e/'native.py'),f=f,trial=arm))
