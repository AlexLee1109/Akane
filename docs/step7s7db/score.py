"""Rebuild aggregate results from native ledgers and explicit manual ratings."""
import json
from review import D, compare, rate, runtime, st

arms=['base','compact']
baseline,voice=rate('voice')
repeat,presence=rate('presence')
assert baseline==repeat
result={'production':'07270e5','app':'421bb23636b4c0705846721b4405ff8532f25575',
        'ordinary':dict(base=baseline,compact=baseline,voice=voice,presence=presence),
        'runtime':{},'unchanged':{},'recall':{},'memory':{}}
for file in sorted(D.glob('*-*.jsonl')):
    arm,batch=file.stem.split('-')
    t,c=compare.read(arm,batch)
    if t:
        result['runtime'][file.stem]=runtime(arm,batch)
    mem=[r['memory'] for r in map(json.loads,file.open()) if 'memory' in r]
    result['memory'][file.stem]=dict(pressure=max(m['pressure'] for m in mem),
            swap_before=mem[0]['swap_mib'],swap_after=mem[-1]['swap_mib'],
            pageout_delta=mem[-1]['pageout_mib']-mem[0]['pageout_mib'])
for b in ['single','live','pressure','lineage']:
    a,z=[compare.read(arm,b)[0] for arm in arms]
    assert all(all(i[k]==j[k] for k in ('key','index','answer','route','frames'))
               for i,j in zip(a,z,strict=True))
    result['unchanged'][b]=len(a)
for b,marks in [('memory',['00010000','11111111']),('held',['0000001000','0110111111'])]:
    # Held order soda x2, pen x2, duo x2, team x2, bow x2.
    for arm,values in zip(arms,marks,strict=True):
        turns,contexts=compare.read(arm,b)
        pairs=[(t,c) for t,c in zip(turns,contexts,strict=True) if c['recall']]
        result['recall'][arm+'-'+b]={t['key']:int(v) for (t,c),v in zip(pairs,values,strict=True)}
    a,z=[compare.read(arm,b)[1] for arm in arms]
    for i,j in zip(a,z,strict=True):
        assert [json.loads(q)['quotes'] for q in i['recall']]==[json.loads(q)['quotes'] for q in j['recall']]
        assert i['cost']-j['cost']==12*len(i['recall'])
for arm in arms:
    result['ordinary'][arm]=dict(baseline,
        technical=[4,st.mean([8,10,9,9])],
        honesty=[8,st.mean([9,9,9,7,10,0,0,9])],
        understanding=[18,round(10*sum(sum(result['recall'][arm+'-'+b].values()) for b in ['memory','held'])/18,3)],
        continuity=[9,round(10*6/9,3)])
for b in ['split320','split947']:
    old,new=[compare.read(arm,b)[0] for arm in arms]
    assert len(old)==5
    for a,z in zip(old,new,strict=True):
        assert a['frames'][0]['neutral']==z['frames'][0]['neutral']
        assert a['frames'][0]['input']-z['frames'][0]['input']==12
    result['recall']['base-'+b]=[0,0,0,1,0]
    result['recall']['compact-'+b]=[0,1,1,1,1]
assert [t['answer'] for t in compare.read('compact','recheck')[0]] == [
    t['answer'] for t in compare.read('base','live')[0]]
result['status']='PASS WITH LIMITATIONS'
print(json.dumps(result,indent=2))
