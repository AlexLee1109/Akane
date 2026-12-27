"""Monotonic only. Count draws strictly between first and last native draws, never kernels."""
from audit import load
import sys,statistics
for case in sys.argv[1:]:
    rows=load(case,False)
    print(case,rows[-1]['event'],rows[-1]['t'])
    wall=[r for r in rows if 'wall' in r]
    print('extra wall time',[(r['t'],round(d,3)) for l,r in zip(wall,wall[1:]) if abs(d:=r['wall']-l['wall']-r['t']+l['t'])>.5])
    qs=[r for r in rows if r['event']=='end' and r['q']]
    begun={}
    groups={}
    for i,r in enumerate(rows):
        e=r['event']
        if e=='start':
            begun[r['q']]=r
        if e=='loaded':
            print('load',r['role'],r['t'],r['device'],r['context'])
        if e=='closed': print('close',r['role'],r['t'])
        if e=='result':
            m=r['terminal']
            print(r['key'],m['status'],m['failure'],m['lease'],m['residency'],m['load_seconds'],m['execution_seconds'])
        if e=='speech':print(e,r['word_events'],round(1000*r['lag'],2))
        if e=='reply' and not r['task']:
            m=next(k for k in rows[i::-1] if k['event']=='end' and not k['q'])
            span=m['times']
            if not span:continue
            count=sum(span[0]<x<span[-1] for q in qs for x in q['times'])
            if count:
                worker=next(s for s in rows[i::-1] if s['event']=='start' and s['q'])
                assert worker['context']!=begun[False]['context'] and worker['owner']!=begun[False]['owner']
                print('overlap',count,len(span),*[round(x,3) for x in (r['first'],r['seconds'],m['tps'])])
            if r['key'] in ('early','late'):
                print(r['key'],r['user'],r['answer'],*[round(x,3) for x in (r['first'],r['seconds'],m['tps'])])
            groups.setdefault('concurrent' if count else 'other',[]).append([r['first'],r['seconds'],m['tps'],m['metrics']['reused_prompt_tokens']])
    for k,v in groups.items(): print(k,len(v),'medians first, complete, decode, reuse',*[round(statistics.median(col),3) for col in zip(*v)])
