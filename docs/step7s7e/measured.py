"""Matched Qwen comparisons, separated from manual grading and controlled replays."""
from statistics import median
from read import events,D
from audit import audit,check_replay
from worker_keys import worker,labels,new,repeat
def compare(keys):
    groups={}
    for arm in ['base','combined']:
        group=[]
        for k in keys:
            name=worker(arm,k)
            r=audit(name)
            assert r['seed']==int(k.split('_')[1])
            ref=next(x for x in events(worker('base',k)) if x['event']=='work')
            work=next(x for x in events(name) if x['event']=='work')
            assert ref['data']==work['data'] and ref['seed']==work['seed']
            assert r['status']=='COMPLETED'
            b=r['budget']
            print(name,r['input'],b['boundary'],b['private'],b['final'],*[round(r[f],2) for f in ['execution','total','load']])
            group.append(r)
        groups[arm]={'n':len(group),'private':sum(r['budget']['private'] for r in group),
                       'final':sum(r['budget']['final'] for r in group),
                       'input':sum(r['input'] for r in group),
                       'sampled':sum(r['budget']['boundary']=='sampled' for r in group),
                       **{f:round(median(r[f] for r in group),3) for f in ('execution','total','load')}}
    print(groups)
    return groups
if __name__=='__main__':
    for family in [labels,repeat,new]:
        if all((D/(worker(a,k)+'.jsonl')).exists() and events(worker(a,k))[-1]['event']=='complete'
               for k in family for a in ('base','combined')):
            compare(family)
    for arm in ['format','layout','fidelity']:
        print(arm,len(check_replay(arm+'-replaybase')),'exact findings consumed')
