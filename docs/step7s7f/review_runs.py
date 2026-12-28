"""Replay and integration audits, without inspecting private reasoning."""
from audit import load
from statistics import median
import sys
def samples(name):
    for row in load(name):
        event=row['event']
        if event=='replay':label=row['source'];seed=row['seed']
        if event=='frame':frame=row
        if event=='sampler': assert row['seed']==seed
        if event=='terminal':assert row['status']=='COMPLETED'; finished=row['t']
        if event=='delivery':
            assert row['status']=='consumed'
            delivery=row['answer']
            cost=row['t']-finished
            origin=frame
        if event=='reply' and not row['task']:
            yield label,seed,origin,delivery,row['answer'],cost
def review(a,b):
    print(a,b)
    left=list(samples(a))
    right=list(samples(b))
    for (key,seed,f,d,follow,cost),(k,s,g,e,l,t) in zip(left,right,strict=True):
        assert (key,seed)==(k,s)
        print(key,seed,'input',f['positions'],g['positions'],'same frame',f['sha']==g['sha'],'same delivery',d==e,'same follow',l==follow)
        if f['sha']==g['sha']:assert d==e and follow==l
    for arm in left,right:print('median delivery',round(median(r[-1] for r in arm),3))
if __name__=='__main__':
    for args in sys.argv[1:]: review(*args.split(','))
