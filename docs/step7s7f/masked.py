"""Whole paired scripts. No timings, arm labels or prompt frames on first reading."""
import sys,json,random
from pathlib import Path
D=Path(__file__).resolve().parent
def read(name):
    rows=list(map(json.loads,(D/(name+'.jsonl')).open()))
    assert rows[-1]['event']=='complete'
    groups={}
    for r in rows:
        if r['event']=='case':
            q=r['questions']
            groups[r['name']]=answers=[]
        if r['event']=='turn':
            assert r['outcome']=='completed'
            answers.append((q[r['index']],r['answer'],r['route']))
    return groups
def pairs(panel):
    left,right=(read(arm+'-'+panel) for arm in ['E','archive'])
    assert left.keys()==right.keys()
    rng=random.Random(284372)
    keys=list(left)
    rng.shuffle(keys)
    for k in keys:
        a,b=left[k],right[k]
        assert len(a)==len(b)
        swap=rng.choice([True,False])
        yield k,swap,zip(b,a) if swap else zip(a,b)
if __name__=='__main__':
    for key,swap,zipped in pairs(sys.argv[1]):
        if len(sys.argv)>2:
            print(key,'archive is', 'A' if swap else 'B')
            continue
        print(key)
        for (u,a,x),(v,b,y) in zipped:
            assert u==v
            print(u)
            if a==b and x==y: print('=',a)
            else: print('A',x,a,'\nB',y,b)
