"""Shuffle cases and sides independently. Require saved choices before decoding."""
import json,sys,random
from pathlib import Path
D=Path(__file__).resolve().parent
def load(name):
    rows=list(map(json.loads,(D/(name+'.jsonl')).open()))
    assert rows[-1]['event']=='complete'
    return rows
def read(name):
    groups={}
    for r in load(name):
        if r['event']=='case':
            q=r.get('questions',[])
            groups[r['name']]=answers=[]
        if r['event']=='input': q.append(r['user'])
        if r['event']=='turn':
            answers.append((q[r['index']],r['answer'],r['route'],r['outcome']))
    return groups
def pairs(arm,panel):
    left,right=(read(x+'-'+panel) for x in ['F',arm])
    assert left.keys()==right.keys()
    rng=random.Random(arm+'/'+panel+'7421')
    keys=list(left)
    rng.shuffle(keys)
    for k in keys:
        a,b=left[k],right[k]
        swap=rng.choice([True,False])
        yield k,swap,(b,a) if swap else (a,b)
def scores(arm,panel):
    choices={k:m for k,m,*_ in [line.split() for line in (D/(arm+'-'+panel+'.marks')).read_text().splitlines()]}
    results={}
    for key,swap,pair in pairs(arm,panel):
        vote=choices.pop(key)
        assert vote in ['A','B','=']
        results[key]='tie' if vote=='=' else arm if (vote=='A')==swap else 'F'
    assert not choices
    return results
if __name__=='__main__':
    arm,panel=sys.argv[1:3]
    if len(sys.argv)>3:
        from collections import Counter
        s=scores(arm,panel)
        print(s,Counter(s.values()))
    else:
        from itertools import zip_longest
        for key,_,pair in pairs(arm,panel):
            print(key)
            for x,y in zip_longest(*pair,fillvalue=('','','','')):
                print(x[0], '' if x[0]==y[0] else ' / '+y[0])
                if x==y: print('=',x[1])
                else:
                    for side,(_,a,r,o) in zip('AB',(x,y)):
                        print(side,r,a if o=='completed' else o)
