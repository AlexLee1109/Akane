"""Replay matched pairs. Only qualitative review supplies ratings."""
import json,sys,random,statistics as st
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'step7s7da'))
import compare
compare.D=D
dimensions='naturalness character personality spontaneity rhythm social calibration spoken'.split()
groups={'humor':'toast rag snail park trade pun','opinion':'bus spoiler','initiative':'slow pocket topic trade cloud'}
def read(a,b):
    return compare.read(a,b)[0]
def panel(arm):
    rng=random.Random('B2:'+arm)
    rows=[]
    for b in ('fresh','again','pair'):
        if b!='fresh' and not (D/f'{arm}-pair.jsonl').exists():continue
        for x,y in zip(read('base',b),read(arm,b),strict=True):
            assert x['key']==y['key']
            if arm in ('entropy','finish'):
                assert x['frames'][0]['sha']==y['frames'][0]['sha'],x['key']
            pair=[x['answer'],y['answer']]
            swap=rng.randrange(2)
            rows.append((x['key'],swap,pair[::-1] if swap else pair))
    rng.shuffle(rows)
    return rows
def summary(a,b):
    turns,ctx=compare.read(a,b)
    assert all(f['input']+f['reserve']<=4096 for t in turns for f in t['frames'])
    m=compare.stats(turns,ctx)
    m.update(words=sum(len(t['answer'].split()) for t in turns),questions=sum('?' in t['answer'] for t in turns),
             warm=st.median(t['first'] for t in turns[1:]) if len(turns)>1 else None,prep_total_ms=sum(r['prep'] for r in ctx)*1000)
    return {k:round(v,4) if v is not None else None for k,v in m.items()}
def scores(marks):
    result={}
    for split in ('320','947','all'):
        avg={}
        for key,vals in marks.items():
            if split!='all' and not key.endswith(split):continue
            tags=dimensions+[k for k,v in groups.items() if key[:-3] in v.split()]
            for name,val in zip(tags,map(int,vals),strict=True):
                avg.setdefault(name,[]).append(val)
            avg.setdefault('mean',[]).append(st.mean(map(int,vals)))
        result[split]={k:[len(v),round(st.mean(v),3)] for k,v in avg.items()}
    return result
if __name__=='__main__':
    a=sys.argv[1]
    if len(sys.argv)==2:
        for k,swap,p in panel(a):
            print(k,' | '.join(p) if p[0]!=p[1] else '='+p[0])
    else:
        for b in sys.argv[2:]:
            print(a,b,summary(a,b))
            for x,y in zip(read('base',b),read(a,b),strict=True):
                if a=='base' or x['answer']!=y['answer'] or x['route']!=y['route']:
                    print(y['key'],y['index'],y['route'],y['answer'])
