"""Masked pairs and matched summaries. Run from this folder or by path."""
import json, math, random, statistics as st, sys
from pathlib import Path

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'step7s7da'))
import compare
compare.D=D
names='naturalness character personality spontaneity humor rhythm social opinion initiative calibration understanding continuity technical honesty spoken'.split()
core=[0,1,2,3,5,6,9,14]
extras={'duck':[4,8],'rain':[7],'light':[8],'jab':[4,8],'cake':[4],'view':[7],'story':[8]}

def mask(arm):
    rng=random.Random(730731 if arm == 'voice' else 13197)
    groups=[]
    for a in ['base',arm]:
        t,_=compare.read(a,'single')
        groups.append({x['key']:x['answer'] for x in t[:21]})
    keys=list(groups[0])
    rng.shuffle(keys)
    for k in keys:
        order=[0,1]
        rng.shuffle(order)
        yield k,order,[g[k] for g in [groups[i] for i in order]]

def rate(arm):
    marks=(D/f'{arm}.txt').read_text().splitlines()
    out=[]
    for k in range(2):
        dims={d:[] for d in names}
        primary=[]
        repeat=[]
        for line,(key,order,_) in zip(marks,mask(arm),strict=True):
            label,*values=line.split()
            assert label==key
            v=list(map(int,values[order.index(k)]))
            for i,x in zip(core+extras.get(key[:-3],[]),v,strict=True):
                dims[names[i]].append(x)
            (primary if key.endswith('320') else repeat).append(st.mean(v))
        out.append({a:[len(b),round(st.mean(b),3)] for a,b in dict(dims,primary=primary,repeat=repeat).items() if b})
    return out

def runtime(arm,batch):
    turns,ctx=compare.read(arm,batch)
    assert len(turns)==len(ctx)
    assert all(x['outcome']=='completed' for x in turns)
    assert all(f['input']+f['reserve']<=4096 for t in turns for f in t['frames'])
    values=compare.stats(turns,ctx)
    values.update(words=sum(len(t['answer'].split()) for t in turns),
                  questions=sum('?' in t['answer'] for t in turns),
                  warm_first=st.median(t['first'] for t in turns[1:]),
                  prep_total_ms=1000*sum(c['prep'] for c in ctx))
    return {k:round(v,4) for k,v in values.items()}

if __name__=='__main__':
    if sys.argv[1]=='mask':
        for key,_,pair in mask(sys.argv[2]):
            print(key,*pair,sep=' | ')
    else:
        for name in sys.argv[1:]:
            a,b=name.split('-')
            t,c=compare.read(a,b)
            print(name,runtime(a,b))
            for row in t:
                print(row['key'],row['route'],row['answer'])
