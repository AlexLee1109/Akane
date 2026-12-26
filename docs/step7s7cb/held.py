"""Whole-thread review and matched native telemetry."""
from collections import Counter, defaultdict
from statistics import mean
import json
import random
from reduce import D, DIMS, FLAGS, load, measured, key

ARMS=('baseline','public')


def groups():
    cases={r[0]:r[1:] for r in json.loads((D/'fresh.json').read_text())}
    data={}
    for arm in ARMS:
        rows=load(arm+'-fresh')
        data[arm]=g=defaultdict(list)
        for r in rows:
            if r['event']=='turn':
                k=f"{r['key']}-{r['seed']}"
                assert r['index']==len(g[k]) and r['category']==cases[r['key']][0]
                assert all(f['input']+f['reserve']<=4096 for f in r['frames'])
                g[k].append(r)
        assert len(g)==32 and all(k+'-320' in g for k in cases)
        for k,rs in g.items():
            assert len(rs)==len(cases[rs[0]['key']])-1 or rs[-1]['outcome']!='completed'
    rng=random.Random(13568)
    for k in rng.sample(sorted(data['baseline']),32):
        order=rng.sample(ARMS,2)
        pair=[data[a][k] for a in order]
        assert pair[0][0]['frames'][0]['neutral']==pair[1][0]['frames'][0]['neutral']
        yield k, order, pair


def report():
    votes={}
    for line in (D/'held.txt').read_text().splitlines():
        k,win,a,b=line.split()
        assert k not in votes and win in ('A','B','=')
        votes[k]=(win,a,b)
    assert len(votes)==32
    out={}
    for name in ['primary','threads','singles','repeat','all']:
        choice=Counter()
        scores={a:defaultdict(list) for a in ARMS}
        flags={a:Counter() for a in ARMS}
        observed={a:[] for a in ARMS}
        paired={a:[] for a in ARMS}
        for k,order,pair in groups():
            thread=len(pair[0])>1
            if name!='all' and (k.endswith('947')!=(name=='repeat')):
                continue
            if name in ('threads','singles') and thread!=(name=='threads'):
                continue
            win,*ratings=votes[k]
            choice['tie' if win=='=' else order['AB'.index(win)]]+=1
            for a,rows,mark in zip(order,pair,ratings):
                observed[a].extend(rows)
                rating,errors=mark.split('/')
                assert set(errors)-set(FLAGS)-{'-'}==set()
                flags[a].update(errors.strip('-'))
                for dimension,n in zip(DIMS,rating,strict=True):
                    if n!='-':
                        assert n in '01234'
                        scores[a][dimension].append(int(n)*2.5)
            for left,right in zip(*pair):
                if left['route']==right['route'] and left['outcome']==right['outcome']=='completed':
                    paired[order[0]].append(left)
                    paired[order[1]].append(right)
        out[name]={'preference':choice}
        for a in ARMS:
            out[name][a]=dict(scores={d:[round(mean(s),3),len(s)] for d,s in scores[a].items()},
                errors=flags[a],observed=measured(observed[a]),paired=measured(paired[a]))
    return out


if __name__=='__main__':
    for k,_,pair in groups():
        print(k)
        for rs in pair:
            print(' / '.join(r['answer'] or '[empty]' for r in rs))
