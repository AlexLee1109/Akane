"""Offline matched summaries. Run with 'blind' before writing reviews."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import random
import sys

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / 'step7s7ca'))
from compare_ca import measured, DIMS, FLAGS, key

arms = ['baseline', 'scope', 'public']


def load(name):
    rows = list(map(json.loads, (D/(name+'.jsonl')).read_text().splitlines()))
    assert rows[-1]['event']=='complete'
    assert rows[0]['variant']==name.split('-')[0]
    assert rows[0]['arm_sha']==sha256((D/('chronology.py' if name.startswith('chronology-') else 'variants.py')).read_bytes()).hexdigest()
    assert any(r['event']=='released' for r in rows)
    for r in rows:
        if r['event']=='entry':
            start=r['memory']
        if 'memory' in r:
            m=r['memory']
            assert m['pressure']==1 and m['swap_mib']<=start['swap_mib'] and 0<=m['pageout_mib']-start['pageout_mib']<=8
    return rows


def turns(arm):
    groups=defaultdict(list)
    for r in load(arm+'-screen'):
        if r['event']=='turn':
            group=groups[f"{r['key']}-{r['seed']}"]
            assert len(group)==r['index']
            assert all(f['input']+f['reserve']<=4096 for f in r['frames'])
            group.append(r)
    assert len(groups)==18
    return groups


def deck(data):
    rng=random.Random(732116)
    for k in rng.sample(list(data['baseline']),18):
        order=rng.sample(arms,3)
        assert len({data[a][k][0]['frames'][0]['neutral'] for a in arms})==1
        yield k, order


def main():
    data={a:turns(a) for a in arms}
    if 'blind' in sys.argv:
        for k,order in deck(data):
            print(k)
            for a in order:
                print(' / '.join(r['answer'] or '[empty]' for r in data[a][k]))
        return
    out=dict(start='3e7f8d6',production='a167bc5',tree='6acdaae683ef6655d979ac4e81c9b47f15029629',
             regression=dict(tracked=404,maintained_overlay=1150,vocabulary=9),
             flags=FLAGS,screen={},integration={})
    marks={}
    for line in (D/'review.txt').read_text().splitlines():
        k,*scores=line.split()
        assert len(scores)==3 and k not in marks
        marks[k]=scores
    for a in arms:
        rows=[r for group in data[a].values() for r in group]
        scores=defaultdict(list)
        flags=Counter()
        for k,order in deck(data):
            rating,notes=marks[k][order.index(a)].split('/')
            for dimension,n in zip(DIMS,rating,strict=True):
                if n!='-':
                    assert 0<=int(n)<=4
                    scores[dimension].append(2.5*int(n))
            flags.update(notes.strip('-'))
        out['screen'][a]=dict(metrics=measured(rows),scores={k:[round(mean(v),3),len(v)] for k,v in scores.items()},
                              errors=dict(flags),threads=measured([r for r in rows if r['key'] in ('shift','crown')]))
    import held
    out['fresh']=held.report()
    primary = []
    unique = set()
    for batch in ('screen','coverage','fresh','recall'):
        rows=[r for r in load('baseline-'+batch) if r['event']=='turn' and r['seed']==320]
        keys = {r['key'] for r in rows}
        assert not unique.intersection(keys)
        unique.update(keys)
        primary.extend(rows)
    assert len(unique)==64
    out['baseline_primary']=measured(primary)
    out['baseline_primary']['threads']=len({r['key'] for r in primary if r['index']>0})
    out['status']='IN PROGRESS'
    out['adopted']=['speech dependency isolation', 'bounded transient outcomes', 'fitted prompt reuse']
    out['integration']['recall']={}
    for a in ['baseline','scope']:
        out['integration']['recall'][a]=measured([r for r in load(a+'-recall') if r['event']=='turn'])
    for file in sorted(D.glob('*-*.jsonl')):
        if file.stem.endswith(('-screen','-fresh','-coverage','-recall')):
            continue
        rows=load(file.stem)
        out['integration'][file.stem]=[r for r in rows if r['event'] in
            ('fit','speech','reply','delivery','validated','terminal','finding','complete','released','authorized')]
    out['sha256']={p.name:sha256(p.read_bytes()).hexdigest() for p in D.glob('*.jsonl')}
    print(json.dumps(out,indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
