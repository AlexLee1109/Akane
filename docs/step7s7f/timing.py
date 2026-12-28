"""Repeat the E release panels with exactly the same exclusions and groups."""
from audit import load,turns
from math import ceil
from statistics import median
for arm in ('../step7s7e/reference','final'):
    groups={}
    for panel in ('solo','solo2','arc','arc2'):
        name=arm+'-'+panel
        rows=turns(name)
        ref=turns('../step7s7e/reference-'+panel)
        contexts=[r for r in load(name) if r['event']=='context']
        for i,((a,f,r),(b,g,s),c) in enumerate(zip(rows,ref,contexts,strict=True)):
            assert (a,r['index'],r['seed'])==(b,s['index'],s['seed']) and r['route']=='R' and len(r['frames'])==1
            group='cold' if not i else 'single' if panel.startswith('solo') else 'follow' if r['index'] else 'opening'
            groups.setdefault(group,[]).append((r,c,f==g,r['answer']==s['answer']))
    for group,rows in groups.items():
        print(arm,group,len(rows),'same frame/speech',sum(x[2] for x in rows),sum(x[3] for x in rows),
              'first/complete/p95/decode',
              *[round(median(x[0][k] for x in rows),4) for k in ('first','seconds')],
              sorted(x[0]['seconds'] for x in rows)[ceil(.95*len(rows))-1],round(median(x[1]['tps'] for x in rows),2))
