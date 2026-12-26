from pathlib import Path
import json, math, statistics as st
D = Path(__file__).parent


def read(arm, batch):
    rows = list(map(json.loads, (D/f'{arm}-{batch}.jsonl').read_text().splitlines()))
    assert rows[-1]['event']=='complete' and rows[-2]['event']=='released'
    start = next(r['memory'] for r in rows if r['event']=='entry')
    for r in rows:
        if 'memory' in r:
            m = r['memory']
            assert m['pressure']==1 and m['swap_mib']<=start['swap_mib'] and m['pageout_mib']-start['pageout_mib']<=8
    return [r for r in rows if r['event']=='turn'], [r for r in rows if r['event']=='context']


def stats(turns, contexts):
    frames = [f for t in turns for f in t['frames']]
    return dict(turns=len(turns), **{k:sum(f[k] for f in frames) for k in ('input','output','reused')},
                calls=sum(c['calls'] for c in contexts),
                first=st.median(t['first'] for t in turns), completion=st.median(t['seconds'] for t in turns),
                p95=sorted(t['seconds'] for t in turns)[math.ceil(.95*len(turns))-1],
                prep_ms=1000*st.median(c['prep'] for c in contexts),
                decode=st.median(c['tps'] for c in contexts))


if __name__ == '__main__':
    a,b = [read(arm,'cost') for arm in ('base','reuse')]
    for run in a,b:
        print(stats(*run))
    for x,y in zip(a[0],b[0],strict=True):
        print(x['key'],x['answer']==y['answer'],x['frames']==y['frames'])
