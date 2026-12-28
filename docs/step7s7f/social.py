"""Timing and count checks for matched social frames. No automatic quality scoring."""
from audit import turns,load
from statistics import median
from collections import Counter
import sys
for panel in sys.argv[1:]:
    print(panel)
    arms=[arm+'-'+panel for arm in ('E','archive')] if panel in ('development','held') else [panel]
    first=turns(arms[0])
    for arm in arms:
        rows=turns(arm)
        assert all((a,r['seed'],r['index'])==(b,s['seed'],s['index']) for (a,f,r),(b,g,s) in zip(first,rows,strict=True))
        assert all(len(r['frames'])==1+(r['route']=='D') for a,f,r in rows)
        assert all(r['error'] is None for r in load(arm) if r['event']=='context')
        changed=[r for (a,f,r),(b,g,s) in zip(rows,first) if f!=g]
        if changed:assert all(r['index']>=2 for r in changed)
        subset=[r for a,f,r in rows if r['index']>=2 or len(arms)==1]
        print(arm,len(rows),'turns, different inputs',len(changed),'subset',len(subset),
              'medians first/complete',*[round(median(r[k] for r in subset),3) for k in ('first','seconds')],
              'positions/reuse',*[sum(r['frames'][0][k] for r in subset) for k in ('input','reused')],
              'words',sum(len(r['answer'].split()) for r in subset),'? anywhere',sum('?' in r['answer'] for r in subset),
              'stops',Counter(r['frames'][0]['stop'] for r in subset))
        if len(arms)==1:
            for key in dict.fromkeys(a for a,f,r in rows):
                block=[r for a,f,r in rows if a==key]
                print(key,len(block),'questions',sum('?' in r['answer'] for r in block),'words',sum(len(r['answer'].split()) for r in block))
