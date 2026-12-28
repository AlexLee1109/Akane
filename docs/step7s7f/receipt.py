"""Compare exact P1 inputs before measuring production and layout differences."""
from audit import load
from review_runs import samples
p1=load('P1',False)
ref=[r['sha'] for r in p1 if r['event']=='start' and r['t']>=390 and not r['q']]
rows=load('E-replayexactcarry')
assert [r['sha'] for r in rows if r['event']=='frame'][:3]==ref and len(ref)==3
assert next(r['answer'] for r in rows if r['event']=='delivery')==next(r['answer'] for r in p1 if r['event']=='delivery' and r['key']=='python')
print('P1 decision, acknowledgment and delivery frames match. Same inline failure.')
for batch in ['replayfullcarry','replayexactcarry']:
    for arm in ['E','final','combined']:
        for label,n,f,d,r,t in samples(arm+'-'+batch):
            text=f['rendered']
            assert ('ferry tickets' in text)==(arm=='E')
            assert 'two 22 minute talks' in text
            print(batch,arm,n,f['positions'],round(t,3),r)
