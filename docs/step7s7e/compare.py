"""Matched script and frame checks. The scores are manually adjudicated separately."""
from statistics import median
from math import ceil
from read import D,events
from verify_pairs import cases

def group(names):
    rows={}
    for name in names:
        for r in events(name):
            if r['event']=='case':
                key=(r['name'],r['seed'])
                questions=r['questions']
            if r['event']=='turn':
                place=key+(r['index'],)
                assert place not in rows
                rows[place]=r|{'question':questions[r['index']]}
    return rows

def profile(rows):
    def values(field):
        return [r[field] for r in rows]
    frames=[f for r in rows for f in r['frames']]
    return {'n':len(rows),'calls':len(frames),'input':sum(f['input'] for f in frames),
            'output':sum(f['output'] for f in frames),'reused':sum(f['reused'] for f in frames),
            'first':round(median(values('first')),3),'seconds':round(median(values('seconds')),3),
            'p95':round(sorted(values('seconds'))[ceil(len(rows)*.95)-1],3)}
def owned(arm):
    rows=group([arm+'-'+name for name in ['owners','details']])
    evidence=[r['recall'] for name in ['owners','details'] for r in events(arm+'-'+name) if r['event']=='context']
    assert all(evidence[::2]) and sum(map(bool,evidence[1::2]))==2
    return rows
def shared(arm):
    rows=group([arm+'-'+name for name in ['live','live2','live3']])
    pairs=0
    for name in ['live','live2','live3']:
        data=cases(arm+'-'+name)
        for (key,i),(_,answer,frames) in data.items():
            if i!=2:continue
            frame=frames[0]
            assert data[key,0][1].replace('"','\\"') in frame
            pairs+=data[key,1][1].replace('"','\\"') in frame
    print(arm,'supplemental replies in 14 recaps',pairs)
    return rows

def compare(a,b,indices):
    assert a.keys()==b.keys()
    assert all(a[k]['question']==b[k]['question'] and a[k]['route']==b[k]['route']=='R' and
               a[k]['outcome']==b[k]['outcome']=='completed' for k in a)
    for i in indices:
        keys=[k for k in a if k[-1]==i]
        if i in (0,1) and max(indices)==3:
            assert all(a[k]['answer']==b[k]['answer'] and a[k]['frames'][0]['sha']==b[k]['frames'][0]['sha'] for k in keys)
        print('index',i,profile([a[k] for k in keys]),profile([b[k] for k in keys]))
if __name__=='__main__':
    import sys
    arm=sys.argv[1] if len(sys.argv)>1 else 'production'
    compare(owned('base'),owned('safe' if arm=='trial' else arm),range(2))
    compare(shared('base'),shared('anchored' if arm=='trial' else arm),range(4))
