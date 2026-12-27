"""Compare qualified input hashes and historical feedback without interpreting semantics."""
from review import *
def frames(arm,panel):
    frames={}
    raw=list(map(json.loads,(D/f'{arm}-{panel}.jsonl').read_text().splitlines()))
    assert raw[-1]['event']=='complete'
    turns=[r for r in raw if r['event']=='turn']
    rows=iter([r for r in raw if r['event']=='frame'])
    for r in turns:
        for i,f in enumerate(r['frames']):
            row=next(rows)
            assert row['sha']==f['sha'] and row['positions']==f['input']
            frames[(r['category'],r['index'],i)]=row
    assert next(rows,None) is None
    return frames

def compare(a,x,b,y):
    left,right=frames(a,x),frames(b,y)
    keys=[k for k in left if k in right]
    equal=[k for k in keys if left[k]['sha']==right[k]['sha']]
    return dict(shared=len(keys),same=len(equal),mismatch=[k for k in keys if k not in equal],
                selected_recall=[k for k in equal if 'recall' in right[k]['roles']])

if __name__=='__main__':
    print('fixed histories and opening',compare('current','gate','currentrc','repeatgate'))
    print('evidence comparison',compare('base','ground','currentrc','ground'))
    for arm in ('base','currentrc'):
        print(arm)
        for key, turns in read(arm,'pressure').items():
            print(key,turns[0]['context']['kept'],turns[0]['answer'])
