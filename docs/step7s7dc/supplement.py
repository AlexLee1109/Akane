"""Objective checks for seed binding, route invariance and conditioning ablations."""
import json
from compare import compare,frames
from review import D,read

def stable():
    a=read('current','gate')
    b=read('currentrc','repeatgate')
    left,right=frames('current','gate'),frames('currentrc','repeatgate')
    equal=[]
    changed=[]
    for k,turns in b.items():
        for i,turn in enumerate(turns):
            label=(k,i,0)
            old=left[label]
            new=right[label]
            assert (old['seed'],new['seed'])==(320,947)
            assert a[k][i]['route']==turn['route']
            (equal if old['sha']==new['sha'] else changed).append([k,i])
    return dict(same_input_equal_routes=equal,different_input_equal_routes=changed)

def controls():
    out={}
    for arm in ['base','production']:
        data=read(arm,'technical')
        inputs=frames(arm,'technical')
        same=0
        for k,rows in data.items():
            assert rows[0]['outcome']=='completed' and rows[0]['route']=='R'
            if k.endswith('1103'):
                assert inputs[k,0,0]['sha']==inputs[k[:-4]+'2971',0,0]['sha']
                same+=1
        out[arm]=dict(matched_seed_pairs=same,wrong_by_inspection=['ratio1103','ratio2971','sub2971'] if arm=='base'
                      else ['fraction1103','fraction2971'],attempts=len(data))
    return out

def isolate():
    rows={}
    for p in sorted(D.glob('*-isolate.jsonl')):
        arm=p.stem.split('-')[0]
        data=read(arm,'isolate')
        scores=[round(r['first5_minus_first2'],3) for r in map(json.loads,p.read_text().splitlines()) if r['event']=='digits']
        matches=compare(arm,'isolate','production','isolate')
        rows[arm]=dict(digits=scores,answers=[v[0]['answer'] for v in data.values()],matched_frames=matches['same'])
    return rows

if __name__=='__main__':
    print(stable())
    print(controls())
    for arm,row in isolate().items():
        print(arm,row)

def history():
    synthetic=frames('production','ownership')
    real=frames('currentrc','ground')['roll',1,0]
    real_bad=frames('production','origin')['jam947',1,0]
    matched=0
    for seed in (320,947,1103,2971):
        a=synthetic[f'whose0{seed}',0,0]
        b=synthetic[f'whose1{seed}',0,0]
        assert 'recall' not in a['roles'] and 'recall' not in b['roles']
        assert a['rendered'].replace('Your favorite filling','My favorite filling')==b['rendered']
        assert real['sha']==a['sha'] and real_bad['sha']==b['sha']
        matched+=1
    return dict(matched_pairs=matched,assistant_claims_by_inspection=dict(Your=0,My=4))
