from pathlib import Path
import json,sys,statistics
D=Path(__file__).parent
def load(name,complete=True):
    rows=list(map(json.loads,(D/(name+'.jsonl')).open()))
    if complete:
        assert rows[-1]['event']=='complete' and rows[-2]['event']=='released'
    return rows
def turns(name):
    rows=load(name)
    result=[]
    for r in rows:
        if r['event']=='case': key=r['name']; frames=[];seed=r['seed']
        if r['event']=='frame':frames.append(r['rendered'])
        if r['event']=='sampler':assert r['seed']==seed
        if r['event']=='turn':
            assert r['outcome']=='completed' and len(frames)==len(r['frames'])
            result.append((key,frames[0],r))
            frames=[]
    return result
if __name__=='__main__':
    for name in sys.argv[1:]:
        print(name)
        if name.endswith('replaylayout'):
            for r in load(name):
                if r['event']=='replay':label=r['source']+str(r['seed'])
                if r['event']=='delivery':print(label,r['answer'])
            continue
        rows=turns(name)
        for key,frame,r in rows:
            print(key,r['index'],r['route'],r['frames'][0]['input'],'ferry' if '$176' in frame else '-', 'time' if '15:25' in frame else '-',r['answer'])
        print('D',sum(r['route']=='D' for _,_,r in rows),'median',*[round(statistics.median(r[f] for _,_,r in rows),3) for f in ('first','seconds')])
