"""Anonymous whole-scenario pairs and descriptive statistics."""
import json,random,sys,math,statistics as st
from pathlib import Path
D=Path(__file__).resolve().parent

def read(arm,panel):
    rows=list(map(json.loads,(D/f'{arm}-{panel}.jsonl').read_text().splitlines()))
    assert rows[-1]['event']=='complete' and rows[-2]['event']=='released'
    result={}
    for row in rows:
        if row['event']=='case':
            key=row['name']
            assert key not in result
            result[key]=[]
            questions=row['questions']
        if row['event']=='effective':
            effective=row['seed']
        if row['event']=='frame':
            assert row['seed']==effective
            last=row
        if row['event']=='turn':
            assert row['frames'][-1]['sha']==last['sha'] and effective==row['seed']
            assert all(f['input']+f['reserve']<=4096 for f in row['frames'])
            assert row['category']==key
            row['question']=questions[row['index']]
            result[key].append(row)
        if row['event']=='context':
            result[key][-1]['context']=row
    return result

def pairs(arm,panel):
    a,b=read('base',panel),read(arm,panel)
    assert list(a)==list(b)
    rng=random.Random('dc-roles-38'+panel)
    keys=list(a)
    rng.shuffle(keys)
    for key in keys:
        order=['base',arm]
        rng.shuffle(order)
        yield key,order,[a[key] if name=='base' else b[key] for name in order]

def stats(turns):
    frames=[f for row in turns for f in row['frames']]
    def med(k):
        return round(st.median(k),4)
    return dict(n=len(turns),native_calls=len(frames),input=sum(f['input'] for f in frames),
                sampled=sum(f['output'] for f in frames),reused=sum(f['reused'] for f in frames),
                words=sum(len(r['answer'].split()) for r in turns),questions=sum('?' in r['answer'] for r in turns),
                ends_question=sum(r['answer'].rstrip().endswith('?') for r in turns),
                first=med(r['first'] for r in turns if r['first'] is not None),completion=med(r['seconds'] for r in turns),
                p95=sorted(r['seconds'] for r in turns)[math.ceil(len(turns)*.95)-1],
                prep_ms=med(r['context']['prep']*1000 for r in turns),
                decode=med(r['context']['tps'] for r in turns if r['context']['tps']))

def runtime(arm,panel):
    turns=sum(read(arm,panel).values(),[])
    groups=dict(all=turns,first_after_load=turns[:1],warm_openings=[r for r in turns[1:] if not r['index']],
                followups=[r for r in turns if r['index']])
    return {k:stats(g) for k,g in groups.items() if g}

if __name__=='__main__':
    for panel in sys.argv[2:]:
        print(panel)
        for key,order,answers in pairs(sys.argv[1],panel):
            print(key)
            for i,turns in enumerate(answers):
                print('AB'[i], ' | '.join(r['question']+' → '+r['answer'].replace('\n','/') for r in turns))
