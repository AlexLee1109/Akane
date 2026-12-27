"""Recompute objective counts, memory counters and ratings without model access."""
from collections import Counter
from statistics import mean
from pathlib import Path
import json, sys
from review import D,read,runtime,pairs

def check(arm,panel):
    path=D/f'{arm}-{panel}.jsonl'
    rows=list(map(json.loads,path.read_text().splitlines()))
    assert rows[-1]['event']=='complete' and rows[-2]['event']=='released'
    readings=[r['memory'] for r in rows if 'memory' in r]
    assert all(m['pressure']==1 and m['swap_mib']<=readings[0]['swap_mib'] and 0<=m['pageout_mib']-readings[0]['pageout_mib']<=8 for m in readings)
    out=dict(available_bytes_min=min(m['available_vm_bytes'] for m in readings),
             available_bytes_entry=readings[0]['available_vm_bytes'],
             pressure_max=max(m['pressure'] for m in readings),
             swap_delta_mib=round(readings[-1]['swap_mib']-readings[0]['swap_mib'],4),
             pageout_delta_mib=readings[-1]['pageout_mib']-readings[0]['pageout_mib'])
    if any(r['event']=='turn' for r in rows):
        data=read(arm,panel)
        all_turns=sum(data.values(),[])
        samplers=[r for r in rows if r['event']=='sampler']
        if samplers:
            seeds=[]
            for r in rows:
                if r['event']=='case':
                    seed=r['seed']
                elif r['event']=='sampler':
                    assert r['seed']==seed
                    seeds.append(seed)
            out['verified_sampler_count']=len(seeds)
            assert len(seeds)>=sum(r['event']=='frame' for r in rows)
        requested=json.loads((D/(panel+'.json')).read_text())
        assert list(data)==[r[0] for r in requested]
        expected={r[0]:r[5][0] for r in requested}
        assert all(r['seed']==expected[r['category']] for r in all_turns)
        work={'background6':0,'background7':1,'background9':0,'complex18':0,'op':0,'easy':0,'after':1,'work':0,'new320':0,'new947':0,'job2137':0,'job3511':0,'tiles':1}
        mismatch=[(r['category'],r['index']) for r in all_turns if (r['route']=='D')!=(work.get(r['category'])==r['index'])]
        out.update(requested=sum(len(c[4]) for c in requested),attempted=len(all_turns),
                   completed=sum(r['outcome']=='completed' for r in all_turns),
                   matched_routes=len(all_turns)-len(mismatch),mismatches=mismatch,
                   delegates=[r['category'] for r in all_turns if r['route']=='D'],
                   recall_frames=sum(bool(r['context']['recall']) for r in all_turns))
        if panel in ('singles','sessions','repeats','returns','social','shorts','longer','handover'):
            out['timing']=runtime(arm,panel)
            out['load_seconds']=next(r.get('load_seconds') for r in rows if r['event']=='export')
    return out

def score(arm,panel):
    marks={k:(a,b) for k,a,b in (line.split() for line in (D/(panel+'.marks')).read_text().splitlines())}
    scripts=panel in ('sessions','returns')
    axes=['flow','character_initiative','social','continuity'] if scripts else ['naturalness','character','spontaneity','social','calibration']
    extras={'drum':'humor','name':'humor','line':'humor','yawn':'humor','dispute':'opinion','choice':'opinion','start':'initiative','waiting':'initiative'}
    if panel in ('shorts','longer'):
        axes=['naturalness','character','personality','spontaneity','social','calibration','spoken']
        if panel=='longer':
            axes+=['rhythm','initiative','continuity']
        extras={}
    data={'base':{},arm:{}}
    for key,order,turns in pairs(arm,panel):
        names=axes+([extras[key]] if key in extras else [])
        if panel in ('shorts','longer'):
            if key in ('kettle','kitchen','strike','house'):
                names+=['humor']
            if key=='bored':
                names+=['initiative']
            if key in ('argue','kitchen'):
                names+=['opinion']
        for label,mark in zip(order,marks.pop(key)):
            assert len(mark)==len(names)
            data[label][key]=dict(zip(names,map(int,mark)))
    assert not marks
    out={}
    for label,rated in data.items():
        dims={k:[v[k] for v in rated.values() if k in v] for k in sorted(set().union(*rated.values()))}
        out[label]=dict(n=len(rated),mean=round(mean(mean(r.values()) for r in rated.values()),3),
           dimensions={k:[len(v),round(mean(v),3)] for k,v in dims.items() if v},ratings=rated)
    return out

if __name__=='__main__':
    summary={}
    for path in sorted(D.glob('*-*.jsonl')):
        arm,tag=path.stem.split('-',1)
        if arm=='excluded':continue
        if '--interim' in sys.argv and json.loads(path.read_text().splitlines()[-1])['event']!='complete':
            summary[path.stem]={'status':'pending'}
        else:
            summary[path.stem]=check(arm,tag)
    ratings={p.stem:score('production' if p.stem in ('shorts','longer') else sys.argv[1],p.stem) for p in sorted(D.glob('*.marks'))}
    print(json.dumps(dict(native=summary,ratings=ratings),indent=2))
