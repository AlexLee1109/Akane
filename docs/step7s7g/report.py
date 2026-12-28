"""Audit native ledgers without scoring conversation via lexical proxies."""
import json,sys
from statistics import median
from collections import Counter
from compare import D,load,scores

def statistics(rows):
    contexts=[r for r in rows if r['event']=='context']
    turns=[r for r in rows if r['event']=='turn']
    assert len(turns)==len(contexts)
    frames=[r for r in rows if r['event']=='frame']
    samplers=[r for r in rows if r['event']=='sampler']
    flat=[f for t in turns for f in t['frames']]
    assert [f['sha'] for f in flat]==[f['sha'] for f in frames]
    assert [r['seed'] for r in frames]==[t['seed'] for t in turns for f in t['frames']]
    mem=[r['memory'] for r in rows if 'memory' in r]
    assert any(r['event']=='released' for r in rows)
    assert all(m['pressure']==1 and m['swap_mib']<=mem[0]['swap_mib'] and 0<=m['pageout_mib']-mem[0]['pageout_mib']<=8 for m in mem)
    def group(items):
        if not items: return {}
        return dict(n=len(items),first_s=round(median(t['first'] for t,c in items),4),
                    completion_s=round(median(t['seconds'] for t,c in items),4),
                    decode=round(median(c['tps'] for t,c in items),2),
                    input=sum(t['frames'][0]['input'] for t,c in items),
                    reuse=sum(t['frames'][0]['reused'] for t,c in items),
                    draws=sum(t['frames'][0]['output'] for t,c in items))
    good=[(t,c) for t,c in zip(turns,contexts) if t['outcome']=='completed' and t['route']=='R']
    return dict(attempts=len(turns),completed=len(good)+sum(t['route']=='D' and t['outcome']=='completed' for t in turns),
                delegated=[t['key'] for t in turns if t['route']=='D'],
                frames=len(flat),samplers=len(samplers),extra_draws=sum(r['draws'] for r in rows if r['event']=='condition'),
                extra_eval=sum(r['extra'] for r in rows if r['event']=='condition'),
                echo_chains=sum(r['event']=='contrast' for r in rows),
                input=sum(f['input'] for f in flat),reuse=sum(f['reused'] for f in flat),
                draws=sum(f['output'] for f in flat),max_reserved=max(f['input']+f['reserve'] for f in flat),
                max_retained=max(c['retained'] for c in contexts),fit_errors=sum(bool(c['error']) for c in contexts),
                warm_open=group([(t,c) for t,c in good if t is not turns[0] and not t['index']]),
                follow=group([(t,c) for t,c in good if t['index']]),
                min_available_GiB=round(min(m['available_vm_bytes'] for m in mem)/2**30,3),
                pageout_MiB=mem[-1]['pageout_mib']-mem[0]['pageout_mib'],swap_MiB=round(mem[-1]['swap_mib']-mem[0]['swap_mib'],3),
                reopened=[r['entries'] for r in rows if r['event']=='reopen' and not r['pending']])
def report():
    result=json.loads((D/'results.json').read_text())
    result['experiments']={}
    result['preferences']={}
    for p in sorted(D.glob('*.jsonl')):
        if not p.stem.startswith(('F-','source-','cue-','echo-')): continue
        arm,panel=p.stem.split('-')
        result['experiments'][p.stem]=statistics(load(p.stem))
        if p.with_suffix('.marks').exists():
            table=scores(arm,panel)
            result['preferences'][p.stem]=dict(counts=Counter(table.values()),items=table)
    return result
if __name__=='__main__':
    result=report()
    (D/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for k,v in result['experiments'].items():
        print(k,v['completed'],v['warm_open'],v['follow'])
