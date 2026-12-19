"""Offline measurement reduction. Counts are observations, never interpolated."""
from pathlib import Path
import json
import re
import sys

here=Path(__file__).resolve().parent
M=2**20


def read(case):
    return list(map(json.loads,(here/(case+'.jsonl')).read_text().splitlines()))


def metrics(rows):
    for i,r in enumerate(rows):
        if r['event']!='construct':
            continue
        seg=rows[i-1:]
        end=next(j for j,r in enumerate(seg) if r['event']=='released')
        block=seg[:end]
        def event(name):
            return next(r for r in block if r['event']==name)
        actual=event('effective')
        ctor=event('construction_end')
        def sizes(kind):
            return [float(re.search(r'=\s+([.0-9]+) MiB',s)[1]) for s in ctor['allocations']
                    if kind+' buffer size' in s]
        proc=[r[k] for r in block for k in ('p','peak') if r.get(k)]
        checks=[r for r in block if r['event'] in ('guard','denied')]
        points=[r['m'] if 'm' in r else [r['memory'][k] for k in
                ('available','pressure','swap_mib','pageout_mib','available_vm_bytes')] for r in checks]
        pools=[s[4]/M for s in points]
        a=checks[0]
        assert a['phase']=='check_quiet'
        restoration=next((r['ms']/1000 for r in block if r['event']=='restore'),None)
        recovery=[(round(r['t']-r['origin'],3),round(r['memory']['available_vm_bytes']/M,2),r['loading'])
                  for r in seg[end:] if r['event']=='reclaim' and r['origin']<seg[end]['t']+.001]
        cases={}
        name=None
        for x in block:
            if x['event']=='case':
                name=x['label']
            if x['event']=='input':
                sig=x['digest']
            if x['event']=='stop':
                key=name or str(len(cases)+1)
                n,t=x['backend_delta'][:2]
                cases[key]=dict(sha=sig,render=x['prompt_tokens'],evaluated=x['evaluated'],
                    reuse=x['reused_prompt_tokens'],prefill=x['prefill'],backend_pp=n*1000/t if t else None,
                    sampled=x['sampled_tokens'],draw=x['draw1'],decode=x['decode'],total=x['total_seconds'],
                    finish=x['finish_reason'],private=x.get('reasoning_tokens'),final=x.get('finding_tokens'))
            if x['event']=='answer':
                cases.setdefault(name,{}).update(status=x['status'],answer=x['public'],delta=x.get('first_delta'),
                                                elapsed=x.get('elapsed'))
        times=[r['t'] for r in checks]
        yield dict(role=actual['role'],shape=actual['shape'],kv=actual['pairs'],attention=sizes('KV'),state=sizes('RS'),
             rotation=sizes('rotation'),compute=sizes('compute'),output=sizes('output'),
             constructor=ctor['seconds'],release=seg[end]['seconds'],restore=restoration,
             entry=pools[0],margin=pools[0]-1536-a['options']['allocation_bytes']/M,
             decline=pools[0]-min(pools),reserve=min(pools)-1536,min_pool=min(pools),
             available=min(s[0] for s in points),pressure=max(s[1] for s in points),
             swap=max(s[2] for s in points)-points[0][2],pageout=max(s[3] for s in points)-points[0][3],
             gap=max(y-x for x,y in zip(times,times[1:])),checks=len(checks),
             peak=[max(col) for col in list(zip(*proc))[:2]],recovery=recovery,cases=cases)


def fidelity(rows,control):
    def sample(rs):
        return next(r for r in rs if r['event']=='teacher')
    a,b=sample(rows),sample(control)
    assert a['sha']==b['sha'] and [r[0] for r in a['values']]==[r[0] for r in b['values']]
    pairs=list(zip(a['values'],b['values']))
    shifts=[abs(x[1]-y[1]) for x,y in pairs]
    return [sum(x[2]==y[2] for x,y in pairs), round(sum(shifts)/len(shifts),4),round(max(shifts),4)]


def compact(name, d):
    def show(v):
        return round(v,3) if type(v)==float else v
    print(name,d['shape'],*d['compute'],d['attention'],d['state'],d['rotation'],
          *(show(d[k]) for k in ('constructor','release','margin','decline','reserve','available','pressure',
                                 'swap','pageout','gap')),d['peak'])
    for label,c in d['cases'].items():
        print(label,*(show(c.get(k)) for k in ('render','evaluated','reuse','prefill','backend_pp','decode','draw',
              'delta','total','sampled','finish')),str(c.get('answer',''))[:130])


if __name__=='__main__':
    for arg in sys.argv[1:]:
        rows=read(arg)
        if rows[-1]['event']!='complete':
            print(arg,'partial ledger through',rows[-1]['event'])
            continue
        for result in metrics(rows):
            compact(arg,result)
        for r in rows:
            if r['event']=='denied':
                print('DENIED',r['t'],r['phase'],r['error'],r['memory']['available_vm_bytes']/M)
            if r['event']=='result':
                print('journey',r['status'],r['foreground'])
        if any(r['event']=='teacher' for r in rows):
            print('vs Q8 base',fidelity(rows,read(arg[0]+'0')))
