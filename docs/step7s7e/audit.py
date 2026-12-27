"""Verify terminal records, seeds, accounting and assemble measured results."""
import json,hashlib,sys
from statistics import median
from math import ceil
from read import D,events
from ratings import panels,score

def audit(name):
    rows=events(name)
    def pick(e): return [r for r in rows if r['event']==e]
    assert rows[-1]['event']=='complete' and rows[-2]['event']=='released',name
    first,=pick('entry')
    start=first['memory']
    samples=[r['memory'] for r in rows if 'memory' in r]
    assert all(m['pressure']==1 and m['swap_mib']<=start['swap_mib'] and 0<=m['pageout_mib']-start['pageout_mib']<=8 for m in samples)
    result=dict(min_vm=min(m['available_vm_bytes'] for m in samples),pageout_mib=samples[-1]['pageout_mib']-start['pageout_mib'],
                swap_mib=samples[-1]['swap_mib']-start['swap_mib'],seconds=rows[-1]['t'],samplers=len(pick('sampler')))
    if pick('case'):
        seed=None
        for r in rows:
            if r['event']=='case': seed=r['seed']
            if r['event'] in ('sampler','effective','turn','frame'): assert r['seed']==seed,(name,r)
        turns=pick('turn')
        frames=[f for r in turns for f in r['frames']]
        assert [f['sha'] for f in frames]==[r['sha'] for r in pick('frame')]
        assert all(f['input']+f['reserve']<=4096 for f in frames)
        assert len(turns)==len(pick('context'))
        result.update(asks=sum(len(r['questions']) for r in pick('case')),turns=len(turns),
                      completed=sum(r['outcome']=='completed' for r in turns),native=len(frames),
                      delegates=[[r['category'],r['index']] for r in turns if r['route']=='D'],
                      positions=sum(f['input'] for f in frames),load=pick('export')[0]['load_seconds'])
    if pick('work'):
        work,=pick('work')
        assert all(r['seed']==work['seed'] for r in pick('sampler'))
        assert pick('reply')[0]['user']==work['data']['task'] and pick('authorized')[0]['exact']
        terminal,=pick('terminal')
        info=terminal['terminal']
        result.update(seed=work['seed'],budget=pick('budget')[0],execution=info['execution_seconds'],
                      total=info['total_seconds'],load=info['load_seconds'],status=terminal['status'],
                      input=work['input'],reopened=rows[-1]['reopened'],pending=rows[-1]['pending'])
        if terminal['status']=='COMPLETED':
            assert pick('validated')[0]['l2'] and pick('delivery')[0]['status']=='consumed'
            assert result['reopened']==5 and not result['pending']
            result.update(finding=pick('finding')[0]['answer'],delivery=pick('delivery')[0]['answer'],
                          followup=pick('reply')[-1]['answer'])
    return result

def performance(arm,names=panels):
    groups={key:[] for key in ['cold','singles','openings','followups']}
    for panel in names:
        rows=events(arm+'-'+panel)
        for i,(r,c) in enumerate(zip([r for r in rows if r['event']=='turn'],[r for r in rows if r['event']=='context'],strict=True)):
            key='cold' if not i else 'singles' if panel.startswith(('singles','solo')) else 'followups' if r['index'] else 'openings'
            groups[key].append(r|c)
    result={}
    for key,rows in groups.items():
        frames=[f for r in rows for f in r['frames']]
        result[key]=dict(n=len(rows),calls=len(frames),words=sum(len(r['answer'].split()) for r in rows),
                         questions=sum(r['answer'].strip().endswith('?') for r in rows),
                         first=median(r['first'] for r in rows),complete=median(r['seconds'] for r in rows),
                         p95=sorted(r['seconds'] for r in rows)[ceil(.95*len(rows))-1],
                         prep_ms=1000*median(r['prep'] for r in rows),decode=median(r['tps'] for r in rows),
                         input=sum(f['input'] for f in frames),output=sum(f['output'] for f in frames),
                         reused=sum(f['reused'] for f in frames))
    return result

if __name__=='__main__':
    for path in sorted(D.glob('*-*.jsonl')):
        if path.name.startswith('excluded'): continue
        if events(path.stem)[-1]['event']!='complete':
            print('pending',path.stem)
            continue
        r=audit(path.stem)
        print(path.stem,r.get('completed'),r.get('delegates'),r.get('status'),round(r['seconds'],2))

def check_replay(name):
    rows=events(name)
    active=None
    results=[]
    for r in rows:
        if r['event']=='replay':
            active=r['seed']
            expected=next(x['answer'] for x in events(r['source']) if x['event']=='finding')
            results.append({'source':r['source']})
        if r['event']=='sampler':
            assert r['seed']==active
        if r['event']=='frame' and 'latest_user_quote' in r['rendered']:
            assert json.dumps(expected,ensure_ascii=False)[1:-1] in r['rendered'].replace('\\u003e','>').replace('\\u003c','<')
            results[-1]['included']=True
        if r['event']=='delivery':
            assert r['status']=='consumed' and results[-1]['included']
            results[-1]['answer']=r['answer']
    assert len(results)==(4 if name.endswith('new') else 11 if name.endswith('full') else 7) and all('answer' in r for r in results)
    return results
