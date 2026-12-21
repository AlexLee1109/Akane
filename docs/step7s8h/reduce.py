"""Read-only reduction of H desktop ledgers. Time is relative to each process."""
import json
from pathlib import Path
import sys
from hashlib import sha256

here = Path(__file__).resolve().parent
M=2**20


def reduce(case):
    rows=[json.loads(line) for line in (here/(case+'.jsonl')).read_text().splitlines()]
    def events(name):
        return [r for r in rows if r['event']==name]
    plan,=events('plan')
    from endurance import source
    observer=source().encode() if case=='E1' else (here/'native.py').read_bytes()
    assert plan['script']==sha256(observer).hexdigest()
    assert __debug__ and plan['case']==case
    desktop,=events('desktop')
    assert not desktop['l2']['pair_qualified']
    assert desktop['saved']==desktop['l2']['experimental_allowed']==(case!='S1')
    assert all(desktop[role]['profile_reason']=='qualified' for role in ('l1','l2'))
    assert all(a['exact'] for a in events('authorization'))
    assert [a['task'] for a in events('authorization')]==[r['task'] for r in events('result')]
    assert [r['key'] for r in events('result') if r['status']=='COMPLETED']==[r['key'] for r in events('delivery')]
    assert not events('unexpected_delegation_cancelled')
    guards=events('guard')
    def pool(r):
        return r['reading']['available_vm_bytes']/M
    def stage(start,end):
        observed=[r for r in guards if start<=r['t']<end]
        if not observed:
            return {}
        return dict(first=round(pool(observed[0]),1),minimum=round(min(map(pool,observed)),1),
                    rss=round(max(r['rss'] for r in observed)/M,1),
                    footprint=round(max(r['physical'] for r in observed)/M,1))
    def until(r,names):
        return next((e['t'] for e in rows if e['t']>r['t'] and e['event'] in names),float('inf'))
    def draws(role,a,b):
        return [d for d in events('draw') if d['role']==role and a<d['at']<b]
    generations=[]
    for gen in events('generation'):
        role=gen['role']
        exit_row=next(r for r in events('exit') if r['role']==role and r['t']>gen['t'])
        end=exit_row['t']
        samples=draws(role,gen['t'],end)
        if not samples:
            continue
        first,last=samples[0]['at'],samples[-1]['at']
        info=dict(role=role,first=first,last=last,n=len(samples),finish=exit_row['metrics']['finish_reason'],
                  prefill=stage(gen['t'],first),decode=stage(first,last))
        if role=='L1':
            overlap=draws('L2',first,last)
            if overlap:
                q=next(e for e in reversed(events('generation')) if e['role']=='L2' and e['t']<first)
                assert not q['turns'] and all(gen[k]!=q[k] for k in ('worker','scheduler','token','ctx'))
                assert all(d['ctx']==q['ctx'] for d in overlap)
                assert not gen['turns'] and all(d['ctx']!=gen['ctx'] for d in overlap)
                assert not any(first<e['t']<last for e in events('reset')+events('close'))
                info.update(private=sum(d['private'] for d in overlap),finding=sum(not d['private'] for d in overlap),
                            span=round(overlap[-1]['at']-overlap[0]['at'],3))
        else:
            private=[d for d in samples if d['private']]
            if len(private)>1:
                assert len({d['sampler'] for d in private})==1
                assert all(d['ctx']==gen['ctx'] for d in samples)
                assert not any(e['ctx']==gen['ctx'] and first<e['t']<last for e in events('reset'))
                info.update(private=len(private),tps=round((len(private)-1)/(private[-1]['at']-first),2),
                            finding=stage(private[-1]['at'],last))
        generations.append(info)
    chats=[]
    for reply in events('reply'):
        send=next(r for r in events('send') if r['key']==reply['key'])
        chats.append(dict(key=reply['key'],outcome=reply['outcome'],
                          visible=round(reply['first']-send['t'],3) if reply['first'] else None,
                          total=round(reply['t']-send['t'],3)))
    loads=[dict(role=e['role'],t=e['t'],**stage(e['t']-.5,until(e,('open','abort')))) for e in events('construct')]
    for load,opened in zip(loads,events('open'),strict=True):
        assert load['role']==opened['role']
        weights,=[r for r in guards if load['t']<r['t']<opened['t'] and r['options'].get('allocation_bytes')==512*M]
        context=next(r for r in guards if r['t']>opened['t'])
        load.update(weights=round(pool(weights),1),context=round(pool(context),1))
    if case=='E1':
        assert [e['terminal']['residency'] for e in events('result')]==['cold','warm','cold']
        assert [e['terminal']['failure'] for e in events('result')]==[None,None,'user_cancelled']
        assert events('idle_end')[0]['snapshot']['last_unload_reason']=='idle'
        assert events('drain')[0]['threads']==1 and not events('drain')[0]['live']
        assert sum(g.get('private',0)>0 for g in generations if g['role']=='L1')>=4
        assert any(g.get('finding') for g in generations if g['role']=='L1')
    assert all(r['device'].startswith('MTL') and r['layers']==2147483647 for r in events('open'))
    assert not events('abort') and rows[-1]['event']=='final' and events('drain')[0]['drained']
    assert len(events('clear'))==4 and len(events('open'))==len(events('close'))
    assert all(not r['pending'] for r in events('reopen'))
    assert len(events('authorization'))==len(events('result'))
    assert sum(r['status']=='COMPLETED' for r in events('result'))==len(events('delivery'))
    assert all(r['status']=='consumed' and r['count']==3 for r in events('delivery'))
    return dict(case=case,seconds=rows[-1]['t'],checks=len(guards),denials=[r['denial'] for r in guards if r['denial']],
                pressure=max(r['reading']['pressure'] for r in guards),
                swap=max(r['reading']['swap_mib'] for r in guards)-guards[0]['reading']['swap_mib'],
                pageouts=round(rows[-1]['reading']['pageout_mib']-guards[0]['reading']['pageout_mib'],3),
                total=stage(0,float('inf')),settled=round(pool(rows[-1]),1),loads=loads,
                generations=generations,chats=chats,results=events('result'),idle=events('idle_end'))


if __name__=='__main__':
    print(json.dumps([reduce(name) for name in sys.argv[1:]],indent=2))
