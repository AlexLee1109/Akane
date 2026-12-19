"""Independent checks for the recorded screen. No weights, subprocesses or live probes."""
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from app.ai.inference.resources import MemoryReading, NativeMemoryPolicy, UNIFIED_NATIVE_MEMORY
from report import here, read, metrics, fidelity

matrix=json.loads((here/'experiment-matrix.json').read_text())
series=['G0','GA','GB','Q0','QA','QB','GF','GL','QF','GX']


@pytest.mark.parametrize('case',series)
def test_actual(case):
    rows=read(case)
    assert rows[-1]['event']=='complete' and not rows[-1]['denied']
    assert not any(r['event'] in ('denied','interrupted','abort','sample_missing') for r in rows)
    assert rows[-2]['event']=='no_holders'
    assert all(r['clear'] for r in rows if r['event']=='holder')
    drained,=[r for r in rows if r['event']=='drained']
    assert not drained['active'] and not drained['owners']
    assert [r['event'] for r in rows if r['event'] in ('construct','released')]==['construct','released']
    plan,=[r for r in rows if r['event']=='plan']
    effective,=[r for r in rows if r['event']=='effective']
    p=NativeMemoryPolicy(**plan['policy'])
    base=UNIFIED_NATIVE_MEMORY
    assert all(value>=asdict(base)[key] for key,value in plan['policy'].items())
    assert effective['shape']==[plan['context'],plan['batch'],plan['micro']]
    assert all([k.upper(),v.upper()]==[plan['K'],plan['V']] for k,v in effective['pairs'])
    assert effective['prefix']==(case[0]=='G')
    assert effective['device'].startswith('MTL0')
    for r in rows:
        if r['event']=='guard':
            *counters,pool=r['m']
            # g.preflight uses the original policy, followed by the scoped screen.
            policy=base if r['phase']=='preflight' else p
            policy.check(MemoryReading(*counters,available_vm_bytes=pool),MemoryReading(**r['baseline']),**r['options'])
    d,=metrics(rows)
    assert d['margin']>=0 and d['reserve']>=0 and len(d['recovery'])==5
    assert d['compute'] and d['attention']
    assert d['state']==([50.25] if case[0]=='Q' else [])
    control=read(case[0]+'0')
    ref,=metrics(control)
    for label,c in d['cases'].items():
        if case=='GX' and label=='expanded':
            assert 'sha' not in ref['cases'][label] and c['render']==3912
        elif case=='GX' and label=='history':
            assert c['render']==4458 and ref['cases'][label]['render']==3238
        elif label not in ('overflow','expanded'):
            assert c['sha']==ref['cases'][label]['sha']
        if 'sha' in c:
            assert c['evaluated']+c['reuse']==c['render']
    assert len(fidelity(rows,control))==3
    for r in rows:
        if r['event']=='input':
            assert r['seed']==matrix['roles'][case[0]][2] and r['reserve']==256
    if case[0]=='G':
        assert [d['cases'][label]['reuse'] for label in ('short','warm','suffix','session','boxes')]==[0,796,796,0,0]
    else:
        assert all(c['reuse']==0 for c in d['cases'].values())


def test_capacity():
    fit=list(map(json.loads,(here/'fit.jsonl').read_text().splitlines()))
    assert [r['fit'] for r in fit if r.get('label')=='expanded']==[False,True]
    assert [r['private'] for r in fit if r.get('rows')==88]==[693,1024]
    assert all(r['seconds']==72 and r['final']==256 for r in fit if r['role']=='Q')


def check_journey(case,shapes):
    rows=read(case)
    def events(label):
        return [r for r in rows if r['event']==label]
    assert rows[-1]['event']=='complete' and rows[-1]['constructions']==3
    assert not any(events(e) for e in ('denied','abort','interrupted','sample_missing'))
    assert [r['shape'] for r in events('effective')]==shapes
    assert [r['event'] for r in rows if r['event'] in ('owner','released')]==['owner','released']*3
    assert [r['seed'] for r in events('input')]==[320,320,84121,320,320]
    assert [r['reserve'] for r in events('input')]==[256,64,256,384,256]
    q=events('input')[2]
    assert (q['reasoning'],q['seconds'])==(1024,72)
    assert events('stop')[2]['reasoning_closed']
    assert events('stop')[3]['reused_prompt_tokens']==0
    key=events('authorized')[0]['task']
    assert events('ack_persisted')[0]['ids']==[key,key]
    assert events('result')[0]['status']=='COMPLETED'
    assert [r['delegated'] for r in events('reply')]==[True,False]
    assert len(events('commit_continuation'))==len(events('consume_result'))==1
    assert events('delivery')[0]['state']=='consumed'
    assert len(events('durable'))==2
    for snap in events('durable'):
        assert snap['continuations']==snap['receipts']==[key] and snap['pending']==0
    assert events('reopened')[0]['messages']=={'popup':5} and events('reopened')[0]['equal']
    assert not any(events('drained')[0][k] for k in ('foreground','background','active','owners','worker_alive'))
    assert all(r['clear'] for r in events('holder')) and rows[-2]['event']=='no_holders'


def test_expanded():
    check_journey('QX',[[4096,512,256]]*3)
    cap,=[r for r in read('QX') if r['event']=='capacity']
    assert (cap['prompt'],cap['private'],cap['final'])==(1099,1024,256)
    for case,counts in [('G0',4),('GX',6)]:
        turns={r['label']:r for r in read(case) if r['event']=='answer'}
        assert len(turns['history']['sheets'])==counts
        assert turns['overflow']['status']=='ReplyFailed'
        assert bool(turns['expanded']['fit_error'])==(case=='G0')


def test_finalist_refusal_and_release():
    from app.ai.inference.resources import L2ResourceError
    rows=read('GI')
    def events(label):
        return [r for r in rows if r['event']==label]
    assert events('complete')[0]['denied']
    assert [r['shape'] for r in events('effective')]==[[4096,512,128],[2048,512,128]]
    assert all(all(t==['q8_0','q8_0'] for t in r['pairs']) for r in events('effective'))
    assert events('candidate')[0]['override'] is False
    assert [r['event'] for r in rows if r['event'] in ('owner','released')]==['owner','released']*2
    assert [r['phase'] for r in events('denied')]==['inspect','check_quiet']
    for r in events('denied'):
        with pytest.raises(L2ResourceError,match='pressure level 2'):
            UNIFIED_NATIVE_MEMORY.check(MemoryReading(**r['memory']), MemoryReading(**r['baseline']), **r['options'])
    assert events('ack_persisted')[0]['ids']==[events('authorized')[0]['task']]*2
    assert events('result')[0]['status']=='CANCELLED'
    assert events('result')[0]['foreground']=='restore_failed'
    assert 'native_resource_guard' in events('result')[0]['cause']
    assert events('result')[0]['finding'] is None
    assert events('stop')[-1]['finish_reason']=='cancelled'
    assert events('stop')[-1]['finding_tokens']==0
    assert not any(events(e) for e in ('commit_continuation','consume_result','archive_finding'))
    assert len(events('durable'))==2
    for snap in events('durable'):
        assert snap['continuations']==snap['receipts']==[] and snap['pending']==0
    assert events('reopened')[0]['messages']=={'popup':2} and events('reopened')[0]['equal']
    assert not any(events('drained')[0][k] for k in ('foreground','background','active','owners','worker_alive'))
    assert all(r['clear'] for r in events('holder')) and rows[-2]['event']=='no_holders'
    assert rows[-2]['memory']['pressure']==1
