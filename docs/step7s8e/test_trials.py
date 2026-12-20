"""Offline qualification against the recorded native and synthetic application surfaces."""
from dataclasses import asdict
from pathlib import Path
import json
import pytest

from app.ai.inference import resources
from docs.step7s8e.report import events, read, reduce_case

here=Path(__file__).parent
matrix=json.loads((here/'experiment-matrix.json').read_text())


def one(rows,label):
    event,=events(rows,label)
    return event


def test_preserve_both_comparison_checks():
    for name,eligible in [('preflight',False),('recheck',True)]:
        gate=json.loads((here/(name+'.json')).read_text())
        assert not gate['constructed'] and gate['cleared']==['L1','L2']
        assert gate['eligible']==eligible and gate['screen_mib']==matrix['start_screen_MiB']
        assert len(gate['samples'])==2
        for m in gate['samples']:
            assert (m['available_vm_bytes']>=gate['screen_mib']*2**20)==eligible
            policy=resources.UNIFIED_NATIVE_MEMORY
            policy.check(resources.MemoryReading(**m),resources.MemoryReading(**gate['samples'][0]),
                         entry=True,allocation_bytes=policy.qwen_allocation_bytes)


@pytest.mark.parametrize('case',['EC','EM'])
def test_comparable_through_worker_admission(case):
    rows=read(case)
    plan=one(rows,'plan')
    base=read('B')
    assert plan['policy']==one(base,'binding')['policy']==asdict(resources.UNIFIED_NATIVE_MEMORY)
    assert not plan['thread_override']
    if case=='EM':
        assert plan['files']==one(read('GI'),'candidate')['files']
    for k in ('sampling','files','version'):
        assert one(rows,'binding')[k]==one(base,'binding')[k]
    inputs=events(rows,'input')
    assert len(inputs)>=3
    for x,y in zip(inputs[:3],events(base,'input')[:3]):
        for k in ('digest','reserve','seed','reasoning','seconds','tokens'):
            assert x[k]==y[k]
    assert (inputs[2]['reasoning'],inputs[2]['seconds'],inputs[2]['reserve'])==(1024,72,256)
    assert one(rows,'authorized')['digest']==one(base,'authorized')['digest']
    task=one(rows,'authorized')['task']
    ack=one(rows,'ack_persisted')
    assert ack['linked'] and ack['ids']==[task,task]
    reply=events(rows,'reply')[0]
    assert reply['outcome']=='completed' and reply['delegated']
    assert reply['public']==events(base,'reply')[0]['public']
    assert ack['t']<one(rows,'dispatch')['t']<events(rows,'released')[0]['t']<events(rows,'construct')[1]['t']
    assert events(rows,'stop')[0]['finish_reason']==events(rows,'stop')[1]['finish_reason']=='stop'


def test_control_cancellation_with_immediate_recovery():
    rows=read('EC')
    denial=one(rows,'denied')
    assert denial['phase']=='inspect' and denial['memory']['pressure']==2
    result=one(rows,'result')
    assert result['status']=='CANCELLED' and 'native_resource_guard' in result['cause']
    assert result['foreground']=='ready' and result['finding'] is None
    q=events(rows,'stop')[2]
    assert q['finish_reason']=='cancelled' and q['draws']==1 and not q['finding_tokens']
    assert not any(events(rows,k) for k in ('archive_finding','pin_result','consume_result','commit_continuation'))
    assert one(rows,'delivery')['public'] is None
    end=events(rows,'released')[1]['t']
    check=next(v for v in events(rows,'guard') if v['phase']=='check_quiet' and v['t']>end)
    assert check['m'][1]==1 and check['m'][-1]>=resources.UNIFIED_NATIVE_MEMORY.gemma_entry_bytes
    assert check['t']<events(rows,'construct')[2]['t']<one(rows,'restore')['t']
    assert all(d['receipts']==d['continuations']==[] and d['pending']==0 for d in events(rows,'durable'))
    assert one(rows,'reopened')['messages']=={'popup':4}
    assert 'Sheldon' in events(rows,'reply')[1]['public']
    assert not events(rows,'reply')[1]['delegated']
    assert not events(rows,'stop')[-1]['reused_prompt_tokens']


def test_fixed_suffix_compute_evidence():
    for role in ('G','Q'):
        a,b=[reduce_case(role+i) for i in ('0','A')]
        assert a['fidelity']==b['fidelity']==[6,0,0]
        for k in ('short','warm','boxes') if role=='G' else ('reason','warm','reason_long'):
            before,after=[run['owners'][0]['cases'][k] for run in (a,b)]
            for key in ('sha','render','answer','finish'):
                assert before[key]==after[key]


@pytest.mark.parametrize('case',['EC','EM'])
def test_effective_settings_resources_and_cleanup(case):
    rows=read(case)
    micro,t,b=matrix['trials'][case]
    assert rows[-1]['event']=='complete' and rows[-2]['event']=='no_holders'
    assert not any(events(rows,k) for k in ('sample_missing','interrupted','abort'))
    assert events(rows,'holder') and all(h['clear'] for h in events(rows,'holder'))
    assert [r['event'] for r in rows if r['event'] in ('owner','released')]==['owner','released']*3
    assert one(rows,'reopened')['equal'] and len(events(rows,'durable'))==2
    assert not any(one(rows,'drained')[k] for k in ('active','foreground','background','owners','worker_alive'))
    assert one(rows,'starting_pool')['memory']['available_vm_bytes']>=matrix['start_screen_MiB']*2**20
    for row in events(rows,'guard'):
        resources.UNIFIED_NATIVE_MEMORY.check(resources.MemoryReading(*row['m'][:4],available_vm_bytes=row['m'][4]),
                                              resources.MemoryReading(**row['baseline']),**row['options'])
    for row in events(rows,'denied'):
        with pytest.raises(resources.L2ResourceError,match='pressure level 2'):
            resources.UNIFIED_NATIVE_MEMORY.check(resources.MemoryReading(**row['memory']),
                                                  resources.MemoryReading(**row['baseline']),**row['options'])
    constructors=events(rows,'construct')
    for i,released in enumerate(events(rows,'released')[:2]):
        following=constructors[i+1]
        between=[r['file'] for r in events(rows,'holder') if released['t']<r['t']<following['t']]
        assert between==[constructors[i]['file'],following['file']]
    settings=events(rows,'effective')
    assert [r['role'] for r in settings]==['L1','L2','L1']
    for r,m in zip(settings,reduce_case(case)['owners'],strict=True):
        role=r['role']
        assert r['shape']==[matrix['roles'][role]['context'],512,micro] and r['threads']==[t,b]
        assert all(r['binding'].values()) and 'MTL0' in r['device']
        assert r['pairs']==[['q8_0','q8_0']]*(2 if role=='L1' else 1)
        prior=reduce_case(('G' if role=='L1' else 'Q')+('0' if micro==256 else 'A'))['owners'][0]
        assert all(m[k]==prior[k] for k in ('attention','rotation','compute','state'))
        assert m['margin']>=0 and m['reserve']>=0 and len(m['recovery'])==5


def test_candidate_consumption_success_but_public_accuracy_failure():
    rows=read('EM')
    assert not events(rows,'denied') and not one(rows,'complete')['denied']
    key=one(rows,'authorized')['task']
    assert [r['reserve'] for r in events(rows,'input')]==[256,64,256,384,256]
    stops=events(rows,'stop')
    assert [r['finish_reason'] for r in stops]==['stop']*5
    worker=stops[2]
    assert worker['reasoning_closed'] and worker['reasoning_boundary']=='application_budget'
    assert (worker['reasoning_tokens'],worker['finding_tokens'])==(1023,97)
    assert not stops[3]['reused_prompt_tokens']
    result=one(rows,'result')
    assert result['status']=='COMPLETED' and result['foreground']=='ready'
    assert result['finding']==one(read('B'),'result')['finding'] and 'surplus for winner is $7' in result['finding']
    assert events(rows,'input')[3]['digest']!=events(read('B'),'input')[3]['digest']
    order=[one(rows,k)['t'] for k in ('restore','archive_finding','pin_result','commit_continuation','consume_result')]
    assert events(rows,'released')[1]['t']<events(rows,'construct')[2]['t']<order[0]
    assert order==sorted(order)
    delivery=one(rows,'delivery')
    assert delivery['state']=='consumed'
    # A negative regression witness. Do not turn a successful write into a quality pass.
    answer=delivery['public']
    assert 'Pine' in answer and '$93' in answer and '$7 over the budget' in answer
    assert '$72' not in answer and '$103' not in answer
    assert [r['delegated'] for r in events(rows,'reply')]==[True,False]
    assert events(rows,'reply')[1]['public']=='Moss'
    assert one(rows,'reopened')['messages']=={'popup':5}
    for snap in events(rows,'durable'):
        assert snap['revision']==2 and snap['pending']==0 and snap['receipts']==snap['continuations']==[key]


def test_thread_screen_against_g0():
    rows=read('GT')
    before,after=[reduce_case(k) for k in ('G0','GT')]
    assert rows[-1]['event']=='complete' and rows[-2]['event']=='no_holders'
    assert not any(events(rows,k) for k in ('denied','abort','interrupted','sample_missing'))
    assert len(events(rows,'released'))==len(events(rows,'owner'))==1
    assert not one(rows,'drained')['active'] and not one(rows,'drained')['owners']
    assert all(r['clear'] for r in events(rows,'holder'))
    actual=one(rows,'effective')
    assert actual['shape']==[4096,512,256] and actual['threads']==[3,3]
    assert actual['prefix'] and all(actual['binding'].values())
    assert after['fidelity']==[6,0,0]
    ref,probe=[c['owners'][0] for c in (before,after)]
    assert probe['compute']==ref['compute'] and probe['attention']==ref['attention']
    assert len(probe['cases'])==5 and len(probe['recovery'])==5
    for name,sample in probe['cases'].items():
        for k in ('sha','render','evaluated','reuse','finish','answer','sampled'):
            assert sample[k]==ref['cases'][name][k]
    policy=resources.NativeMemoryPolicy(**one(rows,'screen_policy')['policy'])
    assert policy.gemma_entry_bytes==(7168+512)*2**20
    assert policy.cold_load_allowance_bytes==1024*2**20
    for row in events(rows,'guard'):
        policy.check(resources.MemoryReading(*row['m'][:4],available_vm_bytes=row['m'][4]),
                     resources.MemoryReading(**row['baseline']),**row['options'])
