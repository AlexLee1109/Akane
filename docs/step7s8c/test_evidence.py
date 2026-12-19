"""Independent checks for the recorded screen. No weights, subprocesses or live probes."""
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from app.ai.inference.resources import MemoryReading, NativeMemoryPolicy, UNIFIED_NATIVE_MEMORY
from report import here, read, metrics, fidelity

matrix=json.loads((here/'experiment-matrix.json').read_text())
series=['G0','GA','GB','Q0','QA','QB','GF','GL','QF']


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
        if label in ref['cases'] and 'sha' in c:
            assert c['sha']==ref['cases'][label]['sha']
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
