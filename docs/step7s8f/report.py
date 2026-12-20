"""Offline evidence reduction. CPU/Metal reservations and host movements stay separate."""
import json
from pathlib import Path
import re
import sys

from app.ai.inference.resources import MemoryReading, NativeMemoryPolicy

here = Path(__file__).resolve().parent
M = 2**20


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def report(case):
    data = read(here / (case + '.jsonl'))
    def events(key):
        return [row for row in data if row['event'] == key]
    assert data[-1]['event'] == 'complete' and data[-1]['case'] == case
    assert not any(events(k) for k in ('denied','interrupted','sample_missing','abort'))
    assert events('holder') and all(r['clear'] for r in events('holder'))
    assert events('no_holders')[0]['python_threads'] == 1
    assert not events('drained')[0]['owners']
    assert len(events('owner')) == len(events('released')) == len(events('construct'))
    policy = NativeMemoryPolicy(**events('plan')[0]['policy'])
    guards = events('guard')
    for row in guards:
        *vals,pool = row['m']
        policy.check(MemoryReading(*vals,available_vm_bytes=pool),MemoryReading(**row['baseline']),**row['options'])
    first = events('first_check')[0]['memory']
    readings = [r['memory'] for r in data if 'memory' in r and r['t'] >= events('first_check')[0]['t']]
    readings += [dict(available=a,pressure=p,swap_mib=s,pageout_mib=o,available_vm_bytes=v)
                 for a,p,s,o,v in (r['m'] for r in guards)]
    peaks = [max(r[k][i] for r in data for k in ('p','peak') if r.get(k)) for i in (0,1)]
    constructors = events('construction_end')
    def compute(c):
        return [s.split('compute buffer size =')[1].strip() for s in c['allocations'] if 'compute buffer size =' in s]
    if case.startswith('G'):
        ref = json.loads((here.parent/'step7s8f0/comparison.json').read_text())['ST']
        assert [r['public'] for r in events('answer')] == ref['answers']
        assert [r['evaluated'] for r in events('stop')[:5]] == ref['evaluated']
        assert len(events('effective')) == 2 and events('followup')
        assert all(r['lazy']==(1 if case=='G1A' else 2) for r in events('effective'))
        prior = read(here.parent/'step7s8c/G0.jsonl')
        assert [r['digest'] for r in events('input')][:5] == [r['digest'] for r in prior if r['event']=='input'][:5]
        old = next(r for r in prior if r['event']=='teacher')
        assert all(old[k] == events('teacher')[0][k] for k in ('sha','positions','values'))
    if case in ('Q1', 'P1'):
        prior = read(here.parent/'step7s8b/measurements.jsonl')
        assert [r['digest'] for r in events('input')][:3] == [
            r['digest'] for r in prior if r['event']=='input'][:3]
        assert [r['arch'] for r in events('owner')] == ['gemma4','qwen35','gemma4']
        assert all(r['rows']==1 and r['calls']>0 for r in events('batch_contract'))
        assert events('authorized') and events('ack_persisted')[0]['linked']
        assert events('delivery')[0]['state']=='consumed' and events('reopened')[0]['delivered']
        assert events('reopened')[0]['messages']=={'popup':5}
        assert len(events('consume_result'))==1
        assert all(r['finish_reason']=='stop' for r in events('stop'))
        assert events('stop')[2]['reasoning_closed'] and events('stop')[2]['finding_tokens']>0
        if events('teacher'):
            old = next(r for r in read(here.parent/'step7s8c/Q0.jsonl') if r['event']=='teacher')
            assert all(old[k] == events('teacher')[0][k] for k in ('sha','positions','values'))
    return dict(guards=len(guards),holders=len(events('holder')),peak_rss_footprint=peaks,
                pressure=max(r['pressure'] for r in readings),min_pct=min(r['available'] for r in readings),
                min_pool=min(r['available_vm_bytes'] for r in readings)/M,
                swap_growth=max(r['swap_mib']-first['swap_mib'] for r in readings),
                pageout_growth=max(r['pageout_mib']-first['pageout_mib'] for r in readings),
                guard_max_gap_s=round(max(b['t']-a['t'] for a,b in zip(guards,guards[1:])),3),
                http_first_s=[round(r['ttft'],3) for r in events('reply')],
                guard_bounds=[dict(arch=o['arch'],low_mib=min(r['m'][4] for r in guards
                             if c['t']<=r['t']<=end['t'])/M) for c,o,end in
                              zip(events('construct'),events('owner'),events('release'))],
                max_probe_s=round(max(r['t']-r['began'] for r in data if 'began' in r),3),
                construct=[round(r['seconds'],3) for r in constructors],compute=[compute(c) for c in constructors],
                close=[round(r['seconds'],3) for r in events('released')],
                pages_mib={r['stage']:[r['present']/64,r['ple_present']/64] for r in events('file_pages')},
                first=[round(r['draw1'],3) for r in events('stop')],
                first_public=[round(r['first_delta'],3) for r in events('answer')],
                prefill=[round(r['backend_delta'][0]*1000/r['backend_delta'][1],1)
                         if r['backend_delta'][1] else None for r in events('stop')],
                decode=[round(r['decode'],1) if r.get('decode') else None for r in events('stop')])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    print(json.dumps({case:report(case) for case in sys.argv[1:]},indent=2))
