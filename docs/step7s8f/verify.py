"""Reduce preserved 7S8F evidence, including the rejected pair. No model access."""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from subprocess import check_output
import tarfile

from app.ai.inference.resources import L2ResourceError, MemoryReading, UNIFIED_NATIVE_MEMORY
from app.session import _QUALIFIED_PAIRS
from report import here, read, report

SOURCES = {
    'G1': ('387e210', 'gemma', 'gemma-lazy'),
    'G1A': ('387e210', 'rollback', 'gemma-lazy'),
    'G2': ('33e9c24', 'one_row', 'gemma-row'),
    'Q1': ('8703de5', 'journey', 'qwen-row'),
    'P1': ('e1bcdff', 'protected', 'protected'),
    'S1': ('e1bcdff', 'synthesis', 'synthesis'),
    'X1': ('1d08abc', 'paired', None),
}
M = 2**20


def rows(case):
    return read(here / (case + '.jsonl'))


def events(data, key):
    return [r for r in data if r['event'] == key]


def one(data, key):
    row, = events(data, key)
    return row


def verify_identity(case, data):
    rev, script, saved = SOURCES[case]
    plan = one(data, 'plan')
    policy = asdict(UNIFIED_NATIVE_MEMORY)
    if case in ('G1', 'G1A', 'G2', 'S1'):
        policy['gemma_allocation_bytes'] += 512*M
        policy['cold_load_allowance_bytes'] += 512*M
    assert plan['case'] == case and plan['policy'] == policy
    assert plan['harness'] == sha256((here / (script + '.py')).read_bytes()).hexdigest()
    content = check_output(['git', 'archive', rev, 'app'])
    with tarfile.open(fileobj=BytesIO(content)) as files:
        assert plan['code'] == {p.name: sha256(files.extractfile(p).read()).hexdigest()
                                for p in files if p.isfile() and p.name.endswith('.py')}
    if saved:
        previous = json.loads((here / (saved + '.json')).read_text())[case]
        current = report(case)
        assert all(current[k] == v for k, v in previous.items())


def envelope(data):
    start = one(data, 'admission')
    end = one(data, 'no_holders')
    guards = events(data, 'guard')
    denied = events(data, 'denied')
    first = start['memory']
    active = [r for r in data if start['t'] <= r['t'] <= end['t']]
    probes = [r for r in active if 'vm' in r]
    samples = [r['memory'] for r in active if 'memory' in r]
    samples.extend(dict(zip(MemoryReading.__dataclass_fields__, r['m'])) for r in guards if r['t'] >= start['t'])
    peak = [max(r[k][i] for r in active for k in ('p', 'peak') if r.get(k)) for i in (0, 1)]
    lowest = min(m['available_vm_bytes'] for m in samples)
    def p(row):
        return row['p'][:2]
    def vm(row):
        return [row['vm'][k]/64 for k in
                ('Pages wired down', 'Pages occupied by compressor', 'Pages stored in compressor')]
    def phase(name):
        return [dict(t=r['t'], rss_footprint=p(r), pool=r['m'][4]/M) for r in guards if r['phase'] == name]
    def gap(points):
        return round(max(b['t']-a['t'] for a,b in zip(points, points[1:])), 3)
    return dict(guards=len(guards), refused=len(denied), clear=len(events(data, 'holder')),
                entry=p(start), peak=peak, settled=p(end),
                entry_to_peak=[round(a-b, 3) for a,b in zip(peak,p(start))],
                vm_entry=vm(start), vm_max=[max(col) for col in zip(*(vm(r) for r in probes))],
                vm_settled=vm(end), vm_probe_gap=gap(probes), guard_gap=gap(guards),
                weights=phase('_model'), context=phase('_ctx'),
                constructors=[round(r['seconds'], 3) for r in events(data,'construction_end')],
                pool_entry_min_settled=[first['available_vm_bytes']/M, lowest/M, end['memory']['available_vm_bytes']/M],
                pool_drop=(first['available_vm_bytes']-lowest)/M, min_percent=min(r['available'] for r in samples),
                max_pressure=max(r['pressure'] for r in samples),
                swap_growth=max(r['swap_mib']-first['swap_mib'] for r in samples),
                pageout_growth=max(r['pageout_mib']-first['pageout_mib'] for r in samples))


def verify_stop(data):
    policy = UNIFIED_NATIVE_MEMORY
    for guard in events(data,'guard'):
        *m, pool = guard['m']
        policy.check(MemoryReading(*m, available_vm_bytes=pool), MemoryReading(**guard['baseline']), **guard['options'])
    denial = one(data,'denied')
    assert denial['memory']['pressure'] == 2 and denial['options']['foreground'] is False
    try:
        policy.check(MemoryReading(**denial['memory']), MemoryReading(**denial['baseline']), **denial['options'])
    except L2ResourceError as exc:
        assert str(exc) == denial['error']
    else:
        raise AssertionError('Worker pressure stop did not reproduce')
    assert not _QUALIFIED_PAIRS
    assert not any(events(data,k) for k in ('private_progress','resumed','delivery','consume_result','complete'))
    assert one(data,'interrupted')['reason']=='AssertionError' and data[-1]['event']=='no_holders'
    assert [r['arch'] for r in events(data,'released')]==['qwen35','gemma4']
    assert [r['arch'] for r in events(data,'owner')]==['gemma4','qwen35']
    assert [(r['shape'],r['lazy'],r['outputs']) for r in events(data,'effective')] == [
        ([4096,512,256,6,6],2,1), ([2048,512,256,6,6],1,1)]
    assert one(data,'ack_persisted')['linked']
    assert one(data,'authorized')['digest']==one(rows('P1'),'authorized')['digest']
    worker, = [r for r in events(data,'guard') if r['phase']=='worker_lease']
    assert worker['m'][4]>=policy.qwen_entry_bytes
    demand, = [r for r in events(data,'demand') if r['loading']]
    q, g, drain = [r for r in events(data,'fence') if r['label']=='cold']
    assert q['arch']==drain['arch']=='qwen35' and g['arch']=='gemma4'
    assert q['context']==drain['context'] and q['thread']==drain['thread']!=g['thread']
    assert q['position']==drain['position']==0
    worker_stop, = [r for r in events(data,'stop') if r['finish_reason']=='cancelled']
    assert worker_stop['draws']==0
    turn, = [r for r in events(data,'reply') if r['case']=='cold']
    assert turn['outcome']=='completed' and turn['revision']==1 and turn['public']
    assert demand['t']<q['t']<denial['t']<g['t']<worker_stop['t']<drain['t']<turn['t']
    released, closed = events(data,'released')
    return dict(admission_pool=worker['m'][4]/M, simultaneous_before_q_close=round(
                events(data,'release')[0]['t']-events(data,'owner')[1]['t'],3),
                demand_to_fence=round(q['t']-demand['t'],3), cold_ttft=round(turn['ttft'],3),
                cold_completed=round(turn['seconds'],3), denial=denial['memory'],
                denial_to_worker_stop=round(worker_stop['t']-denial['t'],3),
                denial_to_q_closed=round(released['t']-denial['t'],3),
                denial_to_g_closed=round(closed['t']-denial['t'],3))


def verify():
    assert __debug__
    result = {}
    for case in SOURCES:
        data = rows(case)
        verify_identity(case,data)
        drained = one(data,'drained')
        assert not any(drained.get(k) for k in ('owners','pending','active','background','foreground','worker_alive'))
        assert len(events(data,'construct'))==len(events(data,'released'))
        assert one(data,'no_holders')['python_threads']==1 and all(r['clear'] for r in events(data,'holder'))
        result[case] = envelope(data)
    result['X1']['safety_stop'] = verify_stop(rows('X1'))
    for case in ('P1','Q1'):
        data = rows(case)
        result[case]['park_to_restore_return'] = round(one(data,'restore')['t']-events(data,'release')[0]['t'],3)
        assert one(data,'result')['finding']==one(read(here.parent/'step7s8b/measurements.jsonl'),'result')['finding']
    assert one(rows('P1'),'policy_status')['l2']['last_lease_mode']=='protected'
    controls = events(rows('S1'),'synthesis')
    assert [r['target'] for r in controls]==['Q1','P1']
    for row in controls:
        assert row['same'] and row['public']==one(rows(row['target']),'delivery')['public']
    vocab = rows('V1')
    checks = events(vocab,'test')
    assert len(checks)==9 and all(r['outcome']=='passed' for r in checks)
    assert len(events(vocab,'clear'))==4 and vocab[-1]['event']=='complete'
    samples = [MemoryReading(**r['memory']) for r in events(vocab,'sample')]
    for sample in samples:
        UNIFIED_NATIVE_MEMORY.check(sample,samples[0])
    return result


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Require assertions')
    print(json.dumps(verify(),indent=2))
