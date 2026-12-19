"""Regression checks for frozen evidence. Read-only and offline."""
from dataclasses import asdict
import json

from adverse import cases
from replay import here, historical, policy, replay


def lines(path):
    return list(map(json.loads,path.read_text().splitlines()))


def test_policy_and_references():
    assert asdict(policy)==json.loads((here/'policy-before.json').read_text())
    runs = list(historical())
    assert runs==lines(here/'replay.jsonl')
    assert sum(len(r['samples']) for r in runs)==686
    segments = [v for r in runs for v in r['intervals'].values()]
    assert [sum(p['n'] for p in s['phases'].values()) for s in segments]==[21,128,35,212,17,14]
    assert all(not p['rejected'] for s in segments for p in s['phases'].values())
    assert list(cases())==lines(here/'adverse-replay.jsonl')


def test_adverse():
    rows = lines(here/'adverse-replay.jsonl')
    assert rows[3]['Q'] == -861.53125
    assert [r['result'] for r in rows if r.get('peak_pressure')==2]==['CANCELLED']*3
    prior, retry = rows[-2:]
    closed = [next(s for s in r['samples'] if s['event']=='closed' and s['model']=='qwen35')
              for r in (prior,retry)]
    assert closed[0]['same_worker']=='L2ResourceError' and closed[0]['same_foreground']=='pass'
    assert closed[1]['freshG']=='L2CapacityError' and retry['restored']


def test_measurement_guard_options_and_checkpoints():
    path = here/'measurements.jsonl'
    rows = lines(path)
    run = replay(path,['B1','B2','B3'])
    samples = [dict(zip(run['columns'],a)) for a in run['samples']]
    guards = [s for s in samples if s['guard']]
    assert len(guards)==181
    assert all(s['reference']=='exact' and s['replay']=='pass' for s in guards)
    assert all(s['pressure']==1 and s['swap']==0 for s in samples)
    assert all(s['applied']>=0 and s['available']>=0 for s in guards)
    assert [s['entry'] for s in run['intervals'].values()]==[13119.125,13088.453125,12877.546875]
    assert [r['arch'] for r in rows if r['event'] in ('owner','released')]==[
        'gemma4','gemma4','qwen35','qwen35','gemma4','gemma4']
    assert [r['target'] for r in rows if r['event']=='reclaim']==[0,.1,.5,1.5,2]*3
    assert not any(r['event'] in ('denied','interrupted','sample_missing') for r in rows)
    assert [r['clear'] for r in rows if r['event']=='holder']==[True]*14
    assert rows[-1]['event']=='no_holders'
    for event in ('generation_start','first_draw','draw_sample','after_generation'):
        assert sum(r['event']==event for r in rows)==5
    binding = next(r for r in rows if r['event']=='binding')
    reference = next(r for r in lines(here.parent/'step7s8a/idle.jsonl') if r['event']=='binding')
    for key in ('sampling','files','version','policy'):
        assert binding[key]==reference[key]
    assert binding['policy']==asdict(policy)


def test_seating_and_recovery():
    rows = lines(here/'measurements.jsonl')
    events = [r['event'] for r in rows]
    def one(label):
        assert events.count(label)==1
        return rows[events.index(label)]
    task = one('authorized')['task']
    assert one('ack_persisted')['ids']==[task,task]
    assert one('dispatch')['admitted']
    assert one('result')['status']=='COMPLETED'
    assert one('delivery')['state']=='consumed'
    order = ['ack_persisted','dispatch','restore','result','pin_result','commit_continuation',
             'consume_result','delivery','drained','reopened']
    assert [event for event in events if event in order]==order
    assert [(r['seed'],r['reserve']) for r in rows if r['event']=='input']==[
        (320,256),(320,64),(84121,256),(320,384),(320,256)]
    assert [r['finish_reason'] for r in rows if r['event']=='stop']==['stop']*5
    assert [r['delegated'] for r in rows if r['event']=='reply']==[True,False]
    receipts = [r for r in rows if r['event']=='durable']
    assert len(receipts)==2
    for r in receipts:
        assert r['revision']==2 and r['pending']==0
        assert r['continuations']==r['receipts']==[task]
    assert one('reopened')['equal'] and one('reopened')['messages']=={'popup':5}
    assert not any(one('drained')[k] for k in ('foreground','background','active','worker_alive','owners'))
