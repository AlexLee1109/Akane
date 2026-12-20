"""Replay the recorded H1 evidence offline. No binding, inference or user profile."""
from hashlib import sha256
import json
from pathlib import Path

here = Path(__file__).resolve().parent
assert __debug__


def ledger(case):
    return [json.loads(line) for line in (here / (case + '.jsonl')).read_text().splitlines()]


cpu = ledger('V1')
assert cpu[-1]['event'] == 'complete'
assert [r['outcome'] for r in cpu if r['event']=='test'] == ['passed'] * 9
rows = ledger('H1')


def events(name, **fields):
    return [r for r in rows if r['event'] == name and all(r[k] == v for k,v in fields.items())]


def one(name, **fields):
    record, = events(name, **fields)
    return record


plan = one('plan')
assert plan['script'] == sha256((here/'native.py').read_bytes()).hexdigest()
for path, digest in plan['code'].items():
    assert sha256((here.parents[1]/path).read_bytes()).hexdigest() == digest
assert one('authorization')['exact']
assert not one('defaults')['l2']['pair_qualified']
assert one('ongoing')['l2']['active_execution']['stage'] == 'reasoning'
assert one('ongoing')['l2']['experimental_allowed']
l1, l2 = events('open')
assert [l1['context'],l2['context']] == [4096,2048]
assert all(r['layers'] == 2147483647 and r['device'].startswith('MTL') and not r['turns'] for r in (l1,l2))
assert all(l1[k]!=l2[k] for k in ('ctx','model','batch','slot','binding'))
sent, reply = one('send',key='ordinary'), one('reply',key='ordinary')
assert reply['outcome']=='completed' and reply['public'] and not reply['delegated']
qgen = one('generation',role='L2')
ggen, = [r for r in events('generation',role='L1') if sent['t'] < r['t'] < reply['t']]
assert all(qgen[k]!=ggen[k] for k in ('scheduler','worker','token','ctx'))
assert not ggen['turns'] and not qgen['turns']
assert (qgen['reasoning'],qgen['output'],qgen['private_seconds']) == (1024,256,72)
g = [r for r in events('draw',role='L1') if ggen['t'] < r['at'] < reply['t']]
q = events('draw',role='L2',private=True)
for draws, opened in ((g,l1),(q,l2)):
    assert all(d['ctx']==opened['ctx'] and d['n']==i+1 for i,d in enumerate(draws))
    assert all(b['position']>a['position'] and b['at']>a['at'] for a,b in zip(draws,draws[1:]))
assert set(d['sampler'] for d in g).isdisjoint(d['sampler'] for d in q)
assert not any(g[0]['at'] <= r['t'] <= g[-1]['at'] for r in events('reset') + events('close'))
assert not any(q[0]['at'] <= r['t'] <= q[-1]['at'] for r in events('reset',ctx=l2['ctx']))
assert q[0]['at'] < sent['t'] < g[0]['at'] < g[-1]['at'] < reply['t'] < q[-1]['at']


def span(draws):
    return [len(draws), draws[0]['n'], draws[-1]['n'], draws[0]['at'], draws[-1]['at']]


def between(first,last):
    return span([d for d in q if first < d['at'] < last])


guards = events('guard')
assert all(r['denial'] is None for r in guards)
print('Gemma samples',span(g),'TTFT',round(g[0]['at']-ggen['t'],4),'first public',round(reply['first']-sent['t'],4))
print('Qwen private phase draws',span(q))
print('before',between(0,g[0]['at']),'during',between(g[0]['at'],g[-1]['at']),'after',between(g[-1]['at'],q[-1]['at']+1))
print('during public output',between(reply['first'],reply['last']))
print('guards',len(guards),'peak sampled MiB', {k:round(max(r[k] for r in guards)/2**20,2)
                                              for k in ('rss','physical','compressed')})
readings = [r['reading'] for r in guards]
print('min VM MiB',min(m['available_vm_bytes'] for m in readings)/2**20,
      'min percent',min(m['available'] for m in readings),'max pressure',max(m['pressure'] for m in readings),
      'max swap',max(m['swap_mib'] for m in readings),'pageout delta',readings[-1]['pageout_mib']-readings[0]['pageout_mib'])
qmetrics = one('exit',role='L2')['metrics']
assert qmetrics['finish_reason']=='stop' and qmetrics['reasoning_closed']
assert qmetrics['reasoning_tokens']==len(q)==1023
assert qmetrics['reasoning_boundary']=='application_budget'
assert len(events('draw',role='L2'))==qmetrics['sampled_tokens']
assert len(g)==88 and len({r['sampler'] for r in q})==1
assert between(g[0]['at'],g[-1]['at'])[0]==90 and between(reply['first'],reply['last'])[0]==84
assert len(events('construct')) == len(events('close')) == 2
assert one('result')['status']=='COMPLETED' and one('result')['owners']==['l2','user']
assert one('delivery')['status']=='consumed' and one('delivery')['length']==3
assert all(s in one('delivery')['public'] for s in ('Pine','$93','$7'))
assert one('reopen')['messages']==3 and not one('reopen')['pending']
assert one('drain')['drained'] and one('drain')['schedulers']==2 and not one('drain')['live']
for role in ('L1','L2'):
    before,after = events('clear',role=role)
    assert before['t'] < one('open',role=role)['t'] < sent['t']
    assert one('delivery')['t'] < one('close',role=role)['t'] < after['t']
assert not events('abort') and rows[-1]['event']=='final'
print('Delivery consumed once, reopened without pending findings, owners released.')
